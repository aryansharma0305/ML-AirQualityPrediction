"""Live forecasting: fetch the last 8 days from public APIs, rebuild the 80 features with the SAME stage-1/2
code used for training, and forecast PM2.5 for each of the next 24 hours.

Sources (no API key needed unless stated):
  pollutants   Open-Meteo Air-Quality API = CAMS global atmospheric-composition model (~40 km grid).
               This is a MODEL estimate, not the station's CPCB sensor; the trained models expect sensor
               readings, so live forecasts are indicative. Optional: anchor to the station's current
               measured PM2.5 (scales the modelled history so its latest hour equals the measurement).
  weather      Open-Meteo forecast API, same variables and units as the ERA5 training data.
  fires        NASA FIRMS VIIRS near-real-time area API - needs a free MAP_KEY (optional; without it
               the fire features are 0, which under-forecasts during crop-burning season).
  calendar     `holidays` package (Indian public holidays, Diwali).
Nothing after the issue hour is used: API forecast hours beyond "now" are dropped.
"""
from __future__ import annotations

import io
import json
import sys

import numpy as np
import pandas as pd
import requests

import backend as be

sys.path.insert(0, str(be.ROOT / "2_FeatureEngineering" / "scripts"))
import features as FE  # noqa: E402  (also exposes stage-1 `common` as FE.C)

C = FE.C
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_NRT/68,6,98,37/{days}"
PAST_DAYS = 8                          # 192 h of history >= the 168 h longest window
AQ_VARS = {"pm2_5": "pm25", "pm10": "pm10", "nitrogen_dioxide": "no2", "ozone": "o3", "carbon_monoxide": "co", "sulphur_dioxide": "so2"}
WX_VARS = ["temperature_2m", "dew_point_2m", "surface_pressure", "precipitation", "wind_speed_10m", "wind_direction_10m",
           "boundary_layer_height", "cloud_cover", "shortwave_radiation"]
TIMEOUT = 30


def now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).floor("h")


def _get(url, params):
    r = requests.get(url, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def neighbourhood(sid: str, stations: pd.DataFrame) -> pd.DataFrame:
    """The station, the other stations of its city and its nearest station (needed by the neighbour features)."""
    st = stations
    me = st[st.StationId == sid].iloc[0]
    d = 2 * 6371 * np.arcsin(np.sqrt(np.sin(np.radians(st.latitude - me.latitude) / 2) ** 2 + np.cos(np.radians(me.latitude))
                                     * np.cos(np.radians(st.latitude)) * np.sin(np.radians(st.longitude - me.longitude) / 2) ** 2))
    d[st.StationId == sid] = np.inf
    keep = (st.City == me.City) | (st.StationId == sid) | (d == d.min())
    return st[keep].reset_index(drop=True)


def fetch_air(nb: pd.DataFrame) -> pd.DataFrame:
    """CAMS pollutants for every station in `nb` (one request), on IST issue-hour slots, up to now."""
    j = _get(AQ_URL, {"latitude": ",".join(map(str, nb.latitude)), "longitude": ",".join(map(str, nb.longitude)),
                      "hourly": ",".join(AQ_VARS), "past_days": PAST_DAYS, "forecast_days": 1, "timezone": "GMT"})
    j = j if isinstance(j, list) else [j]
    parts = []
    for sid, loc in zip(nb.StationId, j):
        h = pd.DataFrame(loc["hourly"])
        h["Datetime"] = (pd.to_datetime(h.time) + pd.Timedelta(hours=6)).astype("datetime64[ns]")   # same slotting as ERA5
        h = h.rename(columns=AQ_VARS)
        h["co"] = h.co / 1000.0                                           # CAMS µg/m³ -> CPCB mg/m³
        parts.append(h.assign(StationId=sid)[["StationId", "Datetime", *AQ_VARS.values()]])
    a = pd.concat(parts, ignore_index=True)
    return a[a.Datetime <= now_ist()]


def fetch_weather(nb: pd.DataFrame) -> pd.DataFrame:
    """Weather per ERA5 cell used in training (cell centre from the file name), transformed exactly as in stage 2."""
    cells = nb.era5_file.drop_duplicates().tolist()
    lat = [float(c.split("_")[1]) for c in cells]
    lon = [float(c.split("_")[2].removesuffix(".csv")) for c in cells]
    j = _get(WX_URL, {"latitude": ",".join(map(str, lat)), "longitude": ",".join(map(str, lon)), "hourly": ",".join(WX_VARS),
                      "wind_speed_unit": "ms", "past_days": PAST_DAYS, "forecast_days": 1, "timezone": "GMT"})
    j = j if isinstance(j, list) else [j]
    frames = [FE.era5_transform(pd.DataFrame(loc["hourly"]).rename(columns={"time": "datetime_utc"}), cell, cutoff=now_ist())
              for cell, loc in zip(cells, j)]
    return pd.concat(frames, ignore_index=True)


def fetch_fires(map_key: str | None) -> tuple[pd.DataFrame, str]:
    empty = pd.DataFrame({"lat": [], "lon": [], "frp": [], "det_slot": pd.Series(dtype="datetime64[ns]"), "avail": pd.Series(dtype="datetime64[ns]")})
    if not map_key:
        return empty, "no FIRMS key: fire features set to 0"
    r = requests.get(FIRMS_URL.format(key=map_key.strip(), days=PAST_DAYS), timeout=60)
    r.raise_for_status()
    if not r.text.startswith("latitude"):
        return empty, f"FIRMS refused the request: {r.text[:80]}"
    f = pd.read_csv(io.StringIO(r.text))
    return FE.fires_transform(f, cutoff=now_ist()), f"{len(f):,} FIRMS detections in the last {PAST_DAYS} days"


def calendar(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Same columns as dataset/metadata/calendar_india.csv; days_from_diwali relative to that year's Diwali."""
    import holidays
    days = pd.date_range(start.normalize(), end.normalize(), freq="D")
    hol = holidays.India(years=sorted({d.year for d in days}))
    diwali = {y: next(pd.Timestamp(d) for d, n in holidays.India(years=y).items() if "iwali" in n) for y in {d.year for d in days}}
    dfd = np.array([(d - diwali[d.year]).days for d in days])
    return pd.DataFrame({"date": days.astype("datetime64[ns]"), "is_public_holiday": [int(d in hol) for d in days],
                         "days_from_diwali": dfd, "is_diwali": (dfd == 0).astype(int), "diwali_window": (np.abs(dfd) <= 3).astype(int),
                         "covid_phase": "post_covid", "is_lockdown": 0})


def build(sid: str, map_key: str | None = None, measured_pm25: float | None = None) -> dict:
    """Fetch, rebuild features, return the last 24 issue hours of `sid` (each forecasting t+24) plus context."""
    stations = C.load_stations()
    nb = neighbourhood(sid, stations)
    air = fetch_air(nb)
    wx = fetch_weather(nb)
    fires, fire_note = fetch_fires(map_key)
    notes = [f"CAMS pollutants for {len(nb)} stations ({sid} + city/nearest neighbours)", f"weather for {nb.era5_file.nunique()} grid cell(s)", fire_note]

    # stage-1 style hourly grid: CAMS gives NO/NOx/NH3/benzene/toluene nowhere in India -> missing, as for sensor-less stations
    grid = air.copy()
    for p in C.P:
        if p not in grid:
            grid[p] = np.nan
    if measured_pm25 is not None and measured_pm25 > 0:
        last = grid[grid.StationId == sid].sort_values("Datetime").pm25.dropna().iloc[-1]
        k = measured_pm25 / max(last, 1e-6)
        grid.loc[grid.StationId == sid, ["pm25", "pm10"]] *= k
        notes.append(f"anchored to measured PM2.5 {measured_pm25:.0f} µg/m³ (scaled the station's modelled PM history by {k:.2f})")
    grid = C.add_position(grid[["StationId", "Datetime", *C.P]])
    params = json.loads((C.RESULTS / "imputation_params.json").read_text())
    prep = pd.concat([grid, C.impute(grid, nb, params)], axis=1)

    issue_last = prep[prep.StationId == sid].Datetime.max()
    rows = np.flatnonzero(((prep.StationId == sid) & (prep.Datetime > issue_last - pd.Timedelta(hours=24))).to_numpy())
    cal = calendar(prep.Datetime.min(), issue_last + pd.Timedelta(days=2))
    X = FE.build(prep, nb, wx, fires, cal, rows)
    keys = prep.iloc[rows][["StationId", "Datetime"]].reset_index(drop=True).rename(columns={"Datetime": "datetime"})
    feats = pd.concat([keys, X], axis=1)
    feats["target_datetime"] = feats.datetime + be.HORIZON
    feats["target_pm25_t24"] = np.nan                                     # unknown: it is in the future
    missing = [f for f in be.features() if f not in feats or feats[f].isna().any()]
    if missing:
        raise ValueError(f"live features could not be computed: {missing[:8]}")
    hist = prep[prep.StationId == sid][["Datetime", "pm25", "pm10", "no2", "o3"]]
    return {"features": feats, "history": hist, "weather": wx[wx.era5_file == nb.loc[nb.StationId == sid, "era5_file"].iloc[0]],
            "issue": issue_last, "notes": notes, "fires_used": len(fires)}
