"""Feature construction for the 24-h-ahead PM2.5 forecast (pure functions, imported by every stage-2 script).

Row = station s at issue hour t (IST). Every feature uses information available at t:
  pollutants      readings labelled <= t (gap-filled causally in stage 1)
  neighbours      other stations' readings labelled t or earlier
  ERA5            the latest ERA5 hour whose valid time precedes t (UTC u -> IST slot u + 6 h)
  FIRMS           detections whose (detection time + 3 h delivery latency) <= t
  calendar        attributes of the TARGET hour t + 24, which are known in advance
Columns prefixed `abl_tgt_` (ERA5 at the target hour) are NOT features; they exist only for the
nowcast/perfect-forecast ablation in the analysis stage.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "1_preprocesssinng and EDA" / "scripts"))
import common as C  # noqa: E402

STAGE2 = ROOT / "2_FeatureEngineering"
DATA, RESULTS, FIG = STAGE2 / "data", STAGE2 / "results", STAGE2 / "results" / "figures"
FIRMS_LATENCY = pd.Timedelta(hours=3)
POOR_VENT = 2000.0          # m²/s; ventilation index below this is 'poor' dispersion (IMD/CPCB convention)

ERA5_VARS = {"t2m": "temperature_2m", "d2m": "dew_point_2m", "sp": "surface_pressure", "precip": "precipitation",
             "ws": "wind_speed_10m", "blh": "boundary_layer_height", "cloud": "cloud_cover", "ssrd": "shortwave_radiation"}

REGISTRY: list[dict] = []    # feature metadata, filled by add()


def _reg(name, group, source, timing, desc):
    if not any(r["feature"] == name for r in REGISTRY):
        REGISTRY.append({"feature": name, "group": group, "source": source, "timing": timing, "description": desc})


# ------------------------------------------------------------------------------------------ ERA5
def load_era5(cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per ERA5 cell: hourly values on the IST issue-hour slot they serve, plus trailing aggregates."""
    frames = []
    for f in sorted((C.RAW / "era5_openmeteo").glob("era5_*.csv.gz")):
        e = pd.read_csv(f)
        frames.append(era5_transform(e, f.name.removesuffix(".gz"), cutoff))
    return pd.concat(frames, ignore_index=True)


def era5_transform(e: pd.DataFrame, era5_file: str, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """One cell's raw Open-Meteo hourly table (column `datetime_utc` + ERA5_VARS columns, wind in m/s)
    -> model variables on IST issue-hour slots. Shared by training (ERA5 archive) and the live UI (forecast API)."""
    e = e.copy()
    e["Datetime"] = (pd.to_datetime(e.datetime_utc) + pd.Timedelta(hours=6)).astype("datetime64[ns]")
    if cutoff is not None:
        e = e[e.Datetime <= cutoff]
    e = e.reset_index(drop=True)
    out = pd.DataFrame({"era5_file": era5_file, "Datetime": e.Datetime})
    for k, col in ERA5_VARS.items():
        out[k] = e[col].astype("float32")
    T, Td = out.t2m, out.d2m
    out["rh"] = (100 * np.exp(17.625 * Td / (243.04 + Td) - 17.625 * T / (243.04 + T))).astype("float32")
    rad = np.deg2rad(e.wind_direction_10m.to_numpy())
    out["u"] = (-out.ws * np.sin(rad)).astype("float32")
    out["v"] = (-out.ws * np.cos(rad)).astype("float32")
    out["wind_from"] = e.wind_direction_10m.astype("float32")
    out["vent"] = (out.blh * out.ws).astype("float32")
    r = lambda s, w, fn, mp=12: getattr(s.rolling(w, min_periods=mp), fn)().astype("float32")
    out["blh_24h_mean"], out["blh_24h_min"] = r(out.blh, 24, "mean"), r(out.blh, 24, "min")
    out["vent_24h_mean"], out["ws_24h_mean"] = r(out.vent, 24, "mean"), r(out.ws, 24, "mean")
    out["precip_24h_sum"], out["rh_24h_mean"] = r(out.precip, 24, "sum"), r(out.rh, 24, "mean")
    out["t2m_24h_range"] = r(out.t2m, 24, "max") - r(out.t2m, 24, "min")
    out["t2m_delta_24h"] = (out.t2m - out.t2m.shift(24)).astype("float32")
    out["sp_delta_24h"] = (out.sp - out.sp.shift(24)).astype("float32")
    out["stagnation_hours_24h"] = (out.vent < POOR_VENT).astype("float32").rolling(24, min_periods=12).sum().astype("float32")
    return out


MET_DESC = {"t2m": "2 m temperature (°C)", "d2m": "2 m dew point (°C)", "rh": "relative humidity (%)", "sp": "surface pressure (hPa)",
            "precip": "precipitation in the hour (mm)", "ws": "10 m wind speed (m/s)", "u": "zonal wind (m/s)", "v": "meridional wind (m/s)",
            "blh": "boundary-layer height (m)", "vent": "ventilation index BLH x wind speed (m²/s)", "cloud": "cloud cover (%)",
            "ssrd": "surface solar radiation (W/m²)", "blh_24h_mean": "mean BLH over 24 h", "blh_24h_min": "minimum BLH over 24 h (night inversion)",
            "vent_24h_mean": "mean ventilation index over 24 h", "ws_24h_mean": "mean wind speed over 24 h", "precip_24h_sum": "rain over 24 h (mm)",
            "rh_24h_mean": "mean humidity over 24 h", "t2m_24h_range": "temperature range over 24 h (inversion proxy)",
            "t2m_delta_24h": "temperature change vs 24 h earlier", "sp_delta_24h": "pressure change vs 24 h earlier (synoptic shift)",
            "stagnation_hours_24h": f"hours in last 24 with ventilation index < {POOR_VENT:.0f} m²/s"}
ABLATION = ["t2m", "rh", "ws", "blh", "vent", "precip"]


# ----------------------------------------------------------------------------------------- FIRMS
def load_fires(cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    cols = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "type"]
    f = pd.concat([pd.read_csv(p, usecols=cols) for p in sorted((C.RAW / "firms_viirs").glob("*.csv.gz"))], ignore_index=True)
    return fires_transform(f, cutoff)


def fires_transform(f: pd.DataFrame, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Raw FIRMS VIIRS rows (archive or NRT API) -> detections with IST detection slot and availability hour."""
    if "type" in f:
        f = f[f["type"] == 0]                                            # vegetation fires (NRT feeds carry no type)
    f = f[f.confidence.astype(str).str.lower().str[0].isin(["n", "h"])]   # nominal/high confidence
    det = (pd.to_datetime(f.acq_date) + pd.to_timedelta(f.acq_time.astype(int) // 100, unit="h")
           + pd.to_timedelta(f.acq_time.astype(int) % 100, unit="m") + pd.Timedelta(hours=5, minutes=30))   # UTC -> IST
    out = pd.DataFrame({"lat": f.latitude.to_numpy("float64"), "lon": f.longitude.to_numpy("float64"), "frp": f.frp.to_numpy("float32"),
                        "det_slot": det.dt.floor("h").astype("datetime64[ns]").to_numpy(),
                        "avail": (det + FIRMS_LATENCY).dt.ceil("h").astype("datetime64[ns]").to_numpy()})
    if cutoff is not None:
        out = out[out.avail <= cutoff]
    return out.reset_index(drop=True)


def fire_hourly(stations: pd.DataFrame, fires: pd.DataFrame, era5: pd.DataFrame) -> pd.DataFrame:
    """Per station and availability hour: counts within 100/300 km, FRP sum and upwind-weighted count."""
    wind = era5.set_index(["era5_file", "Datetime"]).wind_from
    flat, flon = np.radians(fires.lat.to_numpy()), np.radians(fires.lon.to_numpy())
    parts = []
    for s in stations.itertuples():
        slat, slon = np.radians(s.latitude), np.radians(s.longitude)
        dlat, dlon = flat - slat, flon - slon
        a = np.sin(dlat / 2) ** 2 + np.cos(slat) * np.cos(flat) * np.sin(dlon / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
        near = np.flatnonzero(dist <= 300)
        if not len(near):
            continue
        d = fires.iloc[near]
        bearing = np.degrees(np.arctan2(np.sin(dlon[near]) * np.cos(flat[near]),
                                        np.cos(slat) * np.sin(flat[near]) - np.sin(slat) * np.cos(flat[near]) * np.cos(dlon[near])))
        wf = wind.reindex(pd.MultiIndex.from_arrays([np.full(len(d), s.era5_file), d.det_slot.to_numpy()])).to_numpy()
        up = np.nan_to_num(np.clip(np.cos(np.radians(bearing - wf)), 0, None))
        g = pd.DataFrame({"Datetime": d.avail.to_numpy(), "c100": (dist[near] <= 100).astype("float32"), "c300": 1.0,
                          "frp300": d.frp.to_numpy(), "up300": up}).groupby("Datetime").sum()
        parts.append(g.assign(StationId=s.StationId).reset_index())
    if not parts:                                                         # no fires near any station (e.g. live, monsoon)
        return pd.DataFrame({"Datetime": pd.Series(dtype="datetime64[ns]"), "c100": [], "c300": [], "frp300": [], "up300": [],
                             "StationId": pd.Series(dtype=str)})
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------- builder
def build(prep: pd.DataFrame, stations: pd.DataFrame, era5: pd.DataFrame, fires: pd.DataFrame,
          calendar: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """Compute every candidate feature on the full hourly grid `prep` (stage-1 output) and return
    them for the row positions `rows` only (memory: arrays are cut to those rows as soon as made)."""
    REGISTRY.clear()
    out: dict[str, np.ndarray] = {}
    pos = prep.pos.to_numpy()
    sid = prep.StationId.to_numpy()
    sid_codes = prep.StationId.astype("category").cat.codes.to_numpy()
    st = stations.set_index("StationId")
    city = prep.StationId.map(st.City).to_numpy()

    def add(name, arr, group, source, timing, desc):
        out[name] = np.asarray(arr, dtype="float32")[rows]
        _reg(name, group, source, timing, desc)

    filled = {p: prep[f"{p}_filled"].to_numpy().astype("float32") for p in C.P}
    obs = {p: prep[p].to_numpy().astype("float32") for p in C.P}

    # --- pollutants now
    for p in C.P:
        add(f"{p}_t0", filled[p], "pollutant_now", "CPCB", "t", f"{C.LABEL[p]} at t ({C.UNITS[p]}, causally gap-filled)")
    # --- lags
    lags = {"pm25": (1, 2, 3, 6, 12, 24, 48, 72, 168), "pm10": (1, 24), "no2": (24,), "co": (24,), "o3": (24,)}
    lagged = {}
    for p, ks in lags.items():
        for k in ks:
            lagged[(p, k)] = C.lag(filled[p], pos, k)
            add(f"{p}_lag{k}h", lagged[(p, k)], "pollutant_lag", "CPCB", f"t-{k}h", f"{C.LABEL[p]} {k} h before t")
    # --- rolling windows ending at t (inclusive)
    roll = {}
    for w in (6, 24, 72):
        for stat in ("mean", "max", "min", "std"):
            roll[(w, stat)] = C.rolling(filled["pm25"], pos, w, stat, max(3, w // 2))
            add(f"pm25_roll{w}h_{stat}", roll[(w, stat)], "pollutant_rolling", "CPCB", f"(t-{w}h, t]", f"{stat} of PM2.5 over the {w} h ending at t")
    roll168 = C.rolling(filled["pm25"], pos, 168, "mean", 84)
    add("pm25_roll168h_mean", roll168, "pollutant_rolling", "CPCB", "(t-168h, t]", "mean PM2.5 over the week ending at t")
    for w in (24, 72):
        add(f"pm10_roll{w}h_mean", C.rolling(filled["pm10"], pos, w, "mean", w // 2), "pollutant_rolling", "CPCB", f"(t-{w}h, t]", f"mean PM10 over {w} h")
    add("no2_roll24h_mean", C.rolling(filled["no2"], pos, 24, "mean", 12), "pollutant_rolling", "CPCB", "(t-24h, t]", "mean NO2 over 24 h")
    add("co_roll24h_mean", C.rolling(filled["co"], pos, 24, "mean", 12), "pollutant_rolling", "CPCB", "(t-24h, t]", "mean CO over 24 h")
    add("o3_roll24h_max", C.rolling(filled["o3"], pos, 24, "max", 12), "pollutant_rolling", "CPCB", "(t-24h, t]", "daily O3 peak (max over 24 h)")
    # --- trend / shape
    pm = filled["pm25"]
    add("pm25_delta_1h", pm - lagged[("pm25", 1)], "pollutant_trend", "CPCB", "t, t-1h", "PM2.5 change over the last hour")
    add("pm25_delta_24h", pm - lagged[("pm25", 24)], "pollutant_trend", "CPCB", "t, t-24h", "PM2.5 change vs the same hour yesterday")
    ewm = pd.Series(pm).groupby(sid_codes).transform(lambda s: s.ewm(span=12, adjust=False).mean()).to_numpy()
    add("pm25_ewm12h", ewm, "pollutant_trend", "CPCB", "<= t", "exponentially weighted PM2.5 (span 12 h)")
    add("pm25_anomaly_7d", pm - roll168, "pollutant_trend", "CPCB", "(t-168h, t]", "PM2.5 now minus its 7-day mean")
    add("pm25_pm10_ratio", np.clip(pm / np.maximum(filled["pm10"], 1), 0, 2), "pollutant_trend", "CPCB", "t",
        "PM2.5/PM10 (combustion vs dust signature)")
    # --- neighbours (observed readings of OTHER stations at t)
    cmean, ccount = C.city_other_mean(prep, "pm25", city)
    croll = C.rolling(cmean, pos, 24, "mean", 6)
    add("city_pm25_t0", np.where(np.isnan(cmean), pm, cmean), "neighbour", "CPCB", "t", "mean PM2.5 of other same-city stations at t (own value if none)")
    add("city_pm25_roll24h", np.where(np.isnan(croll), roll[(24, "mean")], croll), "neighbour", "CPCB", "(t-24h, t]",
        "24 h mean of the same-city signal (own 24 h mean if none)")
    add("city_n_reporting", ccount, "neighbour", "CPCB", "t", "number of other same-city stations reporting PM2.5 at t")
    lat, lon = np.radians(st.latitude.to_numpy()), np.radians(st.longitude.to_numpy())
    dd = 2 * 6371 * np.arcsin(np.sqrt(np.sin((lat[:, None] - lat[None]) / 2) ** 2
                                       + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2))
    np.fill_diagonal(dd, np.inf)
    nearest = pd.Series(st.index[dd.argmin(1)], index=st.index)
    near_km = pd.Series(dd.min(1), index=st.index)
    key = pd.DataFrame({"StationId": prep.StationId.map(nearest).to_numpy(), "Datetime": prep.Datetime.to_numpy()})
    nv = key.merge(prep[["StationId", "Datetime", "pm25"]], on=["StationId", "Datetime"], how="left").pm25.to_numpy("float32")
    add("nearest_pm25_t0", np.where(np.isnan(nv), np.where(np.isnan(cmean), pm, cmean), nv), "neighbour", "CPCB", "t",
        "PM2.5 at the nearest other station at t (city mean / own value if missing)")
    add("nearest_station_km", prep.StationId.map(near_km).to_numpy(), "neighbour", "metadata", "static", "distance to the nearest other station (km)")
    # --- missingness / data quality
    for p in C.P:
        add(f"is_missing_{p}_t0", np.isnan(obs[p]), "missingness", "CPCB", "t", f"1 if {C.LABEL[p]} was not measured at t")
    add("pm25_valid_hours_24h", C.station_window_count(~np.isnan(obs["pm25"]), sid_codes, 24), "missingness", "CPCB", "(t-24h, t]",
        "valid PM2.5 readings in the last 24 h")
    _, age = C.last_observed(obs["pm25"], pos, sid_codes)
    add("hours_since_pm25", np.minimum(age, 720), "missingness", "CPCB", "<= t", "hours since the last valid PM2.5 reading (cap 720)")
    add("pm10_reported_frac_30d", C.station_window_count(~np.isnan(obs["pm10"]), sid_codes, 720) / np.minimum(pos + 1, 720),
        "missingness", "CPCB", "(t-720h, t]", "share of the last 30 days with a PM10 reading (0 = no PM10 sensor)")
    # --- meteorology at t
    keys = pd.DataFrame({"era5_file": prep.StationId.map(st.era5_file).to_numpy(), "Datetime": prep.Datetime.to_numpy()})
    met_cols = [c for c in era5.columns if c not in ("era5_file", "Datetime", "wind_from")]
    m = keys.merge(era5[["era5_file", "Datetime", *met_cols]], on=["era5_file", "Datetime"], how="left")
    for c in met_cols:
        add(f"met_{c}", m[c].to_numpy(), "meteorology", "ERA5", "<= t", MET_DESC[c])
    tgt = keys.assign(Datetime=keys.Datetime + pd.Timedelta(hours=C.HORIZON)).merge(
        era5[["era5_file", "Datetime", *ABLATION]], on=["era5_file", "Datetime"], how="left")
    abl = {f"abl_tgt_{c}": tgt[c].to_numpy("float32")[rows] for c in ABLATION}
    del m, tgt
    # --- fires
    fh = fire_hourly(stations, fires, era5)
    f = prep[["StationId", "Datetime"]].merge(fh, on=["StationId", "Datetime"], how="left").fillna(0)
    for col, w, name, desc in [("c100", 24, "fire_count_100km_24h", "fires within 100 km, last 24 h"),
                               ("c300", 24, "fire_count_300km_24h", "fires within 300 km, last 24 h"),
                               ("c300", 72, "fire_count_300km_72h", "fires within 300 km, last 72 h"),
                               ("c300", 168, "fire_count_300km_168h", "fires within 300 km, last 7 days"),
                               ("frp300", 24, "fire_frp_300km_24h", "summed fire radiative power within 300 km, 24 h (MW)"),
                               ("up300", 24, "fire_upwind_300km_24h", "fires within 300 km weighted by how upwind they are, 24 h")]:
        v = pd.Series(f[col].to_numpy("float64"))
        cs = v.groupby(sid_codes).cumsum()
        win = (cs - cs.groupby(sid_codes).shift(w).fillna(0)).to_numpy()
        add(name, win, "fire", "NASA FIRMS", f"detected + 3 h <= t, last {w} h", desc)
    # --- calendar of the TARGET hour
    tt = prep.Datetime + pd.Timedelta(hours=C.HORIZON)
    for k, (x, period) in {"hour": (tt.dt.hour, 24), "dow": (tt.dt.dayofweek, 7), "month": (tt.dt.month - 1, 12),
                           "doy": (tt.dt.dayofyear - 1, 365.25)}.items():
        add(f"{k}_sin", np.sin(2 * np.pi * x / period), "calendar", "calendar", "t+24h", f"{k} of the target hour (sine)")
        add(f"{k}_cos", np.cos(2 * np.pi * x / period), "calendar", "calendar", "t+24h", f"{k} of the target hour (cosine)")
    add("is_weekend", tt.dt.dayofweek >= 5, "calendar", "calendar", "t+24h", "target hour on Saturday/Sunday")
    cal = pd.DataFrame({"date": tt.dt.normalize().astype("datetime64[ns]")}).merge(calendar, on="date", how="left")
    add("is_public_holiday", cal.is_public_holiday, "calendar", "calendar", "t+24h", "target day is a public holiday")
    add("is_diwali", cal.is_diwali, "calendar", "calendar", "t+24h", "target day is Diwali")
    add("diwali_window", cal.diwali_window, "calendar", "calendar", "t+24h", "target day within ±3 days of Diwali")
    add("days_from_diwali", np.clip(cal.days_from_diwali, -60, 60), "calendar", "calendar", "t+24h", "days from Diwali (clipped to ±60)")
    meta = {"is_lockdown": cal.is_lockdown.to_numpy("float32")[rows], "covid_phase": cal.covid_phase.to_numpy()[rows]}
    # --- station
    add("latitude", prep.StationId.map(st.latitude), "station", "metadata", "static", "station latitude")
    add("longitude", prep.StationId.map(st.longitude), "station", "metadata", "static", "station longitude")

    res = pd.DataFrame(out)
    for k, v in {**abl, **meta}.items():
        res[k] = v
    return res


def feature_registry() -> pd.DataFrame:
    return pd.DataFrame(REGISTRY)


IDS = ["StationId", "City", "State", "datetime", "target_datetime", "split", "station_in_train",
       "target_pm25_t24", "target_poor_t24"]
NON_FEATURES = set(IDS) | {f"abl_tgt_{c}" for c in ABLATION} | {"is_lockdown", "covid_phase", "target_year", "fold_city"}
