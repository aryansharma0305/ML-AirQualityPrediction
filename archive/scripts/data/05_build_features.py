"""Merge CPCB + ERA5 + FIRMS + calendar into one station-day table for next-day PM2.5 forecasting.

Task (one row = station s, day D, forecast issued at the end of day D, IST):
  regression     target_pm25_next_day = mean PM2.5 on day D+1 (needs >= 16 valid hours, CPCB rule)
  classification target_poor_next_day = target_pm25_next_day > 90 ug/m3 (start of CPCB "Poor" band)

Leakage rules
  * Every forecast feature uses data observed up to the end of day D only, except calendar/time
    features of the target day, which are known in advance.
  * AQI and AQI_Bucket are never read (they are built from the same-period sub-indices).
  * Columns prefixed `abl_tgtday_` are ERA5 weather ON the target day: a "nowcast / perfect forecast"
    ablation only. They are NOT forecast features (see feature_dictionary.csv, use_in_forecast).

Time zones: CPCB = IST. ERA5 and FIRMS are UTC and are shifted +5:30 before assigning a day.

Inputs : dataset/raw/{cpcb_kaggle,era5_openmeteo,firms_viirs}, dataset/metadata/*
Outputs: dataset/interim/era5_cell_day.parquet, dataset/interim/firms_station_day.parquet
         dataset/processed/station_day_features.{parquet,csv}
         dataset/processed/feature_dictionary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, META = ROOT / "dataset" / "raw", ROOT / "dataset" / "metadata"
INTERIM, PROC = ROOT / "dataset" / "interim", ROOT / "dataset" / "processed"
INTERIM.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)

from archive.scripts.data.qc import POLS as ALL_POLS, SAFE as ALL_SAFE, load_clean_grid

POLS = [p for p in ALL_POLS if p != "Xylene"]                  # Xylene dropped (78% missing)
SAFE = {p: ALL_SAFE[p] for p in POLS}                          # PM2.5 -> pm25
PCOLS = list(SAFE.values())
MIN_HOURS = 16                                                 # CPCB 24-h average completeness
POOR = 90
IST = pd.Timedelta(hours=5, minutes=30)
TEST_END = pd.Timestamp("2020-06-30")

FEATURES: list[dict] = []


def reg(name, group, desc, forecast=True):
    FEATURES.append({"feature": name, "group": group, "description": desc, "use_in_forecast": forecast})


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- CPCB hourly
def load_hourly() -> pd.DataFrame:
    h = load_clean_grid()[["StationId", "Datetime", *PCOLS]]    # QC-cleaned complete hourly grid (qc.py)
    h["StationId"] = h.StationId.astype(str)
    h["date"] = h.Datetime.dt.normalize()
    log(f"hourly grid: {len(h):,} rows, {h.StationId.nunique()} stations")
    return h


def hourly_window_features(h: pd.DataFrame) -> pd.DataFrame:
    """Values at 23:00 of day D = the forecast issue time."""
    at23 = h.Datetime.dt.hour == 23
    out = h.loc[at23, ["StationId", "date"]].copy()
    g = h.groupby("StationId", sort=False)
    for p, label in (("pm25", "PM2.5"), ("pm10", "PM10")):
        for w in (6, 24, 72):
            r = g[p].rolling(w, min_periods=max(2, w // 2))
            for stat in ("mean", "max", "std"):
                s = getattr(r, stat)().reset_index(level=0, drop=True)
                name = f"{p}_roll{w}h_{stat}"
                out[name] = s.loc[out.index].astype("float32")
                reg(name, "rolling_pollutant", f"{stat} of hourly {label} over the {w} h ending 23:00 of day D")
    for p in ("pm25", "pm10", "no2", "co", "o3"):
        name = f"{p}_last_hour"
        out[name] = h.loc[at23, p].astype("float32")
        reg(name, "lagged_pollutant", f"hourly {p.upper()} at 23:00 of day D (1 h before target day)")
    return out


# --------------------------------------------------------------------------- CPCB daily + target
def daily_table(h: pd.DataFrame) -> pd.DataFrame:
    grp = h.groupby(["StationId", "date"], sort=True)
    d = grp[PCOLS].mean().astype("float32")
    d.columns = [f"{c}_mean_d0" for c in PCOLS]
    d["pm25_hours_d0"] = grp["pm25"].count().astype("int16")
    d = d.reset_index()                                        # grid is complete -> consecutive days
    for c, label in zip(PCOLS, POLS):
        reg(f"{c}_mean_d0", "pollutant_today", f"daily mean {label} on day D")

    g = d.groupby("StationId", sort=False)
    lags = {"pm25": (1, 2, 6), "pm10": (1, 6), "no2": (1,), "co": (1,)}
    for p, ks in lags.items():
        for k in ks:
            name = f"{p}_mean_lag{k}d"
            d[name] = g[f"{p}_mean_d0"].shift(k)
            note = " (same weekday as target, = lag 168 h)" if k == 6 else ""
            reg(name, "lagged_pollutant", f"daily mean {p.upper()} on day D-{k}{note}")
    d["pm25_roll7d_mean"] = g["pm25_mean_d0"].transform(lambda s: s.rolling(7, min_periods=4).mean())
    reg("pm25_roll7d_mean", "rolling_pollutant", "mean of daily PM2.5 over days D-6..D")
    d["pm25_delta_1d"] = d.pm25_mean_d0 - d.pm25_mean_lag1d
    reg("pm25_delta_1d", "lagged_pollutant", "change in daily PM2.5 from D-1 to D")

    reg("pm25_hours_d0", "missingness", "number of valid hourly PM2.5 values on day D (0-24)")
    for p in ("pm25", "pm10", "no2", "o3", "co", "so2"):
        d[f"is_missing_{p}_d0"] = d[f"{p}_mean_d0"].isna().astype("int8")
        reg(f"is_missing_{p}_d0", "missingness", f"1 if no {p.upper()} measured at all on day D")

    nxt_mean = g["pm25_mean_d0"].shift(-1)
    nxt_hours = g["pm25_hours_d0"].shift(-1)
    d["target_pm25_next_day"] = nxt_mean.where(nxt_hours >= MIN_HOURS)
    d["target_date"] = d.date + pd.Timedelta(days=1)
    return d


# --------------------------------------------------------------------------- ERA5
ERA5_AGG = {
    "t2m_mean": ("temperature_2m", "mean", "2 m air temperature, daily mean (degC)"),
    "t2m_max": ("temperature_2m", "max", "2 m air temperature, daily max (degC)"),
    "t2m_min": ("temperature_2m", "min", "2 m air temperature, daily min (degC)"),
    "d2m_mean": ("dew_point_2m", "mean", "2 m dewpoint, daily mean (degC)"),
    "rh_mean": ("rh", "mean", "relative humidity from T and Td (Magnus), daily mean (%)"),
    "sp_mean": ("surface_pressure", "mean", "surface pressure, daily mean (hPa)"),
    "precip_sum": ("precipitation", "sum", "total precipitation, daily sum (mm)"),
    "ws_mean": ("wind_speed_10m", "mean", "10 m wind speed, daily mean (m/s)"),
    "u_mean": ("u", "mean", "10 m zonal wind u (from speed/direction), daily mean (m/s)"),
    "v_mean": ("v", "mean", "10 m meridional wind v, daily mean (m/s)"),
    "blh_mean": ("boundary_layer_height", "mean", "boundary layer height, daily mean (m)"),
    "blh_min": ("boundary_layer_height", "min", "boundary layer height, daily min - night inversion (m)"),
    "blh_max": ("boundary_layer_height", "max", "boundary layer height, daily max (m)"),
    "vent_mean": ("vent", "mean", "ventilation index = BLH x wind speed, daily mean (m2/s)"),
    "cloud_mean": ("cloud_cover", "mean", "total cloud cover, daily mean (%)"),
    "ssrd_mean": ("shortwave_radiation", "mean", "surface shortwave radiation, daily mean (W/m2)"),
}
ABLATION = ["t2m_mean", "rh_mean", "ws_mean", "blh_mean", "vent_mean", "precip_sum"]


def era5_cell_day() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "era5_openmeteo").glob("era5_*.csv*")):
        e = pd.read_csv(f)
        e["date"] = (pd.to_datetime(e.datetime_utc) + IST).dt.normalize()
        T, Td = e.temperature_2m, e.dew_point_2m
        e["rh"] = 100 * np.exp(17.625 * Td / (243.04 + Td) - 17.625 * T / (243.04 + T))
        rad = np.deg2rad(e.wind_direction_10m)                 # meteorological "from" direction
        e["u"], e["v"] = -e.wind_speed_10m * np.sin(rad), -e.wind_speed_10m * np.cos(rad)
        e["vent"] = e.boundary_layer_height * e.wind_speed_10m
        a = e.groupby("date").agg(**{k: (c, fn) for k, (c, fn, _) in ERA5_AGG.items()})
        a["era5_file"] = f.name.removesuffix(".gz")
        frames.append(a.reset_index())
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(INTERIM / "era5_cell_day.parquet", index=False)
    log(f"ERA5 cell-days: {len(out):,}")
    return out


# --------------------------------------------------------------------------- FIRMS
def firms_station_day(st: pd.DataFrame, met: pd.DataFrame) -> pd.DataFrame:
    cols = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "type"]
    fires = pd.concat([pd.read_csv(f, usecols=cols) for f in sorted((RAW / "firms_viirs").glob("*.csv*"))])
    n_all = len(fires)
    fires = fires[(fires["type"] == 0) & (fires.confidence != "l")]     # vegetation fires, nominal/high conf
    t = (pd.to_datetime(fires.acq_date) + pd.to_timedelta(fires.acq_time // 100, unit="h")
         + pd.to_timedelta(fires.acq_time % 100, unit="m") + IST)
    fires = fires.assign(date=t.dt.normalize())
    log(f"FIRMS: kept {len(fires):,} of {n_all:,} detections (type 0, confidence n/h)")

    # station wind-FROM direction per day, for the upwind weighting
    w = st[["StationId", "era5_file"]].merge(met[["era5_file", "date", "u_mean", "v_mean"]], on="era5_file")
    w["wind_from"] = np.degrees(np.arctan2(-w.u_mean, -w.v_mean)) % 360
    wind = w.pivot(index="date", columns="StationId", values="wind_from").reindex(columns=st.StationId)

    slat, slon = np.radians(st.latitude.to_numpy())[:, None], np.radians(st.longitude.to_numpy())[:, None]
    rows = []
    for date, fd in fires.groupby("date"):
        flat, flon = np.radians(fd.latitude.to_numpy())[None, :], np.radians(fd.longitude.to_numpy())[None, :]
        dlat, dlon = flat - slat, flon - slon
        a = np.sin(dlat / 2) ** 2 + np.cos(slat) * np.cos(flat) * np.sin(dlon / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
        bearing = np.degrees(np.arctan2(np.sin(dlon) * np.cos(flat),
                                        np.cos(slat) * np.sin(flat) - np.sin(slat) * np.cos(flat) * np.cos(dlon)))
        theta = wind.loc[date].to_numpy()[:, None] if date in wind.index else np.full((len(st), 1), np.nan)
        upw = np.clip(np.cos(np.radians(bearing - theta)), 0, None)   # 1 = fire directly upwind, 0 = crosswind/downwind
        in100, in300 = dist <= 100, dist <= 300
        rows.append(pd.DataFrame({
            "StationId": st.StationId.to_numpy(), "date": date,
            "fire_count_100km": in100.sum(1), "fire_count_300km": in300.sum(1),
            "fire_frp_sum_300km": (in300 * fd.frp.to_numpy()[None, :]).sum(1),
            "fire_upwind_300km": (in300 * upw).sum(1)}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(INTERIM / "firms_station_day.parquet", index=False)
    return out


# --------------------------------------------------------------------------- assemble
def main():
    st = pd.read_csv(META / "station_era5_cell.csv")
    meta = pd.read_csv(META / "stations_with_coords.csv")[["StationId", "State"]]
    st = st.merge(meta, on="StationId")

    h = load_hourly()
    hw = hourly_window_features(h)
    d = daily_table(h)
    del h
    df = d.merge(hw, on=["StationId", "date"], how="left")
    log(f"station-days: {len(df):,}")

    # ERA5 on day D (forecast) and on target day (ablation only)
    met = era5_cell_day()
    df = df.merge(st[["StationId", "era5_file"]], on="StationId", how="left")
    today = met.rename(columns={k: f"met_{k}" for k in ERA5_AGG})
    df = df.merge(today, on=["era5_file", "date"], how="left")
    for k, (_, _, desc) in ERA5_AGG.items():
        reg(f"met_{k}", "meteorology_era5", f"{desc}, day D")
    tgt = met[["era5_file", "date", *ABLATION]].rename(columns={"date": "target_date",
                                                                **{k: f"abl_tgtday_{k}" for k in ABLATION}})
    df = df.merge(tgt, on=["era5_file", "target_date"], how="left")
    for k in ABLATION:
        reg(f"abl_tgtday_{k}", "ablation_nowcast", f"{ERA5_AGG[k][2]}, TARGET day D+1 (perfect-forecast upper bound)",
            forecast=False)

    # FIRMS
    fire = firms_station_day(st, met)
    df = df.merge(fire, on=["StationId", "date"], how="left")
    fcols = ["fire_count_100km", "fire_count_300km", "fire_frp_sum_300km", "fire_upwind_300km"]
    df[fcols] = df[fcols].fillna(0).astype("float32")          # no detection that day = 0 fires
    df["fire_count_300km_3d"] = df.groupby("StationId", sort=False).fire_count_300km.transform(
        lambda s: s.rolling(3, min_periods=1).sum())
    for name, desc in [("fire_count_100km", "vegetation-fire detections within 100 km, day D"),
                       ("fire_count_300km", "vegetation-fire detections within 300 km, day D"),
                       ("fire_frp_sum_300km", "summed fire radiative power within 300 km, day D (MW)"),
                       ("fire_upwind_300km", "fires within 300 km weighted by max(0, cos(bearing - wind-from dir)), day D"),
                       ("fire_count_300km_3d", "fire detections within 300 km summed over D-2..D")]:
        reg(name, "fire_firms", desc)

    # calendar + time of the TARGET day (known in advance)
    cal = pd.read_csv(META / "calendar_india.csv", parse_dates=["date"]).rename(columns={"date": "target_date"})
    cal["covid_phase_code"] = cal.covid_phase.astype("category").cat.codes
    df = df.merge(cal.drop(columns=["holiday_name", "covid_phase"]), on="target_date", how="left")
    td = df.target_date
    two_pi = 2 * np.pi
    df["dow_sin"], df["dow_cos"] = np.sin(two_pi * td.dt.day_of_week / 7), np.cos(two_pi * td.dt.day_of_week / 7)
    df["month_sin"], df["month_cos"] = np.sin(two_pi * (td.dt.month - 1) / 12), np.cos(two_pi * (td.dt.month - 1) / 12)
    df["doy_sin"], df["doy_cos"] = np.sin(two_pi * td.dt.day_of_year / 365.25), np.cos(two_pi * td.dt.day_of_year / 365.25)
    df["is_weekend"] = (td.dt.day_of_week >= 5).astype("int8")
    df["season"] = td.dt.month.map({1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 2, 10: 3, 11: 3, 12: 3})
    for name, desc in [("dow_sin", "day of week, sine"), ("dow_cos", "day of week, cosine"),
                       ("month_sin", "month, sine"), ("month_cos", "month, cosine"),
                       ("doy_sin", "day of year, sine"), ("doy_cos", "day of year, cosine"),
                       ("is_weekend", "Saturday/Sunday"),
                       ("season", "IMD season: 0 winter, 1 pre-monsoon, 2 monsoon, 3 post-monsoon"),
                       ("is_public_holiday", "Indian public holiday (holidays package)"),
                       ("is_diwali", "Diwali (Lakshmi Puja) day"), ("diwali_window", "within +-3 days of Diwali"),
                       ("days_from_diwali", "days since (+) / until (-) that year's Diwali"),
                       ("is_lockdown", "COVID-19 national lockdown phase 1-4"),
                       ("covid_phase_code", "COVID phase (pre / janata curfew / lockdown 1-4 / unlock), coded")]:
        reg(name, "calendar_time", f"{desc} - target day D+1")

    # station identity / location
    df = df.merge(st[["StationId", "City", "State", "latitude", "longitude"]], on="StationId", how="left")
    for c in ("StationId", "City", "State"):
        df[f"{c.lower()}_code"] = df[c].astype("category").cat.codes.astype("int16")
    for name, desc in [("latitude", "station latitude"), ("longitude", "station longitude"),
                       ("stationid_code", "station, label-encoded"), ("city_code", "city, label-encoded"),
                       ("state_code", "state, label-encoded")]:
        reg(name, "station", desc)

    # targets, split, final selection
    df = df[df.target_pm25_next_day.notna() & (df.target_date <= TEST_END)].copy()
    df["target_poor_next_day"] = (df.target_pm25_next_day > POOR).astype("int8")
    df["split"] = np.select([df.target_date.dt.year <= 2018, df.target_date.dt.year == 2019], ["train", "val"], "test")

    fd = pd.DataFrame(FEATURES)
    assert fd.feature.is_unique, fd.feature[fd.feature.duplicated()].tolist()
    ids = ["StationId", "City", "State", "date", "target_date", "split"]
    targets = ["target_pm25_next_day", "target_poor_next_day"]
    df = df[ids + targets + fd.feature.tolist()]
    num = df.select_dtypes("float64").columns
    df[num] = df[num].astype("float32")

    df.to_parquet(PROC / "station_day_features.parquet", index=False)
    df.to_csv(PROC / "station_day_features.csv", index=False)
    fd["pct_missing"] = (df[fd.feature].isna().mean() * 100).round(1).to_numpy()
    fd.to_csv(PROC / "feature_dictionary.csv", index=False)

    n_fc = int(fd.use_in_forecast.sum())
    print(f"rows: {len(df):,}  stations: {df.StationId.nunique()}  cities: {df.City.nunique()}")
    print(f"forecast features: {n_fc}   ablation-only: {len(fd) - n_fc}   targets: 2   id/split cols: {len(ids)}")
    print(fd[fd.use_in_forecast].groupby("group").size().to_string())
    print(df.groupby("split").agg(rows=("StationId", "size"), stations=("StationId", "nunique"),
                                  poor_rate=("target_poor_next_day", "mean"),
                                  start=("target_date", "min"), end=("target_date", "max")).to_string())


if __name__ == "__main__":
    main()
