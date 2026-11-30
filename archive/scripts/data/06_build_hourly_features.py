"""Station-hour table for 24-h-ahead PM2.5 forecasting (CPCB + ERA5 + FIRMS + calendar).

One row = station s, issue time t (IST, hourly). Every forecast feature uses data observed at or
before t. Targets:
  target_pm25_t24          PM2.5 at t+24 h                                       (primary regression)
  target_poor_t24          target_pm25_t24 > 90 ug/m3                            (primary classification)
  target_pm25_next24h_mean mean PM2.5 over t+1..t+24 (>= 16 valid h, CPCB rule)  (alternative)
  target_poor_next24h      target_pm25_next24h_mean > 90 - the actual CPCB 24-h "Poor" definition

Alignment (all times IST):
  * CPCB hour t (station_hour.csv `Datetime`, already IST).
  * ERA5 is UTC at hh:00, i.e. IST hh:30. The latest ERA5 hour at or before CPCB hour t is
    t - 30 min, so ERA5 UTC time u is assigned to CPCB hour u + 6 h.
  * FIRMS detection at IST time x counts from CPCB hour ceil(x) onward (never before detection).
  * Calendar/time features describe the TARGET hour t+24 (known in advance).
  * `abl_tgt_*` = ERA5 at the target hour: nowcast / perfect-forecast ablation only, not a forecast feature.

Data preparation:
  * Input is the QC-cleaned hourly grid from qc.py (faulty readings set to NaN; see qc_summary.csv).
  * Xylene is dropped: 78% missing, and 40% of what remains are placeholder zeros.
  * Targets and all `missingness` features come from the cleaned series BEFORE imputation.
  * --impute decides how pollutant gaps are filled before lags/rolling windows are computed:
      none     NaN kept (tree models with native NaN support, e.g. LightGBM/XGBoost/HistGB)
      ffill    forward-fill up to 6 h within a station, then the seasonal profile for longer gaps
      profile  seasonal profile only: median for station x month x hour over the TRAINING period
               (2015-2018); fallback city x month x hour, then all-station month x hour.
    Both fills use only past information or training-period statistics. Linear interpolation
    is not offered: it fills a gap using the next reading, which is the future at forecast time.
  * The first 168 h of every station are a warm-up, so every lag and rolling window is defined.
    Rows are identical across the three variants (same keys, same targets).

Outputs (<m> = none | ffill | profile):
         dataset/processed/station_hour_features_<m>.parquet         all rows with a valid target
         dataset/processed/station_hour_features_<m>_sample.parquet  stratified sample, identical rows across <m>
         dataset/processed/feature_dictionary_hourly.csv             written by --impute none (% missing before imputation)
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from archive.scripts.data.qc import POLS as ALL_POLS, SAFE as ALL_SAFE, load_clean_grid

ROOT = Path(__file__).resolve().parents[2]
RAW, META = ROOT / "dataset" / "raw", ROOT / "dataset" / "metadata"
PROC = ROOT / "dataset" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

POLS = [p for p in ALL_POLS if p != "Xylene"]
SAFE = {p: ALL_SAFE[p] for p in POLS}
PCOLS = list(SAFE.values())
TRAIN_END = pd.Timestamp("2018-12-31 23:00")
WARMUP = 168
FFILL_LIMIT = 6
H = 24                                  # forecast horizon (hours)
MIN_HOURS = 16
POOR = 90
TEST_END = pd.Timestamp("2020-06-30 23:00")
SAMPLE_ROWS = 250_000
SEED = 42

F: dict[str, np.ndarray] = {}           # feature name -> float32 array aligned with the hourly grid
DOC: list[dict] = []


def add(name, values, group, desc, forecast=True):
    F[name] = np.asarray(values, dtype="float32")
    DOC.append({"feature": name, "group": group, "description": desc, "use_in_forecast": forecast})


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------- CPCB grid
def load_grid() -> pd.DataFrame:
    h = load_clean_grid().drop(columns=["xylene"])             # complete hourly grid, QC-cleaned
    log(f"hourly grid (QC-cleaned): {len(h):,} rows")
    return h


def missingness_and_targets(h: pd.DataFrame) -> dict:
    """From the cleaned, NOT imputed series."""
    g = h.groupby("StationId", sort=False, observed=True)
    add("pm25_valid_hours_24h", g.pm25.rolling(24, min_periods=1).count().reset_index(level=0, drop=True).sort_index(),
        "missingness", "number of valid PM2.5 hours in the 24 h ending at t")
    pos = g.cumcount().to_numpy().astype("float64")
    last = pd.Series(np.where(h.pm25.notna(), pos, np.nan)).groupby(h.StationId.to_numpy()).ffill().to_numpy()
    add("hours_since_pm25", np.nan_to_num(np.minimum(pos - last, 720), nan=720), "missingness",
        "hours since the last valid PM2.5 reading (capped at 720 = 30 days, also used if none yet)")
    for p, label in zip(PCOLS, POLS):
        add(f"is_missing_{p}_t0", h[p].isna(), "missingness", f"1 if {label} was missing at t (before imputation)")

    T = {"target_pm25_t24": g.pm25.shift(-H).to_numpy("float32")}
    roll24 = g.pm25.rolling(24, min_periods=MIN_HOURS).mean().reset_index(level=0, drop=True).sort_index()
    T["target_pm25_next24h_mean"] = roll24.groupby(h.StationId.to_numpy()).shift(-H).to_numpy("float32")
    T["warm"] = (pos >= WARMUP)
    return T


def impute(h: pd.DataFrame, method: str, st: pd.DataFrame):
    if method == "none":
        return
    sid = h.StationId.astype(str)
    keys = pd.DataFrame({"StationId": sid.to_numpy(), "City": sid.map(st.set_index("StationId").City).to_numpy(),
                         "month": h.Datetime.dt.month.to_numpy(), "hour": h.Datetime.dt.hour.to_numpy()})
    train = (h.Datetime <= TRAIN_END).to_numpy()
    tr = pd.concat([keys[train].reset_index(drop=True), h.loc[train, PCOLS].reset_index(drop=True)], axis=1)
    before = h[PCOLS].isna().sum()

    if method == "ffill":
        h[PCOLS] = h.groupby("StationId", observed=True)[PCOLS].ffill(limit=FFILL_LIMIT)
    after_ffill = h[PCOLS].isna().sum()

    # seasonal profile from the training period: station -> city -> all stations
    for level in (["StationId", "month", "hour"], ["City", "month", "hour"], ["month", "hour"]):
        prof = tr.groupby(level)[PCOLS].median().astype("float32").reset_index()
        fill = keys[level].merge(prof, on=level, how="left")[PCOLS]
        h[PCOLS] = h[PCOLS].fillna(fill)
        del fill, prof
    assert h[PCOLS].notna().all().all(), h[PCOLS].isna().sum()
    rep = pd.DataFrame({"missing": before, "filled_by_ffill": before - after_ffill, "filled_by_profile": after_ffill})
    log(f"imputation ({method}):\n{rep.to_string()}")


def pollutant_features(h: pd.DataFrame):
    g = h.groupby("StationId", sort=False, observed=True)
    for p, label in zip(PCOLS, POLS):
        add(f"{p}_t0", h[p], "pollutant_now", f"{label} at issue time t (= {H} h before the target hour)")

    lags = {"pm25": (1, 2, 3, 6, 12, 24, 144), "pm10": (1, 24, 144), "no2": (1, 24), "co": (1, 24), "o3": (1, 24)}
    for p, ks in lags.items():
        for k in ks:
            note = " (same hour-of-day, one week before the target)" if k == 144 else ""
            add(f"{p}_lag{k}h", g[p].shift(k), "lagged_pollutant", f"{p.upper()} at t-{k} h{note}")
    add("pm25_delta_1h", h.pm25 - F["pm25_lag1h"], "lagged_pollutant", "PM2.5 change from t-1 to t")

    for p in ("pm25", "pm10"):
        for w in (6, 24, 72):
            r = g[p].rolling(w, min_periods=max(2, w // 2))
            for stat in ("mean", "max", "std"):
                add(f"{p}_roll{w}h_{stat}", getattr(r, stat)().reset_index(level=0, drop=True).sort_index(),
                    "rolling_pollutant", f"{stat} of {p.upper()} over the {w} h ending at t (inclusive)")
    add("pm25_roll168h_mean", g.pm25.rolling(168, min_periods=84).mean().reset_index(level=0, drop=True).sort_index(),
        "rolling_pollutant", "mean PM2.5 over the 168 h (7 days) ending at t")
    for p in ("no2", "co"):
        add(f"{p}_roll24h_mean", g[p].rolling(24, min_periods=12).mean().reset_index(level=0, drop=True).sort_index(),
            "rolling_pollutant", f"mean {p.upper()} over the 24 h ending at t")


# ------------------------------------------------------------------------------------------ ERA5
ERA5_VARS = {
    "t2m": ("temperature_2m", "2 m air temperature (degC)"),
    "d2m": ("dew_point_2m", "2 m dewpoint (degC)"),
    "rh": ("rh", "relative humidity from T and Td, Magnus (%)"),
    "sp": ("surface_pressure", "surface pressure (hPa)"),
    "precip": ("precipitation", "precipitation in the preceding hour (mm)"),
    "ws": ("wind_speed_10m", "10 m wind speed (m/s)"),
    "u": ("u", "10 m zonal wind u (m/s)"),
    "v": ("v", "10 m meridional wind v (m/s)"),
    "blh": ("boundary_layer_height", "boundary layer height (m)"),
    "vent": ("vent", "ventilation index = BLH x wind speed (m2/s)"),
    "cloud": ("cloud_cover", "total cloud cover (%)"),
    "ssrd": ("shortwave_radiation", "surface shortwave radiation (W/m2)"),
}
ABLATION = ["t2m", "rh", "ws", "blh", "vent", "precip"]


def load_era5() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "era5_openmeteo").glob("era5_*.csv*")):
        e = pd.read_csv(f)
        e["Datetime"] = (pd.to_datetime(e.datetime_utc) + pd.Timedelta(hours=6)).astype("datetime64[ns]")  # CPCB hour it serves
        T, Td = e.temperature_2m, e.dew_point_2m
        e["rh"] = 100 * np.exp(17.625 * Td / (243.04 + Td) - 17.625 * T / (243.04 + T))
        rad = np.deg2rad(e.wind_direction_10m)
        e["u"], e["v"] = -e.wind_speed_10m * np.sin(rad), -e.wind_speed_10m * np.cos(rad)
        e["vent"] = e.boundary_layer_height * e.wind_speed_10m
        e = e[["Datetime", *[c for c, _ in ERA5_VARS.values()]]].rename(columns={c: k for k, (c, _) in ERA5_VARS.items()})
        e["era5_file"] = f.name.removesuffix(".gz")
        frames.append(e)
    e = pd.concat(frames, ignore_index=True)
    e[list(ERA5_VARS)] = e[list(ERA5_VARS)].astype("float32")
    return e


def era5_features(h: pd.DataFrame, cell: pd.Series, e: pd.DataFrame):
    keys = pd.DataFrame({"era5_file": cell.to_numpy(), "Datetime": h.Datetime.to_numpy()})
    now = keys.merge(e, on=["era5_file", "Datetime"], how="left")
    assert len(now) == len(h)
    for k, (_, desc) in ERA5_VARS.items():
        add(f"met_{k}", now[k], "meteorology_era5", f"{desc} at t")
    g = now.groupby(h.StationId.to_numpy(), sort=False)
    for k, fn, desc in [("blh", "mean", "mean boundary layer height"), ("blh", "min", "minimum boundary layer height (night inversion)"),
                        ("vent", "mean", "mean ventilation index"), ("ws", "mean", "mean wind speed"),
                        ("precip", "sum", "total precipitation"), ("rh", "mean", "mean relative humidity")]:
        add(f"met_{k}_24h_{fn}", getattr(g[k].rolling(24, min_periods=12), fn)().reset_index(level=0, drop=True).sort_index(),
            "meteorology_era5", f"{desc} over the 24 h ending at t")
    wind_from = (np.degrees(np.arctan2(-now.u, -now.v)) % 360).to_numpy("float32")
    del now, g
    keys["Datetime"] = keys.Datetime + pd.Timedelta(hours=H)
    tgt = keys.merge(e[["era5_file", "Datetime", *ABLATION]], on=["era5_file", "Datetime"], how="left")
    for k in ABLATION:
        add(f"abl_tgt_{k}", tgt[k], "ablation_nowcast",
            f"{ERA5_VARS[k][1]} at the TARGET hour t+24 (perfect-forecast upper bound)", forecast=False)
    return wind_from


# ----------------------------------------------------------------------------------------- FIRMS
def fire_features(h: pd.DataFrame, st: pd.DataFrame, wind_from: np.ndarray):
    cols = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "type"]
    fires = pd.concat([pd.read_csv(f, usecols=cols) for f in sorted((RAW / "firms_viirs").glob("*.csv*"))])
    fires = fires[(fires["type"] == 0) & (fires.confidence != "l")]
    t = (pd.to_datetime(fires.acq_date) + pd.to_timedelta(fires.acq_time // 100, unit="h")
         + pd.to_timedelta(fires.acq_time % 100, unit="m") + pd.Timedelta(hours=5, minutes=30))
    fires = fires.assign(Datetime=t.dt.ceil("h").astype("datetime64[ns]"))
    log(f"FIRMS: {len(fires):,} vegetation-fire detections (type 0, confidence n/h)")

    # wind-from at each station's ERA5 cell, hour by hour (from the grid itself)
    wf = pd.DataFrame({"StationId": h.StationId.astype(str).to_numpy(), "Datetime": h.Datetime.to_numpy(), "wf": wind_from})
    wf = wf.pivot(index="Datetime", columns="StationId", values="wf").reindex(columns=st.StationId)

    slat, slon = np.radians(st.latitude.to_numpy())[:, None], np.radians(st.longitude.to_numpy())[:, None]
    out = []
    for when, fd in fires.groupby("Datetime"):
        flat, flon = np.radians(fd.latitude.to_numpy())[None, :], np.radians(fd.longitude.to_numpy())[None, :]
        dlat, dlon = flat - slat, flon - slon
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin(dlat / 2) ** 2 + np.cos(slat) * np.cos(flat) * np.sin(dlon / 2) ** 2))
        in300 = dist <= 300
        if not in300.any():
            continue
        bearing = np.degrees(np.arctan2(np.sin(dlon) * np.cos(flat),
                                        np.cos(slat) * np.sin(flat) - np.sin(slat) * np.cos(flat) * np.cos(dlon)))
        theta = wf.loc[when].to_numpy()[:, None] if when in wf.index else np.full((len(st), 1), np.nan)
        upw = np.nan_to_num(np.clip(np.cos(np.radians(bearing - theta)), 0, None))
        out.append(pd.DataFrame({"StationId": st.StationId.to_numpy(), "Datetime": when,
                                 "c100": (dist <= 100).sum(1), "c300": in300.sum(1),
                                 "frp300": (in300 * fd.frp.to_numpy()[None, :]).sum(1),
                                 "up300": (in300 * upw).sum(1)}))
    fh = pd.concat(out, ignore_index=True)
    fh = fh[fh.c300 > 0]

    keys = pd.DataFrame({"StationId": h.StationId.astype(str).to_numpy(), "Datetime": h.Datetime.to_numpy()})
    m = keys.merge(fh, on=["StationId", "Datetime"], how="left").fillna({"c100": 0, "c300": 0, "frp300": 0, "up300": 0})
    g = m.groupby("StationId", sort=False)
    def roll(c, w):
        return g[c].rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).sort_index()
    add("fire_count_100km_24h", roll("c100", 24), "fire_firms", "vegetation-fire detections within 100 km, 24 h ending at t")
    add("fire_count_300km_24h", roll("c300", 24), "fire_firms", "vegetation-fire detections within 300 km, 24 h ending at t")
    add("fire_frp_300km_24h", roll("frp300", 24), "fire_firms", "summed fire radiative power within 300 km, 24 h ending at t (MW)")
    add("fire_upwind_300km_24h", roll("up300", 24), "fire_firms",
        "fires within 300 km weighted by max(0, cos(bearing - wind-from direction at detection hour)), 24 h ending at t")
    add("fire_count_300km_72h", roll("c300", 72), "fire_firms", "vegetation-fire detections within 300 km, 72 h ending at t")


# -------------------------------------------------------------------------------- calendar & station
def calendar_features(h: pd.DataFrame):
    tt = h.Datetime + pd.Timedelta(hours=H)
    two_pi = 2 * np.pi
    cyc = {"hour": (tt.dt.hour, 24), "dow": (tt.dt.day_of_week, 7), "month": (tt.dt.month - 1, 12),
           "doy": (tt.dt.day_of_year, 365.25)}
    for k, (x, period) in cyc.items():
        add(f"{k}_sin", np.sin(two_pi * x / period), "calendar_time", f"{k} of the target hour, sine")
        add(f"{k}_cos", np.cos(two_pi * x / period), "calendar_time", f"{k} of the target hour, cosine")
    add("is_weekend", tt.dt.day_of_week >= 5, "calendar_time", "target hour falls on Saturday/Sunday")
    add("season", tt.dt.month.map({1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 2, 10: 3, 11: 3, 12: 3}),
        "calendar_time", "IMD season of target: 0 winter, 1 pre-monsoon, 2 monsoon, 3 post-monsoon")
    cal = pd.read_csv(META / "calendar_india.csv", parse_dates=["date"])
    cal["date"] = cal.date.astype("datetime64[ns]")
    cal["covid_phase_code"] = cal.covid_phase.astype("category").cat.codes
    c = pd.DataFrame({"date": tt.dt.normalize().astype("datetime64[ns]")}).merge(cal, on="date", how="left")
    for k, desc in [("is_public_holiday", "Indian public holiday"), ("is_diwali", "Diwali (Lakshmi Puja) day"),
                    ("diwali_window", "within +-3 days of Diwali"), ("days_from_diwali", "days since (+)/until (-) Diwali"),
                    ("is_lockdown", "COVID-19 national lockdown phase 1-4"),
                    ("covid_phase_code", "COVID phase (pre / janata curfew / lockdown 1-4 / unlock), coded")]:
        add(k, c[k], "calendar_time", f"{desc} - target day")


def station_features(h: pd.DataFrame, st: pd.DataFrame):
    s = st.set_index("StationId")
    sid = h.StationId.astype(str)
    add("latitude", sid.map(s.latitude), "station", "station latitude")
    add("longitude", sid.map(s.longitude), "station", "station longitude")
    for c in ("StationId", "City", "State"):
        codes = s[c].astype("category").cat.codes if c != "StationId" else pd.Series(np.arange(len(s)), index=s.index)
        add(f"{c.lower()}_code", sid.map(codes), "station", f"{c}, label-encoded")


# ------------------------------------------------------------------------------------------- main
def main():
    st = pd.read_csv(META / "station_era5_cell.csv").merge(
        pd.read_csv(META / "stations_with_coords.csv")[["StationId", "State"]], on="StationId")
    st = st.sort_values("StationId").reset_index(drop=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--impute", choices=["none", "ffill", "profile"], default="none")
    method = ap.parse_args().impute

    h = load_grid()
    T = missingness_and_targets(h)
    impute(h, method, st)
    pollutant_features(h)
    log(f"pollutant features done ({len(F)})")
    e = load_era5()
    cell = h.StationId.astype(str).map(st.set_index("StationId").era5_file)
    wind_from = era5_features(h, cell, e)
    del e
    gc.collect()
    log(f"ERA5 features done ({len(F)})")
    fire_features(h, st, wind_from)
    del wind_from
    log(f"fire features done ({len(F)})")
    calendar_features(h)
    station_features(h, st)

    keep = (~np.isnan(T["target_pm25_t24"]) & T["warm"]
            & ((h.Datetime + pd.Timedelta(hours=H)) <= TEST_END).to_numpy())
    tgt_time = (h.Datetime + pd.Timedelta(hours=H))[keep].reset_index(drop=True)
    city = h.StationId.astype(str).map(st.set_index("StationId").City)[keep].reset_index(drop=True)
    state = h.StationId.astype(str).map(st.set_index("StationId").State)[keep].reset_index(drop=True)
    df = pd.DataFrame({
        "StationId": h.StationId.astype(str)[keep].reset_index(drop=True), "City": city, "State": state,
        "datetime": h.Datetime[keep].reset_index(drop=True), "target_datetime": tgt_time,
        "split": np.select([tgt_time.dt.year <= 2018, tgt_time.dt.year == 2019], ["train", "val"], "test"),
        "target_pm25_t24": T["target_pm25_t24"][keep],
        "target_poor_t24": (T["target_pm25_t24"][keep] > POOR).astype("int8"),
        "target_pm25_next24h_mean": T["target_pm25_next24h_mean"][keep],
    })
    df["target_poor_next24h"] = np.where(df.target_pm25_next24h_mean.isna(), np.nan,
                                         df.target_pm25_next24h_mean > POOR).astype("float32")
    del h, T
    gc.collect()
    feats = pd.DataFrame({name: F.pop(name)[keep] for name in list(F)})   # pop -> free as we go
    df = pd.concat([df, feats], axis=1)
    del feats
    gc.collect()

    fd = pd.DataFrame(DOC)
    assert fd.feature.is_unique
    forecast = fd[fd.use_in_forecast].feature.tolist()
    nan_left = df[forecast].isna().sum()
    if method != "none":
        assert (nan_left == 0).all(), nan_left[nan_left > 0]
    if method == "none":
        fd["pct_missing"] = (df[fd.feature].isna().mean() * 100).round(1).to_numpy()
        fd.to_csv(PROC / "feature_dictionary_hourly.csv", index=False)
    df.to_parquet(PROC / f"station_hour_features_{method}.parquet", index=False)

    # Sample drawn from the row keys only -> identical rows for every --impute variant.
    keys = df[["StationId", "datetime", "target_datetime"]]
    frac = min(1.0, SAMPLE_ROWS / len(df))
    idx = (keys.groupby([keys.StationId, keys.target_datetime.dt.year, keys.target_datetime.dt.month], sort=False)
           .sample(frac=frac, random_state=SEED).index.sort_values())
    sample = df.loc[idx]
    sample.to_parquet(PROC / f"station_hour_features_{method}_sample.parquet", index=False)

    n_fc = int(fd.use_in_forecast.sum())
    print(f"[{method}] full: {len(df):,} rows | sample: {len(sample):,} rows | stations {df.StationId.nunique()} "
          f"| cities {df.City.nunique()} | forecast-feature NaN cells: {int(nan_left.sum()):,}")
    print(f"forecast features: {n_fc}   ablation-only: {len(fd) - n_fc}   targets: 4   id/split cols: 6")
    print(fd[fd.use_in_forecast].groupby("group").size().to_string())
    for name, d in (("full", df), ("sample", sample)):
        print(f"--- {name}")
        print(d.groupby("split").agg(rows=("StationId", "size"), stations=("StationId", "nunique"),
                                     poor_rate_t24=("target_poor_t24", "mean"),
                                     start=("target_datetime", "min"), end=("target_datetime", "max")).to_string())


if __name__ == "__main__":
    main()
