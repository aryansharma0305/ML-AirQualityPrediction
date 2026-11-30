"""Shared definitions for the air-quality pipeline (stage 1, also imported by stage 2).

Everything that turns raw CPCB readings into a cleaned, gap-filled hourly series lives here as
pure functions, so the stage-2 leakage check can re-run the identical code on truncated data.

Time convention: every timestamp is IST. A row is station s at issue hour t. Inputs may use
readings labelled <= t; the target is the reading labelled t + 24 h.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGE1 = ROOT / "1_preprocesssinng and EDA"
RAW = ROOT / "dataset" / "raw"
META = ROOT / "dataset" / "metadata"
DATA = STAGE1 / "data"
RESULTS = STAGE1 / "results"
FIG = RESULTS / "figures"

# ------------------------------------------------------------------------------------ constants
POLLUTANTS = {"PM2.5": "pm25", "PM10": "pm10", "NO": "no", "NO2": "no2", "NOx": "nox", "NH3": "nh3",
              "CO": "co", "SO2": "so2", "O3": "o3", "Benzene": "benzene", "Toluene": "toluene"}
P = list(POLLUTANTS.values())
LABEL = {v: k for k, v in POLLUTANTS.items()}
UNITS = {p: "µg/m³" for p in P} | {"co": "mg/m³"}
RAW_DROPPED = {
    "AQI": "Target leakage: CPCB AQI is computed from the PM2.5 (and other) sub-indices of the same hour.",
    "AQI_Bucket": "Target leakage: category derived from AQI.",
    "Xylene": "78% missing and ~40% of the remaining readings are 0.0 placeholders.",
}

HORIZON = 24                       # forecast horizon (hours)
POOR = 90.0                        # CPCB 'Poor' lower bound for PM2.5 (µg/m³)
WARMUP = 168                       # first week of every station: lags/rolling windows not yet defined
TRAIN_END = pd.Timestamp("2018-12-31 23:00")
VAL_END = pd.Timestamp("2019-12-31 23:00")
TEST_END = pd.Timestamp("2020-06-30 23:00")
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
          6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"}
SEASON_ORDER = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]

# QC thresholds (justified in the notebook)
QC = dict(fault_ratio=5.0,         # R3a: trailing-30-day CO median > 5x the network's
          o3_level_ratio=2.0,      # R3b: night-peaking O3 that is also > 2x the network level
          stuck_hours=12,          # R4: identical value for >= 12 h
          spike_ratio=4.0,         # R5: > 4x the station's past-24 h median ...
          spike_margin_q=0.99,     #     ... and above it by half the training 99th percentile
          corroborate_ratio=2.0,   # R5: another city station / PM partner rising >= 2x => genuine
          saturation=999.0,        # R6: instrument ceiling (999.99 in the data)
          saturation_context=150.0)
FFILL_DEFAULT = 6                  # replaced by the value chosen in 04_imputation.py

SRC_CODES = {0: "observed", 1: "forward fill", 2: "same-city stations", 3: "station 14-day same-hour median",
             4: "training median (never measured)"}


# ------------------------------------------------------------------------------------ loading
def load_stations() -> pd.DataFrame:
    s = pd.read_csv(META / "stations_with_coords.csv")[["StationId", "StationName", "City", "State", "latitude", "longitude"]]
    cell = pd.read_csv(META / "station_era5_cell.csv")[["StationId", "era5_file"]]
    return s.merge(cell, on="StationId", validate="one_to_one").sort_values("StationId").reset_index(drop=True)


def load_calendar() -> pd.DataFrame:
    c = pd.read_csv(META / "calendar_india.csv", parse_dates=["date"])
    c["date"] = c.date.astype("datetime64[ns]")
    return c


def load_raw(keep_dropped: bool = False) -> pd.DataFrame:
    """CPCB station-hour file -> one row per station-hour, sorted, pollutant columns renamed."""
    cols = ["StationId", "Datetime", *POLLUTANTS] + (list(RAW_DROPPED) if keep_dropped else [])
    h = pd.read_csv(RAW / "cpcb_kaggle" / "station_hour.csv.gz", usecols=cols, parse_dates=["Datetime"],
                    dtype={k: "float32" for k in [*POLLUTANTS, "AQI", "Xylene"] if k in cols})
    h = h.rename(columns=POLLUTANTS).drop_duplicates(["StationId", "Datetime"])
    h["Datetime"] = h.Datetime.astype("datetime64[ns]")
    return complete_grid(h)


def complete_grid(h: pd.DataFrame) -> pd.DataFrame:
    """Every station gets one row per hour from its first to last record (missing hours = NaN)."""
    parts = []
    for sid, g in h.groupby("StationId", sort=True):
        idx = pd.date_range(g.Datetime.min(), g.Datetime.max(), freq="h", name="Datetime")
        parts.append(g.drop(columns="StationId").set_index("Datetime").reindex(idx).reset_index().assign(StationId=sid))
    out = pd.concat(parts, ignore_index=True)
    out["Datetime"] = out.Datetime.astype("datetime64[ns]")
    out = out[["StationId", "Datetime", *[c for c in out.columns if c not in ("StationId", "Datetime")]]]
    return add_position(out)


def add_position(h: pd.DataFrame) -> pd.DataFrame:
    """`pos` = hours since the station's first row. Arrays are station-contiguous and time-sorted,
    so x[i - k] is the same station k hours earlier whenever pos[i] >= k."""
    h = h.sort_values(["StationId", "Datetime"]).reset_index(drop=True)
    h["pos"] = h.groupby("StationId", sort=False).cumcount().astype("int32")
    return h


# ------------------------------------------------------------------------------- array helpers
def lag(x: np.ndarray, pos: np.ndarray, k: int) -> np.ndarray:
    """Value k hours earlier at the same station (NaN when before the station's first row)."""
    out = np.full(len(x), np.nan, dtype="float32")
    if k < len(x):
        out[k:] = x[:-k] if k else x
    out[pos < k] = np.nan
    return out


def lead(x: np.ndarray, sid: np.ndarray, k: int) -> np.ndarray:
    """Value k hours later at the same station (only for targets, never for inputs)."""
    out = np.full(len(x), np.nan, dtype="float32")
    out[:-k] = x[k:]
    same = np.zeros(len(x), dtype=bool)
    same[:-k] = sid[k:] == sid[:-k]
    out[~same] = np.nan
    return out


def rolling(x: np.ndarray, pos: np.ndarray, w: int, stat: str, min_periods: int, shift: int = 0) -> np.ndarray:
    """Statistic over the window [t - shift - w + 1, t - shift] within one station (past/inclusive only)."""
    s = pd.Series(x, dtype="float64")
    if shift:
        s = s.shift(shift)
    r = getattr(s.rolling(w, min_periods=min_periods), stat)().to_numpy("float32").copy()
    # Near a station's start the window would reach into the previous station: recompute those
    # rows from this station's own readings only.
    early = np.flatnonzero(pos < w - 1 + shift)
    r[early] = np.nan
    fn = {"mean": np.mean, "max": np.max, "min": np.min, "median": np.median, "sum": np.sum,
          "std": lambda v: np.std(v, ddof=1) if len(v) > 1 else np.nan}[stat]
    for i in early:
        start, stop = max(i - pos[i], i - shift - w + 1), i - shift + 1
        if stop <= start:
            continue
        win = x[start:stop]
        win = win[~np.isnan(win)]
        if len(win) >= min_periods:
            r[i] = fn(win)
    return r


def station_window_count(valid: np.ndarray, sid_codes: np.ndarray, w: int) -> np.ndarray:
    """Number of True values in the trailing w hours (inclusive), exact at station starts."""
    v = pd.Series(valid.astype("int32"))
    cs = v.groupby(sid_codes).cumsum().to_numpy()
    prev = pd.Series(cs).groupby(sid_codes).shift(w).fillna(0).to_numpy()
    return (cs - prev).astype("float32")


# ----------------------------------------------------------------------------------- QC rules
def fit_qc_params(h: pd.DataFrame) -> dict:
    """The only data-fitted QC constants: R5 spike margins from the TRAINING period. Saved to JSON
    and reused everywhere (including the stage-2 truncation leakage test)."""
    train = h.Datetime <= TRAIN_END
    margin = {p: float(0.5 * h.loc[train, p].where(h.loc[train, p] > 0).quantile(QC["spike_margin_q"])) for p in P}
    return {"spike_margin": margin, "QC": QC}


def level_ratio(h: pd.DataFrame, p: str) -> np.ndarray:
    """Station's trailing-30-day median / network trailing-30-day median (R3a, R3b)."""
    pos = h.pos.to_numpy()
    st = rolling(h[p].to_numpy().astype("float32"), pos, 720, "median", 168)
    net_hourly = h.groupby("Datetime")[p].median()
    net_hourly = net_hourly.reindex(pd.date_range(net_hourly.index.min(), net_hourly.index.max(), freq="h"))
    net = net_hourly.rolling(720, min_periods=168).median()
    return st / h.Datetime.map(net).to_numpy("float32")


def o3_night_day_ratio(h: pd.DataFrame) -> np.ndarray:
    """Trailing-30-day median O3 at 00-05 h / at 12-16 h for the station (R3b)."""
    pos, hr = h.pos.to_numpy(), h.Datetime.dt.hour.to_numpy()
    x = h.o3.to_numpy().astype("float32")
    night = rolling(np.where(hr <= 5, x, np.nan), pos, 720, "median", 60)
    day = rolling(np.where((hr >= 12) & (hr <= 16), x, np.nan), pos, 720, "median", 50)
    return night / day


def quality_control(h: pd.DataFrame, params: dict, stations: pd.DataFrame, calendar: pd.DataFrame):
    """Return (cleaned frame, per-reading rule codes, summary table). All rules are causal:
    a reading at t is judged only with information available at t (same hour or earlier)."""
    h = h.copy()
    sid = h.StationId.to_numpy()
    pos = h.pos.to_numpy()
    city = h.StationId.map(stations.set_index("StationId").City).to_numpy()
    diwali = set(calendar.loc[calendar.diwali_window == 1, "date"])
    in_diwali = h.Datetime.dt.normalize().isin(diwali).to_numpy()
    codes = {p: np.zeros(len(h), dtype="int8") for p in P}
    valid0 = {p: int(h[p].notna().sum()) for p in P}
    rows = []

    def drop(rule_no, rule, p, mask):
        mask = np.asarray(mask, dtype=bool) & ~np.isnan(h[p].to_numpy())
        codes[p][mask] = rule_no
        h.loc[mask, p] = np.nan
        rows.append({"rule": rule, "pollutant": p, "removed": int(mask.sum())})

    for p in P:
        drop(1, "R1 negative value", p, h[p].to_numpy() < 0)
        drop(2, "R2 zero placeholder", p, h[p].to_numpy() == 0)
    drop(3, "R3a CO level/unit fault (30-day median > 5x network)", "co",
         np.nan_to_num(level_ratio(h, "co"), nan=0) > QC["fault_ratio"])
    drop(3, "R3b O3 analyser fault (night > afternoon and > 2x network, 30 days)", "o3",
         (np.nan_to_num(o3_night_day_ratio(h), nan=0) > 1.0) & (np.nan_to_num(level_ratio(h, "o3"), nan=0) > QC["o3_level_ratio"]))
    for p in P:
        x = h[p].to_numpy()
        new_run = np.ones(len(x), dtype=bool)
        new_run[1:] = (x[1:] != x[:-1]) | (sid[1:] != sid[:-1])
        new_run |= np.isnan(x)
        run_len = pd.Series(np.ones(len(x))).groupby(np.cumsum(new_run)).cumsum().to_numpy()
        drop(4, "R4 stuck sensor (>=12 h identical)", p, run_len >= QC["stuck_hours"])

    # R5: isolated spike, judged with past-24 h context and same-hour corroboration only.
    ratios = {}
    for p in P:
        x = h[p].to_numpy().astype("float32")
        med = rolling(x, pos, 24, "median", 12, shift=1)
        ratios[p] = (x / np.where(med > 0, med, np.nan), med)
    partner = {"pm25": "pm10", "pm10": "pm25"}
    for p in P:
        x = h[p].to_numpy().astype("float32")
        r, med = ratios[p]
        cand = (r > QC["spike_ratio"]) & (x - med > params["spike_margin"][p]) & ~in_diwali
        # another station of the same city rising at the same hour => real episode
        frame = pd.DataFrame({"city": city, "t": h.Datetime.to_numpy(), "r": np.nan_to_num(r, nan=-1)})
        g = frame.groupby(["city", "t"], sort=False).r
        top1 = g.transform("max").to_numpy()
        n_top = frame.assign(is_top=frame.r == top1).groupby(["city", "t"], sort=False).is_top.transform("sum").to_numpy()
        second = frame.assign(r2=np.where(frame.r == top1, -1, frame.r)).groupby(["city", "t"], sort=False).r2.transform("max").to_numpy()
        other_max = np.where((frame.r.to_numpy() == top1) & (n_top == 1), second, top1)
        corroborated = other_max >= QC["corroborate_ratio"]
        if p in partner:
            corroborated |= np.nan_to_num(ratios[partner[p]][0], nan=0) >= QC["corroborate_ratio"]
        # 'isolated' = the previous hour was not already elevated; a sustained episode keeps all
        # hours after its first one (a past-only rule cannot see whether the spike will persist).
        prev_elevated = lag(np.nan_to_num(r, nan=0), pos, 1) >= QC["spike_ratio"]
        drop(5, "R5 isolated spike (uncorroborated)", p, cand & ~corroborated & ~prev_elevated)
        rows.append({"rule": "info: spike candidates kept (corroborated or Diwali)", "pollutant": p,
                     "removed": int((((r > QC["spike_ratio"]) & (x - med > params["spike_margin"][p]))
                                     & ~(cand & ~corroborated & ~prev_elevated)).sum())})
    for p in ("pm25", "pm10"):
        x = h[p].to_numpy().astype("float32")
        prev = rolling(x, pos, 24, "median", 6, shift=1)
        drop(6, "R6 saturation without build-up", p, (x >= QC["saturation"]) & (prev < QC["saturation_context"]))
        rows.append({"rule": "info: saturated readings kept (sustained build-up)", "pollutant": p,
                     "removed": int(((h[p].to_numpy() >= QC["saturation"])).sum())})
    both = h.pm25.notna() & h.pm10.notna()
    rows.append({"rule": "info: PM2.5 > PM10 (kept, separate instruments)", "pollutant": "pm25",
                 "removed": int((both & (h.pm25 > h.pm10)).sum())})
    summary = pd.DataFrame(rows)
    summary["valid_before"] = summary.pollutant.map(valid0)
    summary["pct_of_valid"] = (100 * summary.removed / summary.valid_before).round(4)
    return h, pd.DataFrame(codes), summary


# --------------------------------------------------------------------------------- imputation
def city_other_mean(h: pd.DataFrame, p: str, city: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the OTHER stations of the same city at the same hour, and how many reported."""
    x = h[p].to_numpy().astype("float64")
    obs = ~np.isnan(x)
    f = pd.DataFrame({"c": city, "t": h.Datetime.to_numpy(), "x": np.where(obs, x, 0.0), "n": obs.astype("int32")})
    g = f.groupby(["c", "t"], sort=False)
    tot, cnt = g.x.transform("sum").to_numpy(), g.n.transform("sum").to_numpy()
    tot, cnt = tot - f.x.to_numpy(), cnt - f.n.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return mean.astype("float32"), cnt.astype("int16")


def same_hour_median(x: np.ndarray, pos: np.ndarray, days: int = 14, min_values: int = 3) -> np.ndarray:
    """Median of the same hour-of-day over the previous `days` days (observed values only)."""
    stack = np.vstack([lag(x, pos, 24 * d) for d in range(1, days + 1)])
    n = (~np.isnan(stack)).sum(0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(stack, axis=0)
    med[n < min_values] = np.nan
    return med.astype("float32")


def last_observed(x: np.ndarray, pos: np.ndarray, sid_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Most recent observed value at or before t, and its age in hours (inf if none)."""
    idx = np.where(~np.isnan(x), np.arange(len(x)), -1)
    idx = pd.Series(idx).replace(-1, np.nan).groupby(sid_codes).ffill().to_numpy()
    ok = ~np.isnan(idx)
    val = np.full(len(x), np.nan, dtype="float32")
    val[ok] = x[idx[ok].astype(np.int64)]
    age = np.full(len(x), np.inf)
    age[ok] = np.arange(len(x))[ok] - idx[ok]
    return val, age


def impute(h: pd.DataFrame, stations: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Causal fill chain for every pollutant; returns <p>_filled and src_<p> columns.

    1 forward fill for at most k_p hours  2 same-city other-station mean at t
    3 station's same-hour median over the previous 14 days  4 training-period median (constant)
    The order of steps 2/3 and k_p come from the masked-gap experiment (imputation_params.json).
    """
    pos = h.pos.to_numpy()
    sid_codes = h.StationId.astype("category").cat.codes.to_numpy()
    city = h.StationId.map(stations.set_index("StationId").City).to_numpy()
    out = {}
    for p in P:
        x = h[p].to_numpy().astype("float32")
        k = params["ffill_hours"][p]
        last, age = last_observed(x, pos, sid_codes)
        steps = {"ffill": np.where(age <= k, last, np.nan),
                 "neighbour": city_other_mean(h, p, city)[0],
                 "profile": same_hour_median(x, pos)}
        filled, src = x.copy(), np.zeros(len(x), dtype="int8")
        for name in ["ffill", *params["order"][p]]:
            code = {"ffill": 1, "neighbour": 2, "profile": 3}[name]
            take = np.isnan(filled) & ~np.isnan(steps[name])
            filled[take], src[take] = steps[name][take], code
        take = np.isnan(filled)
        filled[take], src[take] = params["train_median"][p], 4
        out[f"{p}_filled"], out[f"src_{p}"] = filled, src
    return pd.DataFrame(out, index=h.index)


# ------------------------------------------------------------------------------ targets/splits
def add_targets(h: pd.DataFrame) -> pd.DataFrame:
    sid = h.StationId.to_numpy()
    h["target_datetime"] = h.Datetime + pd.Timedelta(hours=HORIZON)
    h["target_pm25_t24"] = lead(h.pm25.to_numpy().astype("float32"), sid, HORIZON)
    h["target_poor_t24"] = (h.target_pm25_t24 > POOR).astype("float32").where(h.target_pm25_t24.notna())
    td = h.target_datetime
    h["split"] = np.select([td <= TRAIN_END, td <= VAL_END, td <= TEST_END], ["train", "val", "test"], "beyond")
    h["usable"] = h.target_pm25_t24.notna() & (h.pos >= WARMUP) & (h.split != "beyond")
    return h


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
