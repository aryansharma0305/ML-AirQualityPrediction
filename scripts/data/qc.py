"""Faulty-reading detection for CPCB hourly data (station_hour.csv), shared by 05/06.

Every flagged reading is set to NaN; nothing is interpolated here. Rules, applied in order:

  R1 negative        value < 0 (impossible concentration).
  R2 zero            exact 0.0. No real pollutant reads exactly 0 on a continuous analyser:
                     PM, NO, NO2, NH3, SO2 and O3 never do. Zeros appear only in CO, NOx,
                     Benzene, Toluene and Xylene, in long blocks at specific stations, so they
                     are placeholders for "not measured".
  R3 station fault   entire series of one pollutant at one station, after inspection:
                       GJ001 CO  median 8.7 mg/m3 vs <= 2 elsewhere, 99th pct 242 mg/m3, and all
                                 of the dataset's CO > 50 -> unit/instrument inconsistency.
                       DL028 O3  median ~200 ug/m3 vs 14-57 at other Delhi stations, and it peaks at
                                 night (O3 is photochemical and should peak mid-afternoon) -> faulty analyser.
  R4 stuck           same non-null value for >= 12 consecutive hours; flagged from the 12th hour
                     onward. This is past-only, so it could also run in real time.
  R5 isolated spike  x_t > 4 x median(t-24..t-1) and x_t - median > half the pollutant's
                     training-period 99th percentile, and the next hour falls back below
                     1.5 x median. Needs one hour of look-ahead to confirm the spike ended.
                     That is acceptable for an archive QC step; it touches ~0.02% of readings.
                     A past-only version would flag 766 hours in Diwali windows (genuine
                     episodes); this one flags 8 (PM2.5).

  R6 saturation w/o build-up  PM2.5/PM10 at the instrument limit (>= 999.99) when the median of the
                     previous 24 h is < 150 ug/m3: a jump from clean air straight to the cap
                     (e.g. Chennai/Bengaluru stations, often in the monsoon). Past-only.

Deliberately NOT removed: saturated PM readings during a sustained build-up (previous-24-h median
>= 150), which are real extremes clipped by the instrument, and
PM2.5 > PM10 (0.6% of hours, separate instruments; only reported).

Output (cached; rebuilt automatically when this file changes):
  dataset/interim/station_hour_clean.parquet  complete hourly grid per station, IST, NaN = missing
  dataset/metadata/qc_summary.csv             readings removed per rule x pollutant
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, META, INTERIM = ROOT / "dataset" / "raw", ROOT / "dataset" / "metadata", ROOT / "dataset" / "interim"
CACHE = INTERIM / "station_hour_clean.parquet"

POLS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
SAFE = {p: p.lower().replace(".", "") for p in POLS}            # PM2.5 -> pm25
PCOLS = list(SAFE.values())
STATION_FAULTS = {("GJ001", "co"): "CO unit/instrument inconsistency",
                  ("DL028", "o3"): "O3 analyser fault (night-time peak, ~10x other Delhi stations)"}
STUCK_HOURS = 12
SAT_LEVEL, SAT_CONTEXT = 999.99, 150.0
SPIKE_RATIO, SPIKE_BACK = 4.0, 1.5
TRAIN_END = pd.Timestamp("2018-12-31 23:00")


def raw_csv(path: Path) -> Path:
    """Raw CSVs are stored gzipped in git (`x.csv.gz`); accept either form."""
    return path if path.exists() else path.with_name(path.name + ".gz")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def _grid() -> pd.DataFrame:
    h = pd.read_csv(raw_csv(RAW / "cpcb_kaggle" / "station_hour.csv"), usecols=["StationId", "Datetime", *POLS],
                    dtype={p: "float32" for p in POLS}, parse_dates=["Datetime"]).rename(columns=SAFE)
    h = h.drop_duplicates(["StationId", "Datetime"]).sort_values(["StationId", "Datetime"])
    parts = []
    for sid, g in h.groupby("StationId", sort=False):            # complete hourly grid: shift(k) = k hours
        idx = pd.date_range(g.Datetime.min(), g.Datetime.max(), freq="h", name="Datetime")
        parts.append(g.drop(columns="StationId").set_index("Datetime").reindex(idx).assign(StationId=sid))
    h = pd.concat(parts).reset_index()
    h["Datetime"] = h.Datetime.astype("datetime64[ns]")
    h["StationId"] = h.StationId.astype("category")
    return h[["StationId", "Datetime", *PCOLS]]


def build() -> pd.DataFrame:
    h = _grid()
    n_valid0 = h[PCOLS].notna().sum()
    sid = h.StationId.cat.codes.to_numpy()
    rows = []

    def drop(rule, p, mask):
        mask = np.asarray(mask) & h[p].notna().to_numpy()
        rows.append({"rule": rule, "pollutant": p, "removed": int(mask.sum())})
        h.loc[mask, p] = np.nan

    for p in PCOLS:
        drop("R1_negative", p, h[p] < 0)
        drop("R2_zero_placeholder", p, h[p] == 0)
    for (station, p), why in STATION_FAULTS.items():
        drop(f"R3_station_fault:{station}", p, h.StationId == station)

    for p in PCOLS:
        s = h[p]
        new_run = (s != s.shift()) | (sid != np.roll(sid, 1)) | s.isna()
        pos = s.groupby(new_run.cumsum()).cumcount() + 1
        drop("R4_stuck_12h", p, pos >= STUCK_HOURS)

    cal = pd.read_csv(META / "calendar_india.csv", parse_dates=["date"])
    diwali_days = set(cal.loc[cal.diwali_window == 1, "date"].astype("datetime64[ns]"))
    in_diwali = h.Datetime.dt.normalize().isin(diwali_days).to_numpy()
    for p in PCOLS:
        s = h[p]
        g = s.groupby(sid)
        med = g.transform(lambda x: x.shift(1).rolling(24, min_periods=12).median())
        nxt = g.shift(-1)
        margin = 0.5 * s[h.Datetime <= TRAIN_END].quantile(0.99)
        spike = ((s > SPIKE_RATIO * med) & (s - med > margin) & (nxt < SPIKE_BACK * med)).to_numpy()
        rows.append({"rule": "R5_spike_in_diwali_window(info)", "pollutant": p, "removed": int((spike & in_diwali).sum())})
        drop("R5_isolated_spike", p, spike)

    for p in ("pm25", "pm10"):
        prev_med = h[p].groupby(sid).transform(lambda x: x.shift(1).rolling(24, min_periods=6).median())
        bad = ((h[p] >= SAT_LEVEL) & (prev_med < SAT_CONTEXT)).to_numpy()
        rows.append({"rule": "R6_saturation_in_diwali_window(info)", "pollutant": p, "removed": int((bad & in_diwali).sum())})
        drop("R6_saturation_no_buildup", p, bad)

    both = h.pm25.notna() & h.pm10.notna()
    rows.append({"rule": "info_pm25_gt_pm10_kept", "pollutant": "pm25", "removed": int((both & (h.pm25 > h.pm10)).sum())})
    rows.append({"rule": "info_pm25_saturated_kept", "pollutant": "pm25", "removed": int((h.pm25 >= 999.99).sum())})

    summary = pd.DataFrame(rows)
    summary["valid_before"] = summary.pollutant.map(n_valid0)
    summary["pct_of_valid"] = (100 * summary.removed / summary.valid_before).round(3)
    META.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    summary.to_csv(META / "qc_summary.csv", index=False)
    h.to_parquet(CACHE, index=False)
    piv = summary[~summary.rule.str.contains("info")].pivot_table(index="pollutant", columns="rule", values="removed",
                                                                 aggfunc="sum").reindex(PCOLS)
    log("QC readings removed:\n" + piv.fillna(0).astype(int).to_string())
    return h


def load_clean_grid() -> pd.DataFrame:
    if CACHE.exists() and CACHE.stat().st_mtime > Path(__file__).stat().st_mtime:
        h = pd.read_parquet(CACHE)
        h["StationId"] = h.StationId.astype("category")
        return h
    return build()


if __name__ == "__main__":
    build()
