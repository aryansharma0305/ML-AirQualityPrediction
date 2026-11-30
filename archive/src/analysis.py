"""Helpers for Step 4 analyses (ablation, error analysis).

Ablation: retrain a tuned model with one feature group removed (or extra columns added) and
score it on the same fold. Error analysis: slice saved predictions by season, city, hour,
pollution band and events.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .common import POOR, TARGET, evaluate, feature_groups, features, make_split
from .modeling import ARTIFACTS, RESULTS, data
from .zoo import make_tuned

ABL_TGT = ["abl_tgt_t2m", "abl_tgt_rh", "abl_tgt_ws", "abl_tgt_blh", "abl_tgt_vent", "abl_tgt_precip"]
HISTORY = ["pollutant_now", "lagged_pollutant", "rolling_pollutant"]
FIRE_REGION = ["Punjab", "Haryana", "Delhi", "Chandigarh"]

# CPCB PM2.5 (24-h) bands, applied to the observed hourly value at the target hour
BANDS = [0, 30, 60, 90, 120, 250, np.inf]
BAND_NAMES = ["Good (0-30)", "Satisfactory (31-60)", "Moderate (61-90)", "Poor (91-120)",
              "Very Poor (121-250)", "Severe (>250)"]


def ablation_variants() -> dict[str, list[str]]:
    """Feature sets: full, minus each group, minus all pollution history, plus target-hour weather."""
    full = features()
    v = {"full": full}
    for g in feature_groups():
        v[f"-{g}"] = features(exclude=[g])
    v["-all_pollution_history"] = features(exclude=HISTORY)
    v["+target_hour_weather (nowcast)"] = full + ABL_TGT
    return v


def run_ablation(models, folds=("test", "roll2018"), variant="ffill", log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regression only. Returns (metrics table, fire-region table).

    The fire-region table holds MAE on Punjab/Haryana/Delhi/Chandigarh rows in Oct-Nov for the
    'full' and '-fire_firms' variants (stubble-burning season; only the roll2018 fold has it).
    """
    df = data(variant)
    rows, fire_rows = [], []
    variants = ablation_variants()
    for fold in folds:
        train, ev = make_split(df, fold)
        fire_mask = ev.State.isin(FIRE_REGION) & ev.target_datetime.dt.month.isin([10, 11])
        for m in models:
            for vname, cols in variants.items():
                est = make_tuned(m, "reg")
                t = time.perf_counter()
                est.fit(train[cols], train[TARGET])
                pred = est.predict(ev[cols])
                secs = time.perf_counter() - t
                r = evaluate(ev, pred=pred, by=("phase",)).reset_index()
                r.insert(0, "n_features", len(cols))
                r.insert(0, "variant", vname)
                r.insert(0, "model", m)
                r.insert(0, "fold", fold)
                r["seconds"] = secs
                rows.append(r)
                if vname in ("full", "-fire_firms") and fire_mask.any():
                    y = ev.loc[fire_mask, TARGET].to_numpy()
                    fire_rows.append({"fold": fold, "model": m, "variant": vname, "n": int(fire_mask.sum()),
                                      "MAE_fire_region_OctNov": float(np.abs(pred[fire_mask.to_numpy()] - y).mean())})
                log(f"  {fold:8s} {m:13s} {vname:32s} MAE {r.iloc[0].MAE:6.2f}  ({secs:4.0f}s)")
    res, fire = pd.concat(rows, ignore_index=True), pd.DataFrame(fire_rows)
    res.to_csv(RESULTS / "ablation.csv", index=False)
    fire.to_csv(RESULTS / "ablation_fire_region.csv", index=False)
    return res, fire


# ------------------------------------------------------------------------------- error analysis
def load_predictions(models, fold="test") -> pd.DataFrame:
    """Long table of saved predictions (no PCA) + persistence, with error columns."""
    from .common import Persistence
    parts = []
    for m in models:
        p = pd.read_parquet(ARTIFACTS / "predictions" / f"{m}_{fold}.parquet").assign(model=m)
        parts.append(p.drop(columns=["prob_poor"]))
    _, ev = make_split(data(), fold)
    pers = ev[["StationId", "City", "datetime", "target_datetime", "phase", "station_seen", TARGET]].assign(
        pred=Persistence().predict(ev), model="persistence")
    long = pd.concat(parts + [pers], ignore_index=True)
    state = data()[["StationId", "State"]].drop_duplicates().set_index("StationId").State
    long["State"] = long.StationId.map(state)
    long["error"] = long.pred - long[TARGET]
    long["abs_error"] = long.error.abs()
    t = long.target_datetime
    long["month"] = t.dt.month
    long["hour"] = t.dt.hour
    long["season"] = t.dt.month.map({1: "winter", 2: "winter", 3: "pre-monsoon", 4: "pre-monsoon", 5: "pre-monsoon",
                                     6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon",
                                     10: "post-monsoon", 11: "post-monsoon", 12: "post-monsoon"})
    long["band"] = pd.cut(long[TARGET], BANDS, labels=BAND_NAMES, include_lowest=True)
    long["missed_poor"] = (long[TARGET] > POOR) & (long.pred <= POOR)
    return long


def error_table(long: pd.DataFrame, by: str, value: str = "abs_error", models=None) -> pd.DataFrame:
    """Mean of `value` (abs_error -> MAE, error -> bias) per model x group."""
    d = long if models is None else long[long.model.isin(models)]
    return d.pivot_table(index=by, columns="model", values=value, aggfunc="mean", observed=True)
