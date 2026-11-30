"""Shared foundation for every model, analysis and the UI.

Everyone imports from here so that all results use the SAME data, splits, target and metrics.

    from src.common import load, features, make_split, evaluate, Persistence, Seasonal

Contents
  load()               read the hourly table (default: ffill sample, the main dataset)
  features()           the 106 forecast features (optionally by group)
  FOLDS / make_split() train / evaluation sets with a 24 h gap at the boundary,
                       test phases (lockdown) and known/new station tags
  regression_metrics(), classification_metrics(), evaluate()
  Persistence, Seasonal, climatology classifier   (baselines every model must beat)

Run from the repo root (or add the repo root to sys.path in a notebook).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "dataset" / "processed"

# ------------------------------------------------------------------------------------- targets
TARGET = "target_pm25_t24"          # regression: PM2.5 (ug/m3) at t + 24 h
TARGET_CLS = "target_poor_t24"      # classification: TARGET > POOR
POOR, VERY_POOR, SEVERE = 90, 120, 250   # CPCB PM2.5 bands: Poor 91-120, Very Poor 121-250, Severe > 250
ID_COLS = ["StationId", "City", "State", "datetime", "target_datetime", "split"]

LOCKDOWN_START = pd.Timestamp("2020-03-25")
UNLOCK_START = pd.Timestamp("2020-06-01")


# ---------------------------------------------------------------------------------------- data
def load(variant: str = "ffill", sample: bool = True, columns: list[str] | None = None) -> pd.DataFrame:
    """Read the hourly modelling table.

    variant: "ffill" (main), "profile" or "none" (NaNs kept). sample=True -> the 250,004-row
    stratified sample that is in git; sample=False -> the full 1.9M-row table (rebuild with
    scripts/data/06_build_hourly_features.py if it is not on disk).
    """
    name = f"station_hour_features_{variant}{'_sample' if sample else ''}.parquet"
    path = PROC / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/data/06_build_hourly_features.py --impute {variant}")
    return pd.read_parquet(path, columns=columns)


def feature_dictionary() -> pd.DataFrame:
    return pd.read_csv(PROC / "feature_dictionary_hourly.csv")


def features(groups: list[str] | None = None, exclude: list[str] | None = None) -> list[str]:
    """The 106 forecast features. Groups: pollutant_now, lagged_pollutant, rolling_pollutant,
    meteorology_era5, fire_firms, calendar_time, missingness, station.
    The ablation-only `abl_tgt_*` columns are never returned (use_in_forecast = False)."""
    fd = feature_dictionary()
    fd = fd[fd.use_in_forecast]
    if groups:
        fd = fd[fd.group.isin(groups)]
    if exclude:
        fd = fd[~fd.group.isin(exclude)]
    return fd.feature.tolist()


def feature_groups() -> dict[str, list[str]]:
    fd = feature_dictionary()
    fd = fd[fd.use_in_forecast]
    return {g: d.feature.tolist() for g, d in fd.groupby("group", sort=False)}


# -------------------------------------------------------------------------------------- splits
@dataclass(frozen=True)
class Fold:
    name: str
    train_end: str      # last target time used for training (inclusive)
    eval_start: str     # first target time evaluated
    eval_end: str       # last target time evaluated (inclusive)
    purpose: str


FOLDS = {
    # main protocol: tune on 2019, retrain on 2015-2019, test once on 2020
    "val": Fold("val", "2018-12-31 23:00", "2019-01-01 00:00", "2019-12-31 23:00", "tuning (train 2015-18 -> 2019)"),
    "test": Fold("test", "2019-12-31 23:00", "2020-01-01 00:00", "2020-06-30 23:00", "final test (train 2015-19 -> Jan-Jun 2020)"),
    # rolling origin: covers Oct-Dec (stubble burning, Diwali), absent from the 2020 test period
    "roll2018": Fold("roll2018", "2017-12-31 23:00", "2018-01-01 00:00", "2018-12-31 23:00", "walk-forward (train 2015-17 -> 2018)"),
    "roll2019": Fold("roll2019", "2018-12-31 23:00", "2019-01-01 00:00", "2019-12-31 23:00", "walk-forward (train 2015-18 -> 2019)"),
}
GAP = pd.Timedelta(hours=24)


def phase(target_time: pd.Series) -> pd.Series:
    """COVID phase of the target hour (only meaningful in 2020)."""
    return pd.Series(np.select([target_time < LOCKDOWN_START, target_time < UNLOCK_START],
                               ["pre_lockdown", "lockdown"], "unlock"), index=target_time.index).where(
        target_time.dt.year == 2020, "n/a")


def make_split(df: pd.DataFrame, fold: str | Fold = "val") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, eval) for a fold.

    Split by TARGET time: training targets end at train_end; evaluation targets lie in
    [eval_start, eval_end]. 24 h gap: evaluation rows whose forecast was issued before the
    boundary (issue time < eval_start, so their inputs overlap the training-target period)
    are dropped. With target-time splitting no target crosses the boundary anyway; the gap is
    a precaution (~0.2% of rows).

    Added to `eval`: `phase` (pre_lockdown / lockdown / unlock / n/a) and `station_seen`
    (True if the station has training rows in this fold).
    """
    f = FOLDS[fold] if isinstance(fold, str) else fold
    t = df.target_datetime
    train = df[t <= pd.Timestamp(f.train_end)]
    ev = df[(t >= pd.Timestamp(f.eval_start)) & (t <= pd.Timestamp(f.eval_end))
            & (df.datetime >= pd.Timestamp(f.eval_start))]                      # the 24 h gap
    ev = ev.assign(phase=phase(ev.target_datetime), station_seen=ev.StationId.isin(set(train.StationId)))
    return train, ev


# ------------------------------------------------------------------------------------- metrics
def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, R2 and MAE on the most polluted 5% / 1% of hours (by observed PM2.5)."""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    out = {"n": len(y), "MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
           "R2": r2_score(y, p)}
    for q in (95, 99):
        m = y >= np.percentile(y, q)
        out[f"MAE_top{100 - q}pct"] = float(np.abs(y[m] - p[m]).mean())
    return out


def classification_metrics(y_cont, score, threshold: float = POOR) -> dict:
    """Metrics for "Poor or worse" (PM2.5 > 90).

    y_cont: observed PM2.5 at the target hour (needed for the Very Poor / Severe recalls).
    score : any number where higher = more likely Poor (a PM2.5 forecast or a probability).
    threshold: score above this -> predicted Poor (90 for a PM2.5 forecast, e.g. 0.5 for a probability).
    """
    y_cont, s = np.asarray(y_cont, float), np.asarray(score, float)
    y = y_cont > POOR
    pred = s > threshold
    out = {"n": len(y), "positive_rate": y.mean(), "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
           "PR_AUC": average_precision_score(y, s) if y.any() else np.nan}
    for name, lvl in (("recall_very_poor", VERY_POOR), ("recall_severe", SEVERE)):
        m = y_cont > lvl
        out[name] = pred[m].mean() if m.any() else np.nan
    return out


def evaluate(ev: pd.DataFrame, pred=None, score=None, threshold: float = POOR,
             by: tuple[str, ...] = ("phase", "station_seen")) -> pd.DataFrame:
    """One results table: overall row plus one row per value of each `by` column.

    pred : PM2.5 forecast (regression metrics; also used as the classification score if `score` is None)
    score: classification score (probability / decision value); threshold applies to it.
    """
    pred = None if pred is None else pd.Series(np.asarray(pred, float), index=ev.index)
    if score is None and pred is not None:
        score = pred
    score = None if score is None else pd.Series(np.asarray(score, float), index=ev.index)

    def row(mask, label):
        r = {"subset": label}
        if pred is not None:
            r |= regression_metrics(ev.loc[mask, TARGET], pred[mask])
        if score is not None:
            r |= {k: v for k, v in classification_metrics(ev.loc[mask, TARGET], score[mask], threshold).items() if k != "n"}
        return r

    rows = [row(np.ones(len(ev), bool), "all")]
    for col in by:
        if col in ev.columns and ev[col].nunique() > 1:
            for v, idx in ev.groupby(col, sort=True).groups.items():
                rows.append(row(ev.index.isin(idx), f"{col}={v}"))
    return pd.DataFrame(rows).set_index("subset")


# ------------------------------------------------------------------------------------ baselines
class Persistence:
    """PM2.5 at t+24 = PM2.5 at t ("tomorrow equals today"). Needs no training."""
    name = "persistence"

    def fit(self, train=None):
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df["pm25_t0"].to_numpy(float)


class Seasonal:
    """Training-period mean PM2.5 for station x month x hour-of-day of the TARGET hour.
    Fallbacks for unseen combinations / new stations: city x month x hour, then month x hour.
    `Seasonal().predict(df) > 90` is the climatology classifier."""
    name = "seasonal"

    def fit(self, train: pd.DataFrame):
        k = self._keys(train)
        y = train[TARGET].to_numpy(float)
        self.tables = []
        for level in (["StationId", "month", "hour"], ["City", "month", "hour"], ["month", "hour"]):
            self.tables.append((level, pd.DataFrame(k[level].assign(y=y)).groupby(level).y.mean().rename("m").reset_index()))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        k = self._keys(df)
        out = pd.Series(np.nan, index=range(len(df)))
        for level, tab in self.tables:
            out = out.fillna(k[level].merge(tab, on=level, how="left")["m"])
        return out.to_numpy(float)

    @staticmethod
    def _keys(df):
        t = df.target_datetime
        return pd.DataFrame({"StationId": df.StationId.to_numpy(), "City": df.City.to_numpy(),
                             "month": t.dt.month.to_numpy(), "hour": t.dt.hour.to_numpy()})


BASELINES = {"persistence": Persistence, "seasonal": Seasonal}
