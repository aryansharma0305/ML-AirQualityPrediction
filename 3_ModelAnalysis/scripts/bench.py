"""Shared stage-3 code: data, metrics, evaluation subsets, the seven model families and their grids.

Every model sees the SAME rows, the SAME 80 features and the SAME target:
  train = targets in 2015-2018, val = 2019 (tuning, thresholds), test = Jan-Jun 2020 (reported once).
Two framings (PDF 'Both'):
  regression        PM2.5 at t+24 -> alert when the forecast exceeds a threshold ('derived' classifier)
  direct classifier P(PM2.5 at t+24 > 90) from a classifier of the same family and hyper-parameters
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / "2_FeatureEngineering"
STAGE3 = ROOT / "3_ModelAnalysis"
DATA, RESULTS = STAGE3 / "data", STAGE3 / "results"
PRED, MODELS, FIG = DATA / "predictions", DATA / "models", RESULTS / "figures"
sys.path.insert(0, str(ROOT / "1_preprocesssinng and EDA" / "scripts"))
import viz as V  # noqa: E402,F401  (shared chart style)

SEED = 42
TARGET, LABEL = "target_pm25_t24", "target_poor_t24"
POOR, VERY_POOR, SEVERE = 90.0, 120.0, 250.0
PCA_VARIANCE = 0.95
N_JOBS = 16
LOCKDOWN_START, UNLOCK_START = pd.Timestamp("2020-03-25"), pd.Timestamp("2020-06-01")
ORDER = ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
BOOSTING = ["AdaBoost", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]


# ----------------------------------------------------------------------------------------- data
def features() -> list[str]:
    return json.loads((STAGE2 / "results" / "selection_manifest.json").read_text())["selected_features"]


def load() -> pd.DataFrame:
    d = pd.read_parquet(STAGE2 / "data" / "final_dataset.parquet")
    assert not d[features()].isna().any().any()
    return d


def splits(d: pd.DataFrame):
    return (d[d.split == s].reset_index(drop=True) for s in ("train", "val", "test"))


def subsets(ev: pd.DataFrame) -> dict[str, np.ndarray]:
    """Named row masks reported for every model: all, known/new stations, and the 2020 lockdown phases."""
    out = {"all": np.ones(len(ev), bool),
           "known stations": ev.station_in_train.to_numpy(), "new stations": ~ev.station_in_train.to_numpy()}
    t = ev.target_datetime
    if t.min() >= pd.Timestamp("2020-01-01"):
        out |= {"pre-lockdown": (t < LOCKDOWN_START).to_numpy(), "lockdown": ((t >= LOCKDOWN_START) & (t < UNLOCK_START)).to_numpy(),
                "unlock": (t >= UNLOCK_START).to_numpy()}
    return {k: v for k, v in out.items() if v.sum() > 0}


# -------------------------------------------------------------------------------------- metrics
def reg_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    hi5, hi1 = y >= np.quantile(y, 0.95), y >= np.quantile(y, 0.99)
    return {"MAE": mean_absolute_error(y, pred), "RMSE": float(np.sqrt(mean_squared_error(y, pred))), "R2": r2_score(y, pred),
            "MAE_top5pct": mean_absolute_error(y[hi5], pred[hi5]), "MAE_top1pct": mean_absolute_error(y[hi1], pred[hi1]),
            "bias": float(np.mean(pred - y))}


def cls_metrics(y, score, threshold) -> dict:
    """y = continuous PM2.5 truth; score = forecast (µg/m³) or probability; alert when score >= threshold."""
    y, score = np.asarray(y, float), np.asarray(score, float)
    label, alert = y > POOR, score >= threshold
    out = {"precision": precision_score(label, alert, zero_division=0), "recall": recall_score(label, alert, zero_division=0),
           "F1": f1_score(label, alert, zero_division=0), "PR_AUC": average_precision_score(label, score) if label.any() else np.nan,
           "alert_rate": float(alert.mean()), "poor_rate": float(label.mean())}
    for name, lvl in (("recall_very_poor", VERY_POOR), ("recall_severe", SEVERE)):
        m = y > lvl
        out[name] = float(alert[m].mean()) if m.any() else np.nan
    return out


def best_threshold(y, score, grid) -> float:
    """Operating point that maximises F1 on VALIDATION rows (never on test)."""
    label = np.asarray(y) > POOR
    f1 = [f1_score(label, np.asarray(score) >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1))])


REG_GRID = np.arange(50, 151, 2.5)        # thresholds on a PM2.5 forecast
PROB_GRID = np.arange(0.10, 0.91, 0.02)   # thresholds on a probability


# ------------------------------------------------------------------------------------- models
def make(name: str, task: str, p: dict):
    """Unfitted estimator for task 'reg', 'cls' (binary Poor-or-worse) or 'multi' (6 CPCB categories)."""
    from catboost import CatBoostClassifier, CatBoostRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor
    from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from xgboost import XGBClassifier, XGBRegressor
    reg = task == "reg"
    if name == "DecisionTree":
        return (DecisionTreeRegressor if reg else DecisionTreeClassifier)(random_state=SEED, **p)
    if name == "RandomForest":
        return (RandomForestRegressor if reg else RandomForestClassifier)(n_estimators=300, max_samples=0.5, n_jobs=N_JOBS, random_state=SEED, **p)
    if name == "AdaBoost":
        base = (DecisionTreeRegressor if reg else DecisionTreeClassifier)(max_depth=p["max_depth"], random_state=SEED)
        return (AdaBoostRegressor if reg else AdaBoostClassifier)(estimator=base, n_estimators=p.get("n_estimators", 60),
                                                                  learning_rate=p.get("learning_rate", 0.1), random_state=SEED)
    if name == "GradientBoosting":
        return (GradientBoostingRegressor if reg else GradientBoostingClassifier)(n_estimators=200, learning_rate=0.1, subsample=0.5,
                                                                                  random_state=SEED, **p)
    if name == "XGBoost":
        c = dict(n_estimators=600, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=N_JOBS, random_state=SEED, **p)
        return XGBRegressor(**c) if reg else XGBClassifier(eval_metric="mlogloss" if task == "multi" else "logloss", **c)
    if name == "LightGBM":
        c = dict(n_estimators=600, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=N_JOBS,
                 random_state=SEED, verbose=-1, **p)
        return LGBMRegressor(**c) if reg else LGBMClassifier(**c)
    if name == "CatBoost":
        c = dict(iterations=800, learning_rate=0.08, thread_count=N_JOBS, random_seed=SEED, verbose=0, allow_writing_files=False, **p)
        return CatBoostRegressor(loss_function="RMSE", **c) if reg else CatBoostClassifier(loss_function="MultiClass" if task == "multi" else "Logloss", **c)
    raise KeyError(name)


# Small, deliberate grids around the settings that matter most for each family (fit 2015-18, score 2019).
GRIDS = {
    "DecisionTree": [{"max_depth": d, "min_samples_leaf": m} for d in (8, 12, 16) for m in (20, 100)],
    "RandomForest": [{"max_features": f, "min_samples_leaf": m} for f in (0.33, "sqrt") for m in (10, 30)],
    "AdaBoost": [{"max_depth": d, "n_estimators": 60, "learning_rate": 0.1} for d in (6, 10)],
    "GradientBoosting": [{"max_depth": d, "min_samples_leaf": 50} for d in (4, 6)],
    "XGBoost": [{"max_depth": d, "min_child_weight": 5} for d in (6, 8, 10)],
    "LightGBM": [{"num_leaves": n, "min_child_samples": 50} for n in (31, 127, 255)],
    "CatBoost": [{"depth": d} for d in (6, 8)],
}


def with_pca(est):
    """Standardise + PCA (95 % variance) + model; both steps are fitted on the training rows only."""
    return make_pipeline(StandardScaler(), PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED), est)


def tuned_params(name: str) -> dict:
    return json.loads((RESULTS / "best_params.json").read_text())[name]


def size_mb(est) -> float:
    return len(pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def predict(est, X, task):
    return np.maximum(est.predict(X), 0) if task == "reg" else est.predict_proba(X)[:, 1]


def evaluate(ev: pd.DataFrame, info: dict, pred=None, prob=None, thr_reg: float = POOR, thr_prob: float = 0.5) -> list[dict]:
    """One row per subset and framing. 'regression' rows hold the forecast metrics AND the alert metrics
    derived from the forecast; 'direct classifier' rows hold the classifier's alert metrics."""
    y_all = ev[TARGET].to_numpy()
    rows = []
    for sub, m in subsets(ev).items():
        y = y_all[m]
        base = {**info, "subset": sub, "n": int(m.sum())}
        if pred is not None:
            rows.append({**base, "approach": "regression", **reg_metrics(y, pred[m]), **cls_metrics(y, pred[m], thr_reg),
                         "threshold": thr_reg, "F1_default_threshold": f1_score(y > POOR, pred[m] >= POOR, zero_division=0)})
        if prob is not None:
            rows.append({**base, "approach": "direct classifier", **cls_metrics(y, prob[m], thr_prob),
                         "threshold": thr_prob, "F1_default_threshold": f1_score(y > POOR, prob[m] >= 0.5, zero_division=0)})
    return rows


# ------------------------------------------------------------------------------ CPCB categories
CATEGORY_NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_BINS = [-np.inf, 30, 60, 90, 120, 250, np.inf]          # PM2.5 µg/m³, upper bounds inclusive (CPCB)


def category_of(pm25) -> np.ndarray:
    return pd.cut(np.asarray(pm25, float), CATEGORY_BINS, labels=False, right=True).astype(int)
