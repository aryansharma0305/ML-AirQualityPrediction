"""Chronological exploratory benchmark: 7 regressors, PCA on/off, parallel random search.

The selected dataset has unresolved source-availability leakage. Scores are retrospective only.
"""
from pathlib import Path
import json
import os
import time
import warnings
import sys
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, precision_score, recall_score, f1_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
RESULTS = HERE / "results"
SOURCE = ROOT / "2_FeatureEngineering" / "data" / "provisional_70_feature_matrix.parquet"
SEED = 42
POOR = 90.0
N_TUNE = 8000
N_ITER = 2


def specs():
    return {
        "DecisionTree": (DecisionTreeRegressor(random_state=SEED), {"max_depth": randint(5, 16), "min_samples_leaf": randint(10, 60)}),
        "RandomForest": (RandomForestRegressor(n_estimators=40, n_jobs=1, random_state=SEED), {"max_depth": randint(8, 18), "min_samples_leaf": randint(5, 30), "max_features": uniform(.5, .5)}),
        "AdaBoost": (AdaBoostRegressor(n_estimators=40, random_state=SEED), {"learning_rate": uniform(.03, .17), "loss": ["linear", "square"]}),
        "GradientBoosting": (GradientBoostingRegressor(n_estimators=60, random_state=SEED), {"learning_rate": uniform(.03, .12), "max_depth": randint(2, 5), "min_samples_leaf": randint(10, 40)}),
        "XGBoost": (XGBRegressor(n_estimators=80, n_jobs=1, tree_method="hist", objective="reg:squarederror", random_state=SEED), {"max_depth": randint(3, 8), "learning_rate": uniform(.03, .12), "subsample": uniform(.7, .3)}),
        "LightGBM": (LGBMRegressor(n_estimators=80, n_jobs=1, verbosity=-1, random_state=SEED), {"num_leaves": randint(15, 55), "learning_rate": uniform(.03, .12), "min_child_samples": randint(15, 50)}),
        "CatBoost": (CatBoostRegressor(iterations=80, thread_count=1, verbose=False, random_seed=SEED, loss_function="RMSE", allow_writing_files=False), {"depth": randint(4, 8), "learning_rate": uniform(.03, .12), "l2_leaf_reg": uniform(2, 6)}),
    }


def metrics(y, pred):
    truth = np.asarray(y, dtype=float)
    pred = np.maximum(np.asarray(pred, dtype=float), 0)
    label = truth > POOR
    guessed = pred > POOR
    p95 = np.quantile(truth, .95)
    p99 = np.quantile(truth, .99)
    return {"MAE": mean_absolute_error(truth, pred), "RMSE": np.sqrt(mean_squared_error(truth, pred)),
            "R2": r2_score(truth, pred), "MAE_top5pct": mean_absolute_error(truth[truth>=p95], pred[truth>=p95]),
            "MAE_top1pct": mean_absolute_error(truth[truth>=p99], pred[truth>=p99]),
            "precision_poor": precision_score(label, guessed, zero_division=0),
            "recall_poor": recall_score(label, guessed, zero_division=0),
            "F1_poor": f1_score(label, guessed, zero_division=0),
            "PR_AUC_poor": average_precision_score(label, pred),
            "poor_prevalence": label.mean()}


def main(only=None):
    DATA.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    d = pd.read_parquet(SOURCE)
    ids = ["StationId", "City", "State", "datetime", "target_datetime", "split", "target_pm25_t24", "target_poor_t24"]
    cols = [c for c in d if c not in ids]
    assert len(cols) == 70 and not d[cols].isna().any().any()
    tr, va, te = (d.loc[d.split.eq(s)].sort_values("target_datetime") for s in ("train", "val", "test"))
    # Tune on a chronologically ordered, evenly spaced training subset. Never use 2019/2020 for search.
    ix = np.linspace(0, len(tr)-1, N_TUNE, dtype=int)
    tune = tr.iloc[ix]
    raw_tune = tune[cols].to_numpy("float32")
    raw_train = tr[cols].to_numpy("float32")
    raw_val = va[cols].to_numpy("float32")
    raw_test = te[cols].to_numpy("float32")
    scaler = StandardScaler().fit(raw_train)
    pca = PCA(n_components=.95, svd_solver="full", random_state=SEED).fit(scaler.transform(raw_train))
    feature_sets = {"without_PCA": (raw_tune, raw_train, raw_val, raw_test),
                    "with_PCA": (raw_tune, raw_train, raw_val, raw_test)}
    pca_info = {"n_source_features": len(cols), "n_components": int(pca.n_components_),
                "explained_variance_sum": float(pca.explained_variance_ratio_.sum()),
                "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                "fit_rows": len(tr), "fit_split": "train"}
    (RESULTS / "pca_summary.json").write_text(json.dumps(pca_info, indent=2))
    rows = pd.read_csv(RESULTS / "benchmark_metrics.csv").to_dict("records") if only and (RESULTS / "benchmark_metrics.csv").exists() else []
    if only == "Baselines":
        rows = [row for row in rows if row["model"] not in ("Persistence", "SeasonalMedian")]
    tuning_rows = pd.read_csv(RESULTS / "tuning_results.csv").to_dict("records") if only and (RESULTS / "tuning_results.csv").exists() else []
    ytrain, yval, ytest = (z.target_pm25_t24.to_numpy("float32") for z in (tr, va, te))

    # Persistence and a train-only station/month/hour seasonal baseline.
    raw_pm = pd.read_parquet(ROOT / "1_preprocesssinng and EDA" / "data" / "retained_106_features.parquet",
                             columns=["StationId", "datetime", "pm25_t0"])
    for split_name, frame, truth in (() if only and only != "Baselines" else (("validation", va, yval), ("test", te, ytest))):
        pred = frame[["StationId", "datetime"]].merge(raw_pm, on=["StationId", "datetime"],
                  how="left", validate="one_to_one").pm25_t0.to_numpy("float32")
        assert np.isfinite(pred).all()
        rows.append({"model": "Persistence", "PCA": "none", "split": split_name, "n_inputs": 1,
                     "tune_best_MAE": np.nan, "fit_seconds": 0, **metrics(truth, pred)})
    keys = ["StationId", "month", "hour"]
    hist = tr[["StationId", "target_datetime", "target_pm25_t24"]].copy()
    hist["month"] = hist.target_datetime.dt.month; hist["hour"] = hist.target_datetime.dt.hour
    station_profile = hist.groupby(keys).target_pm25_t24.median()
    city_profile = tr.assign(month=tr.target_datetime.dt.month, hour=tr.target_datetime.dt.hour).groupby(["City", "month", "hour"]).target_pm25_t24.median()
    global_median = float(np.median(ytrain))
    for split_name, frame, truth in (() if only and only != "Baselines" else (("validation", va, yval), ("test", te, ytest))):
        pred = []
        for r in frame[["StationId", "City", "target_datetime"]].itertuples(index=False):
            key = (r.StationId, r.target_datetime.month, r.target_datetime.hour)
            value = station_profile.get(key, np.nan)
            if pd.isna(value): value = city_profile.get((r.City, key[1], key[2]), global_median)
            pred.append(value)
        rows.append({"model": "SeasonalMedian", "PCA": "none", "split": split_name, "n_inputs": 3,
                     "tune_best_MAE": np.nan, "fit_seconds": 0, **metrics(truth, pred)})
    if only == "Baselines":
        pd.DataFrame(rows).to_csv(RESULTS / "benchmark_metrics.csv", index=False)
        return

    # The embargo is 24 clock hours, not 24 rows (many stations share each hour).
    times = tune.target_datetime.to_numpy()
    cv = []
    for start, end in (("2017-01-01", "2018-01-01"), ("2018-01-01", "2019-01-01")):
        cutoff = np.datetime64(start)
        cv.append((np.flatnonzero(times < cutoff - np.timedelta64(24, "h")),
                   np.flatnonzero((times >= cutoff) & (times < np.datetime64(end)))))
    for name, (model, space) in specs().items():
        if only and name != only: continue
        for branch, (X_tune, X_train, X_val, X_test) in feature_sets.items():
            t0 = time.perf_counter()
            if branch == "with_PCA":
                estimator = Pipeline([("scaler", StandardScaler()),
                                      ("pca", PCA(n_components=.95, svd_solver="full", random_state=SEED)),
                                      ("model", clone(model))])
                search_space = {"model__" + k: v for k, v in space.items()}
            else:
                estimator, search_space = clone(model), space
            search = RandomizedSearchCV(estimator, search_space, n_iter=N_ITER, cv=cv, scoring="neg_mean_absolute_error",
                                        n_jobs=2, random_state=SEED, refit=True, error_score="raise")
            search.fit(X_tune, tune.target_pm25_t24.to_numpy("float32"))
            tuning_rows.append({"model": name, "PCA": branch, "best_cv_MAE": -search.best_score_,
                                "best_params": json.dumps(search.best_params_), "tune_seconds": time.perf_counter()-t0})
            chosen = search.best_estimator_  # refit selected settings on the full training period
            t1 = time.perf_counter(); chosen.fit(X_train, ytrain); fit_s = time.perf_counter()-t1
            for split_name, X_eval, truth in (("validation", X_val, yval), ("test", X_test, ytest)):
                pred = np.maximum(chosen.predict(X_eval), 0)
                rows.append({"model": name, "PCA": branch, "split": split_name,
                             "n_inputs": int(pca.n_components_) if branch == "with_PCA" else X_train.shape[1], "tune_best_MAE": -search.best_score_,
                             "fit_seconds": fit_s, **metrics(truth, pred)})
                if split_name == "test":
                    pd.DataFrame({"StationId": te.StationId.to_numpy(), "target_datetime": te.target_datetime.to_numpy(),
                                  "actual": truth, "predicted": pred}).to_parquet(DATA / f"predictions_{name}_{branch}.parquet", index=False)
            pd.DataFrame(rows).to_csv(RESULTS / "benchmark_metrics.csv", index=False)
            pd.DataFrame(tuning_rows).to_csv(RESULTS / "tuning_results.csv", index=False)
            print(f"{name:18s} {branch:12s} CV MAE {-search.best_score_:.2f}, test MAE {rows[-1]['MAE']:.2f}", flush=True)
    (RESULTS / "run_manifest.json").write_text(json.dumps({"train_rows":len(tr), "val_rows":len(va), "test_rows":len(te),
        "tune_rows":len(tune), "tune_iterations":N_ITER, "cv":"rolling 2017/2018 target years; 24 clock-hour embargo",
        "important_limit":"Retrospective exploratory scores only; source-time leakage documented in stage 1."}, indent=2))

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main(sys.argv[1] if len(sys.argv) > 1 else None)
