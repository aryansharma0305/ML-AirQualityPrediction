"""Training harness shared by every model notebook (Step 3).

Every model goes through the same steps, so results are comparable:

  tune(name, make, grid)            fit each config on the `val` fold (train 2015-18 -> 2019),
                                    pick the lowest validation MAE, save best params
  benchmark(name, make, params)     for each fold (test, roll2018) and PCA off/on:
                                      - regressor  -> PM2.5 forecast (regression metrics, and
                                                      "Poor" = forecast > 90: classification option 1)
                                      - classifier -> P(Poor) (direct classifier: option 2)
                                    records train/predict time and model size, saves predictions,
                                    saves the final test-fold models (no PCA) for the UI

`make(task, params)` must return an unfitted estimator for task "reg" or "cls".
PCA = StandardScaler + PCA(95% variance), fitted on the training rows only (inside a Pipeline).
The classifier reuses the regressor's tuned hyper-parameters (documented simplification).
"""
from __future__ import annotations

import json
import pickle
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import ROOT, TARGET, TARGET_CLS, evaluate, features, load, make_split

RESULTS = ROOT / "reports" / "benchmark"      # small CSV/JSON results (tracked in git)
ARTIFACTS = ROOT / "models"                   # model files + predictions (git-ignored)
PCA_VARIANCE = 0.95
SEED = 42

_DATA: dict[str, pd.DataFrame] = {}


def data(variant: str = "ffill") -> pd.DataFrame:
    """The 250k-row sample (cached per variant)."""
    if variant not in _DATA:
        _DATA[variant] = load(variant, sample=True)
    return _DATA[variant]


def with_pca(est):
    return make_pipeline(StandardScaler(), PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED), est)


def _size_mb(est) -> float:
    return len(pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6


def _fit(est, X, y):
    t = time.perf_counter()
    est.fit(X, y)
    return time.perf_counter() - t


def _timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


# ------------------------------------------------------------------------------------------ tuning
def tune(name: str, make, grid: list[dict], variant: str = "ffill") -> tuple[dict, pd.DataFrame]:
    """Fit each config (regression, raw features) on the val fold; select by validation MAE."""
    df, X = data(variant), features()
    train, ev = make_split(df, "val")
    rows = []
    for i, params in enumerate(grid, 1):
        est = make("reg", params)
        t_fit = _fit(est, train[X], train[TARGET])
        pred, t_pred = _timed(lambda: est.predict(ev[X]))
        m = evaluate(ev, pred=pred, by=()).iloc[0]
        rows.append({"config": i, **{f"param_{k}": v for k, v in params.items()},
                     "val_MAE": m.MAE, "val_RMSE": m.RMSE, "val_R2": m.R2, "val_F1": m.F1,
                     "train_s": round(t_fit, 1), "predict_s": round(t_pred, 2)})
        print(f"  config {i}/{len(grid)} {params} -> val MAE {m.MAE:.2f}  ({t_fit:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    best = grid[int(table.val_MAE.idxmin())]
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"{name}_tuning.csv", index=False)
    (RESULTS / f"{name}_best_params.json").write_text(json.dumps(best, indent=1, default=str))
    return best, table


def best_params(name: str) -> dict:
    return json.loads((RESULTS / f"{name}_best_params.json").read_text())


# --------------------------------------------------------------------------------------- benchmark
def benchmark(name: str, make, params: dict, folds=("test", "roll2018"), pcas=(False, True),
              variant: str = "ffill", tag: str = "", save_models: bool = True) -> pd.DataFrame:
    """Train + evaluate on each fold, with and without PCA. Returns the long results table."""
    df, X = data(variant), features()
    label = name + (f"_{tag}" if tag else "")
    out = []
    for fold in folds:
        train, ev = make_split(df, fold)
        for use_pca in pcas:
            reg, cls = make("reg", params), make("cls", params)
            if use_pca:
                reg, cls = with_pca(reg), with_pca(cls)
            t_reg = _fit(reg, train[X], train[TARGET])
            pred, p_reg = _timed(lambda: reg.predict(ev[X]))
            t_cls = _fit(cls, train[X], train[TARGET_CLS])
            prob, p_cls = _timed(lambda: cls.predict_proba(ev[X])[:, 1])
            n_comp = int(reg[1].n_components_) if use_pca else len(X)

            common = {"model": name, "variant": variant, "fold": fold, "pca": use_pca, "n_inputs": n_comp,
                      "n_train": len(train)}
            reg_tab = evaluate(ev, pred=pred).reset_index()
            reg_tab = reg_tab.assign(approach="regression", train_s=t_reg, predict_s=p_reg, size_mb=_size_mb(reg))
            cls_tab = evaluate(ev, score=prob, threshold=0.5).reset_index()
            cls_tab = cls_tab.assign(approach="direct_classifier", train_s=t_cls, predict_s=p_cls, size_mb=_size_mb(cls))
            for t in (reg_tab, cls_tab):
                for k, v in reversed(common.items()):
                    t.insert(0, k, v)
                out.append(t)

            keep = ev[["StationId", "City", "datetime", "target_datetime", "phase", "station_seen", TARGET]]
            pdir = ARTIFACTS / "predictions"
            pdir.mkdir(parents=True, exist_ok=True)
            keep.assign(pred=pred, prob_poor=prob).to_parquet(
                pdir / f"{label}_{fold}{'_pca' if use_pca else ''}.parquet", index=False)
            if save_models and fold == "test" and not use_pca:
                mdir = ARTIFACTS / "trained"
                mdir.mkdir(parents=True, exist_ok=True)
                joblib.dump({"reg": reg, "cls": cls, "features": X, "params": params},
                            mdir / f"{label}.joblib", compress=3)
            r = reg_tab.iloc[0]
            print(f"  {fold:9s} pca={str(use_pca):5s} inputs={n_comp:3d}  MAE {r.MAE:6.2f}  F1(reg>90) {r.F1:.3f}  "
                  f"F1(direct) {cls_tab.iloc[0].F1:.3f}  PR-AUC(direct) {cls_tab.iloc[0].PR_AUC:.3f}  "
                  f"train {t_reg + t_cls:5.0f}s", flush=True)
    res = pd.concat(out, ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS / f"{label}_results.csv", index=False)
    return res


def summary(res: pd.DataFrame, fold: str = "test") -> pd.DataFrame:
    """Compact view: overall row per approach x PCA for one fold."""
    cols = ["pca", "approach", "n_inputs", "MAE", "RMSE", "R2", "MAE_top5pct", "precision", "recall", "F1", "PR_AUC",
            "recall_very_poor", "recall_severe", "train_s", "predict_s", "size_mb"]
    r = res[(res.fold == fold) & (res.subset == "all")]
    return r[[c for c in cols if c in r.columns]].round(3).reset_index(drop=True)


def breakdown(res: pd.DataFrame, fold: str = "test", pca: bool = False) -> pd.DataFrame:
    """Regression-approach metrics by lockdown phase and known/new station."""
    r = res[(res.fold == fold) & (res.pca == pca) & (res.approach == "regression")]
    return r[["subset", "n", "MAE", "RMSE", "R2", "F1", "PR_AUC", "recall_very_poor"]].round(3).reset_index(drop=True)
