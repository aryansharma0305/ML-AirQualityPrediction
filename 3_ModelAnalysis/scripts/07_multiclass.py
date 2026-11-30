"""Step 7: six-class CPCB category classifiers - 7 families x {without, with PCA}.

Target: CPCB PM2.5 category of the hour t+24 (Good <=30, Satisfactory <=60, Moderate <=90, Poor <=120,
Very Poor <=250, Severe >250 µg/m³). Same rows, splits and 80 features as every other model; each family
reuses its tuned stage-3 setting (as the binary classifiers do). Prediction = most probable category.
Baselines: the category now (persistence) and the training-period seasonal-median category.

Writes results/multiclass_metrics.csv, multiclass_per_class.csv, efficiency rows (task 'multi'),
data/predictions/<Model>_<raw|pca>_<split>_cat.parquet (class probabilities), data/models/<Model>_cat.joblib.
Usage: python 07_multiclass.py [ModelName ...]
"""
import sys

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score

import bench as B

K = len(B.CATEGORY_NAMES)


def cat_metrics(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    poor_t, poor_p = y >= 3, pred >= 3
    return {"accuracy": accuracy_score(y, pred), "macro_F1": f1_score(y, pred, average="macro", labels=range(K), zero_division=0),
            "weighted_F1": f1_score(y, pred, average="weighted", labels=range(K), zero_division=0),
            "kappa_quadratic": cohen_kappa_score(y, pred, weights="quadratic"), "within_one": float(np.mean(np.abs(y - pred) <= 1)),
            "poor_or_worse_recall": recall_score(poor_t, poor_p, zero_division=0), "poor_or_worse_precision": precision_score(poor_t, poor_p, zero_division=0)}


def per_class(y, pred, info):
    rows = []
    for k, name in enumerate(B.CATEGORY_NAMES):
        t, p = np.asarray(y) == k, np.asarray(pred) == k
        rows.append({**info, "category": name, "support": int(t.sum()), "recall": float(p[t].mean()) if t.any() else np.nan,
                     "precision": float(t[p].mean()) if p.any() else np.nan})
    return rows


def run(name, use_pca):
    B.N_JOBS = 5
    X = B.features()
    tr, va, te = B.splits(B.load())
    e = B.make(name, "multi", B.tuned_params(name))
    e = B.with_pca(e) if use_pca else e
    ytr = B.category_of(tr[B.TARGET])
    _, fit_s = B.timed(lambda: e.fit(tr[X], ytr))
    rows, pcs = [], []
    for split, ev in (("val", va), ("test", te)):
        (prob, pred_s) = B.timed(lambda: e.predict_proba(ev[X]))
        full = np.zeros((len(ev), K))
        full[:, list(np.asarray(e.classes_ if not use_pca else e[-1].classes_).astype(int))] = prob
        pred = full.argmax(1)
        y = B.category_of(ev[B.TARGET])
        info = {"model": name, "pca": use_pca, "split": split}
        for sub, m in B.subsets(ev).items():
            rows.append({**info, "subset": sub, "n": int(m.sum()), **cat_metrics(y[m], pred[m])})
        pcs += per_class(y, pred, info)
        out = ev[["StationId", "City", "datetime", "target_datetime", "station_in_train", B.TARGET]].copy()
        out["true_cat"], out["pred_cat"] = y, pred
        for k, n in enumerate(B.CATEGORY_NAMES):
            out[f"p_{k}"] = full[:, k].astype("float32")
        out.to_parquet(B.PRED / f"{name}_{'pca' if use_pca else 'raw'}_{split}_cat.parquet", index=False)
        if split == "test":
            eff = {"model": name, "pca": use_pca, "task": "multi", "n_inputs": int(e[1].n_components_) if use_pca else len(X),
                   "fit_s": fit_s, "predict_ms_per_1k_rows": 1000 * pred_s / len(ev) * 1000, "size_mb": B.size_mb(e)}
    if not use_pca:
        joblib.dump({"cat": e, "features": X, "categories": B.CATEGORY_NAMES}, B.MODELS / f"{name}_cat.joblib", compress=3)
    t = [r for r in rows if r["split"] == "test" and r["subset"] == "all"][0]
    print(f"{name:17s} pca={use_pca!s:5s} fit {fit_s:6.0f}s | test acc {t['accuracy']:.3f} macroF1 {t['macro_F1']:.3f} "
          f"kappa {t['kappa_quadratic']:.3f} within1 {t['within_one']:.3f}", flush=True)
    return rows, pcs, eff


def baselines():
    import importlib
    base = importlib.import_module("01_baselines")
    tr, va, te = B.splits(B.load())
    rows, pcs = [], []
    for name, fn in [("Persistence", lambda ev: ev.pm25_t0.to_numpy()), ("Seasonal median", lambda ev: base.seasonal(tr, ev))]:
        for split, ev in (("val", va), ("test", te)):
            pred, y = B.category_of(fn(ev)), B.category_of(ev[B.TARGET])
            info = {"model": name, "pca": False, "split": split}
            for sub, m in B.subsets(ev).items():
                rows.append({**info, "subset": sub, "n": int(m.sum()), **cat_metrics(y[m], pred[m])})
            pcs += per_class(y, pred, info)
            out = ev[["StationId", "target_datetime", B.TARGET]].copy()
            out["true_cat"], out["pred_cat"] = y, pred
            out.to_parquet(B.PRED / f"{name.replace(' ', '_')}_{split}_cat.parquet", index=False)
    return rows, pcs


def main(names):
    jobs = [(m, p) for m in names for p in (False, True)]
    jobs.sort(key=lambda j: {"GradientBoosting": 0, "AdaBoost": 1}.get(j[0], 2))      # slowest first
    res = Parallel(n_jobs=4, verbose=0)(delayed(run)(*j) for j in jobs)
    rows = [r for x in res for r in x[0]]
    pcs = [r for x in res for r in x[1]]
    eff = [x[2] for x in res]
    br, bp = baselines()
    rows, pcs = br + rows, bp + pcs
    for path, new in ((B.RESULTS / "multiclass_metrics.csv", pd.DataFrame(rows)), (B.RESULTS / "multiclass_per_class.csv", pd.DataFrame(pcs))):
        if path.exists():
            old = pd.read_csv(path)
            new = pd.concat([old[~old.model.isin(set(new.model))], new])
        new.to_csv(path, index=False)
    e = pd.read_csv(B.RESULTS / "efficiency.csv")
    e = pd.concat([e[~((e.task == "multi") & e.model.isin(names))], pd.DataFrame(eff)])
    e.to_csv(B.RESULTS / "efficiency.csv", index=False)
    m = pd.DataFrame(rows)
    print(m[(m.split == "test") & (m.subset == "all")][["model", "pca", "accuracy", "macro_F1", "kappa_quadratic", "within_one",
                                                          "poor_or_worse_recall"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or B.ORDER)
