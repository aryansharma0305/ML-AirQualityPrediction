"""Step 4: the benchmark - 7 model families x {without, with PCA} x {regressor, direct classifier}.

For every combination: fit on train (2015-18) -> predict val (2019) and test (Jan-Jun 2020).
Alert thresholds (forecast >= x µg/m³ for the regressor, probability >= p for the classifier) are chosen
to maximise F1 on VALIDATION, then applied unchanged to test. Fit time, prediction time and model size
are recorded for the efficiency analysis. The no-PCA models are saved for the UI.
Usage: python 04_benchmark.py [ModelName ...]
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd

import bench as B


def run(name, X, tr, va, te):
    p = B.tuned_params(name)
    rows, eff = [], []
    for use_pca in (False, True):
        est, preds = {}, {}
        for task in ("reg", "cls"):
            e = B.make(name, task, p)
            e = B.with_pca(e) if use_pca else e
            y = tr[B.TARGET] if task == "reg" else tr[B.LABEL].astype(int)
            _, fit_s = B.timed(lambda: e.fit(tr[X], y))
            pv = B.predict(e, va[X], task)
            pt, pred_s = B.timed(lambda: B.predict(e, te[X], task))
            n_in = int(e[1].n_components_) if use_pca else len(X)
            eff.append({"model": name, "pca": use_pca, "task": task, "n_inputs": n_in, "fit_s": fit_s,
                        "predict_ms_per_1k_rows": 1000 * pred_s / len(te) * 1000, "size_mb": B.size_mb(e)})
            est[task], preds[task] = e, (pv, pt)
            print(f"  {name:17s} pca={use_pca!s:5s} {task}: fit {fit_s:6.1f}s, inputs {n_in}", flush=True)
        thr_reg = B.best_threshold(va[B.TARGET], preds["reg"][0], B.REG_GRID)
        thr_prob = B.best_threshold(va[B.TARGET], preds["cls"][0], B.PROB_GRID)
        for i, (split, ev) in enumerate((("val", va), ("test", te))):
            info = {"model": name, "pca": use_pca, "split": split, "n_inputs": eff[-1]["n_inputs"]}
            rows += B.evaluate(ev, info, pred=preds["reg"][i], prob=preds["cls"][i], thr_reg=thr_reg, thr_prob=thr_prob)
            ev[["StationId", "City", "datetime", "target_datetime", "station_in_train", B.TARGET]].assign(
                pred=preds["reg"][i].astype("float32"), prob_poor=preds["cls"][i].astype("float32")).to_parquet(
                B.PRED / f"{name}_{'pca' if use_pca else 'raw'}_{split}.parquet", index=False)
        if not use_pca:
            joblib.dump({"reg": est["reg"], "cls": est["cls"], "features": X, "params": p,
                         "threshold_forecast": thr_reg, "threshold_probability": thr_prob},
                        B.MODELS / f"{name}.joblib", compress=3)
        t = [r for r in rows if r["split"] == "test" and r["subset"] == "all" and r["pca"] == use_pca]
        print(f"  -> test MAE {t[0]['MAE']:.2f} | F1 derived {t[0]['F1']:.3f} (thr {thr_reg}) | F1 direct {t[1]['F1']:.3f} "
              f"(thr {thr_prob:.2f}) | PR-AUC {t[0]['PR_AUC']:.3f}/{t[1]['PR_AUC']:.3f}", flush=True)
    return rows, eff


def merge(path, new, names):
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.model.isin(names)], new])
    new.to_csv(path, index=False)


def main(names):
    for d in (B.PRED, B.MODELS):
        d.mkdir(parents=True, exist_ok=True)
    X = B.features()
    tr, va, te = B.splits(B.load())
    rows, eff = [], []
    for name in names:
        r, e = run(name, X, tr, va, te)
        rows += r
        eff += e
        merge(B.RESULTS / "benchmark_metrics.csv", pd.DataFrame(r), [name])
        merge(B.RESULTS / "efficiency.csv", pd.DataFrame(e), [name])
    (B.RESULTS / "benchmark_manifest.json").write_text(json.dumps({
        "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te), "features": len(X), "target": B.TARGET,
        "label": "target_pm25_t24 > 90", "pca": "StandardScaler + PCA(95% variance) fitted on train inside each pipeline",
        "thresholds": "F1-optimal on validation (2019), applied unchanged to test",
        "tuning": "regression grid fit on train, scored on val; best setting reused for the classifier and PCA branches"}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or B.ORDER)
