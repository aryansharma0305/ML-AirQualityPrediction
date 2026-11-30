"""Step 5: the validation scenarios fixed in stage 2 (regressor, no PCA, tuned settings, all seven families).

WF-2018      fit on targets <= 2017, evaluate on 2018 (walk-forward; earlier year, network smaller)
WF-2019      fit on targets <= 2018, evaluate on 2019 = the main validation fold (taken from step 4)
City fold k  fit on TRAIN-period rows of the other city folds, evaluate on 2019 rows of fold k
             -> new cities, out of sample in space AND time; the test period stays untouched
Persistence on the same rows is reported for every fold. Alerts use the fixed 90 µg/m³ threshold here
(validation-tuned thresholds would be fitted on some of these very rows).
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import bench as B


def folds(d):
    tr, va = d[d.split == "train"], d[d.split == "val"]
    out = [("WF-2018", "walk-forward", tr[tr.target_year <= 2017].index, tr[tr.target_year == 2018].index)]
    for k in sorted(d.fold_city.unique()):
        out.append((f"City fold {k}", "leave-city-out", tr[tr.fold_city != k].index, va[va.fold_city == k].index))
    return out


def task(name, fold, kind, fit_idx, ev_idx):
    B.N_JOBS = 3
    d = B.load()
    X = B.features()
    fit, ev = d.loc[fit_idx], d.loc[ev_idx]
    y = ev[B.TARGET].to_numpy()
    if name == "Persistence":
        pred = ev.pm25_t0.to_numpy()
    else:
        est = B.make(name, "reg", B.tuned_params(name)).fit(fit[X], fit[B.TARGET])
        pred = np.maximum(est.predict(ev[X]), 0)
    cities = ", ".join(sorted(ev.City.unique())) if kind == "leave-city-out" else "all"
    return {"model": name, "fold": fold, "scenario": kind, "fit_rows": len(fit), "eval_rows": len(ev), "eval_cities": cities,
            **B.reg_metrics(y, pred), **B.cls_metrics(y, pred, B.POOR)}


def main():
    d = B.load()
    jobs = [(m, *f) for f in folds(d) for m in ["Persistence", *B.ORDER]]
    # slowest families first so the pool stays busy
    jobs.sort(key=lambda j: j[0] not in ("AdaBoost", "GradientBoosting"))
    rows = Parallel(n_jobs=6, verbose=5)(delayed(task)(*j) for j in jobs)
    out = pd.DataFrame(rows)
    bm = pd.read_csv(B.RESULTS / "benchmark_metrics.csv")
    bl = pd.read_csv(B.RESULTS / "baseline_metrics.csv")
    main_fold = pd.concat([bm[(bm.split == "val") & (bm.subset == "all") & (~bm.pca) & (bm.approach == "regression")],
                           bl[(bl.split == "val") & (bl.subset == "all") & (bl.model == "Persistence")]])
    wf19 = main_fold.assign(fold="WF-2019", scenario="walk-forward", fit_rows=np.nan, eval_rows=main_fold.n, eval_cities="all")
    out = pd.concat([out, wf19[[c for c in out.columns if c in wf19.columns]]], ignore_index=True)
    persist = out[out.model == "Persistence"].set_index("fold").MAE
    out["skill_vs_persistence"] = 1 - out.MAE / out.fold.map(persist)
    out.to_csv(B.RESULTS / "scenario_metrics.csv", index=False)
    print(out.pivot_table(index="model", columns="fold", values="MAE").round(2).to_string())


if __name__ == "__main__":
    main()
