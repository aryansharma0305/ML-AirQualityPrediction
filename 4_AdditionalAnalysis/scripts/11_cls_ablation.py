"""Analysis A (classification) - feature-family ablation for the 'Poor or worse' classifiers, all seven families.

Same variants as the feature study: drop one family / top-40 / all 110 / + true target-hour weather (an upper
bound, not a legitimate input). Each variant refits the direct classifier (tuned setting) on 2015-18; the alert
threshold is re-chosen on 2019 (max F1) and applied to 2020. Metrics: PR-AUC (threshold-free) and F1.
PCA comes from the stage-3 benchmark.
"""
import importlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, f1_score

import common4 as K
from common4 import B

OUT = K.RESULTS / "classification"
abl = importlib.import_module("01_ablation")


def task(name, variant, cols):
    B.N_JOBS = 3
    s = pd.read_parquet(B.STAGE2 / "data" / "features_sample.parquet", columns=list(dict.fromkeys(["split", B.TARGET, *cols])))
    tr, va, te = (s[s.split == x] for x in ("train", "val", "test"))
    est = B.make(name, "cls", B.tuned_params(name)).fit(tr[cols], (tr[B.TARGET] > B.POOR).astype(int))
    pv, pt = est.predict_proba(va[cols])[:, 1], est.predict_proba(te[cols])[:, 1]
    yv, yt = va[B.TARGET].to_numpy() > B.POOR, te[B.TARGET].to_numpy() > B.POOR
    thr = B.best_threshold(va[B.TARGET], pv, B.PROB_GRID)
    return {"model": name, "variant": variant, "n_features": len(cols), "threshold": thr,
            "val_PR_AUC": average_precision_score(yv, pv), "test_PR_AUC": average_precision_score(yt, pt),
            "val_F1": f1_score(yv, pv >= thr), "test_F1": f1_score(yt, pt >= thr)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v = abl.variants()
    jobs = sorted([(m, k, c) for m in B.ORDER for k, c in v.items()], key=lambda j: j[0] not in ("AdaBoost", "GradientBoosting"))
    out = pd.DataFrame(Parallel(n_jobs=4, verbose=5)(delayed(task)(*j) for j in jobs))
    bm = pd.read_csv(B.RESULTS / "benchmark_metrics.csv")
    p = bm[(bm.subset == "all") & (bm.approach == "direct classifier") & bm.pca]
    pv = p.pivot_table(index="model", columns="split", values=["PR_AUC", "F1"])
    out = pd.concat([out, pd.DataFrame({"model": pv.index, "variant": "PCA (42 components)", "n_features": 42,
                                        "val_PR_AUC": pv[("PR_AUC", "val")].values, "test_PR_AUC": pv[("PR_AUC", "test")].values,
                                        "val_F1": pv[("F1", "val")].values, "test_F1": pv[("F1", "test")].values})], ignore_index=True)
    ref = out[out.variant == "full (80)"].set_index("model")
    for c in ("val_PR_AUC", "test_PR_AUC", "val_F1", "test_F1"):
        out[c + "_change"] = out[c] - out.model.map(ref[c])
    out.to_csv(OUT / "ablation_cls.csv", index=False)
    print(out.pivot_table(index="variant", columns="model", values="val_PR_AUC_change").round(3).to_string())


if __name__ == "__main__":
    main()
