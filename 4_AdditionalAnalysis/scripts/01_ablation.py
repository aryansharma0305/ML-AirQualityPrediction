"""Analysis A - feature analysis and ablation, for all seven model families.

Variants (regressor, tuned stage-3 settings, fit 2015-18, score 2019 and 2020):
  full 80 selected features (reference)
  - <group>   drop one feature family (pollutant history, neighbours, meteorology, fires, calendar, missingness, location)
  top 40      only the 40 most important selected features (feature-selection effect, smaller)
  all 110     every stage-2 candidate (no selection)
  + target-hour weather   adds ERA5 at t+24 (abl_tgt_*) = a perfect weather forecast. NOT a legitimate
              forecast input; it measures how much a weather forecast could add (nowcast upper bound).
The PCA effect for every family comes from stage 3 (results/benchmark_metrics.csv) and is merged in here.
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common4 as K
from common4 import B

ABL = [f"abl_tgt_{c}" for c in ("t2m", "rh", "ws", "blh", "vent", "precip")]


def variants():
    sel = B.features()
    g = K.groups()
    d = K.dictionary()
    out = {"full (80)": sel}
    for fam, cols in g.items():
        out[f"- {fam}"] = [c for c in sel if c not in cols]
    ranked = d[d.selected].sort_values("perm_importance_mae", ascending=False).feature.tolist()
    out["top 40 only"] = ranked[:40]
    out["all 110 candidates"] = d.feature.tolist()
    out["+ target-hour weather"] = sel + ABL
    return out


def task(name, variant, cols):
    B.N_JOBS = 3
    s = pd.read_parquet(B.STAGE2 / "data" / "features_sample.parquet", columns=list(dict.fromkeys(
        ["split", B.TARGET, *cols, *ABL])))
    tr, va, te = (s[s.split == x] for x in ("train", "val", "test"))
    est = B.make(name, "reg", B.tuned_params(name)).fit(tr[cols], tr[B.TARGET])
    row = {"model": name, "variant": variant, "n_features": len(cols)}
    for split, ev in (("val", va), ("test", te)):
        p = np.maximum(est.predict(ev[cols]), 0)
        m = B.reg_metrics(ev[B.TARGET], p)
        c = B.cls_metrics(ev[B.TARGET], p, B.POOR)
        row |= {f"{split}_MAE": m["MAE"], f"{split}_MAE_top5pct": m["MAE_top5pct"], f"{split}_F1": c["F1"], f"{split}_PR_AUC": c["PR_AUC"]}
    return row


def main():
    K.RESULTS.mkdir(parents=True, exist_ok=True)
    v = variants()
    jobs = [(m, k, cols) for m in B.ORDER for k, cols in v.items()]
    jobs.sort(key=lambda j: j[0] not in ("AdaBoost", "GradientBoosting"))      # slow families first
    rows = Parallel(n_jobs=4, verbose=5)(delayed(task)(*j) for j in jobs)
    out = pd.DataFrame(rows)
    ref = out[out.variant == "full (80)"].set_index("model")
    for split in ("val", "test"):
        out[f"{split}_MAE_change"] = out[f"{split}_MAE"] - out.model.map(ref[f"{split}_MAE"])
    # PCA effect from stage 3 (same tuned settings, same rows)
    bm = pd.read_csv(B.RESULTS / "benchmark_metrics.csv")
    bm = bm[(bm.subset == "all") & (bm.approach == "regression") & bm.pca]
    pca = bm.pivot_table(index="model", columns="split", values="MAE")
    pca_rows = pd.DataFrame({"model": pca.index, "variant": "PCA (42 components)", "n_features": 42,
                             "val_MAE": pca["val"].values, "test_MAE": pca["test"].values})
    pca_rows["val_MAE_change"] = pca_rows.val_MAE - pca_rows.model.map(ref.val_MAE)
    pca_rows["test_MAE_change"] = pca_rows.test_MAE - pca_rows.model.map(ref.test_MAE)
    out = pd.concat([out, pca_rows], ignore_index=True)
    out.to_csv(K.RESULTS / "ablation.csv", index=False)
    (K.RESULTS / "ablation_groups.json").write_text(json.dumps({k: len(c) for k, c in v.items()}, indent=2))
    print(out.pivot_table(index="variant", columns="model", values="val_MAE_change").round(2).to_string())


if __name__ == "__main__":
    main()
