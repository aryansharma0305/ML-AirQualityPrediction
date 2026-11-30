"""Rebuild only the classifiers the UI needs (no PCA), when 3_ModelAnalysis/data/models/ is not available.

Per family, with the stage-3 tuned setting (results/best_params.json), fitted on 2015-18 rows exactly as stage 3 does:
  <Model>.joblib      {"cls": binary 'Poor or worse' classifier, "threshold_probability": max-F1 threshold on 2019, ...}
                      (same keys as 04_benchmark.py; "reg" is not trained - the UI is classification only)
  <Model>_cat.joblib  {"cat": six-class CPCB category classifier, ...}   (same as 07_multiclass.py)
Existing files are left alone unless --force is given. Each fit is checked against the committed stage-3 test metrics
(cls_binary_summary.csv and multiclass_metrics.csv).

Usage (repository root):  python 5/scripts/train_ui_classifiers.py [--force] [ModelName ...]
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "3_ModelAnalysis" / "scripts"))
import bench as B  # noqa: E402

K = len(B.CATEGORY_NAMES)


def run(name: str, force: bool) -> dict:
    B.MODELS.mkdir(parents=True, exist_ok=True)
    X = B.features()
    tr, va, te = B.splits(B.load())
    p = B.tuned_params(name)
    out = {"model": name}
    fb, fc = B.MODELS / f"{name}.joblib", B.MODELS / f"{name}_cat.joblib"

    if force or not fb.exists():
        e = B.make(name, "cls", p).fit(tr[X], tr[B.LABEL].astype(int))
        thr = B.best_threshold(va[B.TARGET], e.predict_proba(va[X])[:, 1], B.PROB_GRID)
        joblib.dump({"cls": e, "features": X, "params": p, "threshold_probability": thr}, fb, compress=3)
    b = joblib.load(fb)
    s = b["cls"].predict_proba(te[X])[:, 1]
    y = te[B.TARGET].to_numpy() > B.POOR
    out |= {"threshold": b["threshold_probability"], "test_PR_AUC": average_precision_score(y, s),
            "test_F1": f1_score(y, s >= b["threshold_probability"])}

    if force or not fc.exists():
        e = B.make(name, "multi", p).fit(tr[X], B.category_of(tr[B.TARGET]))
        joblib.dump({"cat": e, "features": X, "categories": B.CATEGORY_NAMES}, fc, compress=3)
    c = joblib.load(fc)["cat"]
    full = np.zeros((len(te), K))
    full[:, np.asarray(c.classes_).astype(int)] = c.predict_proba(te[X])
    yc, pc = B.category_of(te[B.TARGET]), full.argmax(1)
    out |= {"test_accuracy": accuracy_score(yc, pc), "test_macro_F1": f1_score(yc, pc, average="macro", labels=range(K), zero_division=0)}
    print(out, flush=True)
    return out


def main(args):
    force = "--force" in args
    names = [a for a in args if not a.startswith("--")] or B.ORDER
    B.N_JOBS = 8
    got = pd.DataFrame([run(m, force) for m in names]).set_index("model")
    ref_b = pd.read_csv(B.RESULTS / "cls_binary_summary.csv")
    ref_b = ref_b[(ref_b.split == "test") & (ref_b.PCA == "without PCA")].set_index("model")
    ref_m = pd.read_csv(B.RESULTS / "multiclass_metrics.csv")
    ref_m = ref_m[(ref_m.split == "test") & (ref_m.subset == "all") & ~ref_m.pca].set_index("model")
    cmp = pd.DataFrame({"PR_AUC": got.test_PR_AUC, "PR_AUC_stage3": ref_b.PR_AUC.reindex(got.index),
                        "F1": got.test_F1, "F1_stage3": ref_b.F1.reindex(got.index),
                        "accuracy": got.test_accuracy, "accuracy_stage3": ref_m.accuracy.reindex(got.index),
                        "macro_F1": got.test_macro_F1, "macro_F1_stage3": ref_m.macro_F1.reindex(got.index)})
    print(cmp.round(4).to_string())
    worst = max((cmp.PR_AUC - cmp.PR_AUC_stage3).abs().max(), (cmp.accuracy - cmp.accuracy_stage3).abs().max())
    print(f"largest difference from the committed stage-3 test metrics: {worst:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
