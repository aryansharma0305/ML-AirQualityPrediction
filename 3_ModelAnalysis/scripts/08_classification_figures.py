"""Step 8: figures and summary for the binary 'Poor or worse' classifiers (direct classifiers, with and without PCA).

Uses the probabilities saved by 04_benchmark.py. The alert threshold of each model was chosen on 2019 (max F1).
The 'reference' model for single-model plots is chosen on 2019 validation PR-AUC (never on test).
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

import bench as B
from viz import CAT, TEXT, TEXT2

F = B.FIG
COL = dict(zip(B.ORDER, CAT)) | {"Persistence": TEXT}


def load(name, split, pca=False):
    p = pd.read_parquet(B.PRED / f"{name}_{'pca' if pca else 'raw'}_{split}.parquet")
    return p[B.TARGET].to_numpy() > B.POOR, p.prob_poor.to_numpy()


def main():
    bm = pd.read_csv(B.RESULTS / "benchmark_metrics.csv")
    d = bm[(bm.approach == "direct classifier") & (bm.subset == "all")]
    thr = d[d.split == "test"].set_index(["model", "pca"]).threshold
    val_prauc = d[(d.split == "val") & ~d.pca].set_index("model").PR_AUC
    ref = val_prauc.idxmax()
    rows = []
    for m in B.ORDER:
        for pca in (False, True):
            for split in ("val", "test"):
                y, s = load(m, split, pca)
                a = s >= thr[(m, pca)]
                rows.append({"model": m, "PCA": "with PCA" if pca else "without PCA", "split": split, "threshold": thr[(m, pca)],
                             "precision": precision_score(y, a), "recall": recall_score(y, a), "F1": f1_score(y, a),
                             "PR_AUC": average_precision_score(y, s), "ROC_AUC": roc_auc_score(y, s), "Brier": brier_score_loss(y, s),
                             "accuracy": float(np.mean(a == y)), "alert_rate": float(a.mean())})
    pt = pd.read_parquet(B.PRED / "Persistence_test.parquet")
    py, ps = pt[B.TARGET].to_numpy() > B.POOR, pt.pred.to_numpy()
    pthr = float(bm[(bm.model == "Persistence")].threshold.iloc[0]) if "Persistence" in set(bm.model) else 87.5
    bl = pd.read_csv(B.RESULTS / "baseline_metrics.csv")
    pthr = float(bl[(bl.model == "Persistence") & (bl.split == "test") & (bl.subset == "all")].threshold.iloc[0])
    pa = ps >= pthr
    rows.append({"model": "Persistence", "PCA": "--", "split": "test", "threshold": pthr, "precision": precision_score(py, pa),
                 "recall": recall_score(py, pa), "F1": f1_score(py, pa), "PR_AUC": average_precision_score(py, ps),
                 "ROC_AUC": roc_auc_score(py, ps), "Brier": np.nan, "accuracy": float(np.mean(pa == py)), "alert_rate": float(pa.mean())})
    summ = pd.DataFrame(rows)
    summ.round(4).to_csv(B.RESULTS / "cls_binary_summary.csv", index=False)
    (B.RESULTS / "cls_reference_model.json").write_text(json.dumps({"reference_model": ref, "chosen_by": "2019 validation PR-AUC",
                                                                   "val_PR_AUC": val_prauc.round(4).to_dict()}, indent=2))
    test = summ[summ.split == "test"]

    # 1. with vs without PCA
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    y = np.arange(len(B.ORDER))
    for ax, met in zip(axes, ["F1", "PR_AUC", "ROC_AUC"]):
        t = test[test.model.isin(B.ORDER)].pivot_table(index="model", columns="PCA", values=met).reindex(B.ORDER)
        ax.barh(y - 0.19, t["without PCA"], height=0.36, color=CAT[0], label="without PCA (80 features)")
        ax.barh(y + 0.19, t["with PCA"], height=0.36, color=CAT[1], label="with PCA (42 components)")
        pv = test[test.model == "Persistence"][met].iloc[0]
        ax.axvline(pv, color=TEXT, linestyle="--", linewidth=1.1)
        ax.text(pv, len(B.ORDER) - 0.3, f" persistence {pv:.3f}", fontsize=8, color=TEXT)
        lo = min(t.min().min(), pv)
        ax.set(xlim=(lo - 0.04, min(1.0, t.max().max() + 0.03)), title=f"Test {met.replace('_', '-')}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, B.ORDER)
    axes[0].invert_yaxis()
    axes[2].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    B.V.finish(fig, F / "cls_pca_comparison.png", "Direct 'Poor or worse' classifiers on the Jan-Jun 2020 test. F1 at the threshold chosen on 2019; PR-AUC and ROC-AUC are threshold-free.")

    # 2./3. PR and ROC curves (without PCA) + reference model with PCA
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for m in B.ORDER:
        yt, st = load(m, "test")
        pr, rc, _ = precision_recall_curve(yt, st)
        axes[0].plot(rc, pr, color=COL[m], linewidth=1.5, label=f"{m} ({average_precision_score(yt, st):.3f})")
        fpr, tpr, _ = roc_curve(yt, st)
        axes[1].plot(fpr, tpr, color=COL[m], linewidth=1.5, label=f"{m} ({roc_auc_score(yt, st):.3f})")
    yt, st = load(ref, "test", True)
    pr, rc, _ = precision_recall_curve(yt, st)
    axes[0].plot(rc, pr, color=COL[ref], linewidth=1.3, linestyle=":", label=f"{ref} + PCA ({average_precision_score(yt, st):.3f})")
    pr, rc, _ = precision_recall_curve(py, ps)
    axes[0].plot(rc, pr, color=TEXT, linewidth=1.3, linestyle="--", label=f"Persistence ({average_precision_score(py, ps):.3f})")
    fpr, tpr, _ = roc_curve(py, ps)
    axes[1].plot(fpr, tpr, color=TEXT, linewidth=1.3, linestyle="--", label=f"Persistence ({roc_auc_score(py, ps):.3f})")
    axes[1].plot([0, 1], [0, 1], color=TEXT2, linewidth=0.8, linestyle=":")
    axes[0].axhline(yt.mean(), color=TEXT2, linewidth=0.8, linestyle=":")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test); legend = PR-AUC", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate (recall)", title="ROC (test); legend = ROC-AUC", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    B.V.finish(fig, F / "cls_pr_roc.png", f"Dotted line in the PR panel: prevalence of 'Poor or worse' in the test ({yt.mean():.1%}), the precision of a random alert.")

    # 4. confusion matrices: all seven (without PCA) + reference with PCA + persistence
    panels = [(m, False) for m in B.ORDER] + [(ref, True)]
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.6))
    for ax, (m, pca) in zip(axes.flat, panels + [("Persistence", None)]):
        if m == "Persistence":
            yy, aa = py, pa
        else:
            yy, ss = load(m, "test", pca)
            aa = ss >= thr[(m, pca)]
        cm = confusion_matrix(yy, aa, normalize="true")
        n = confusion_matrix(yy, aa)
        ax.imshow(cm, cmap=B.V.SEQ, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.0%}\n({n[i, j]:,})", ha="center", va="center", fontsize=8.5, color="white" if cm[i, j] > 0.6 else TEXT)
        ax.set_xticks([0, 1], ["no alert", "alert"], fontsize=8)
        ax.set_yticks([0, 1], ["not Poor", "Poor+"], fontsize=8)
        ax.grid(False)
        ax.set_title(f"{m}{' + PCA' if pca else ''}", fontsize=9.5)
    axes.flat[-1].axis("off")
    fig.suptitle("Confusion matrices on the 2020 test (row-normalised; counts in brackets)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    B.V.finish(fig, F / "cls_confusion.png")

    # 5. threshold trade-off for the reference model (2019)
    yv, sv = load(ref, "val")
    ts = np.arange(0.05, 0.95, 0.01)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for name, f_, c in [("precision", precision_score, CAT[0]), ("recall", recall_score, CAT[1]), ("F1", f1_score, TEXT)]:
        ax.plot(ts, [f_(yv, sv >= t, zero_division=0) for t in ts], color=c, label=name, linewidth=2 if name == "F1" else 1.6)
    ax.axvline(thr[(ref, False)], color=TEXT2, linestyle="--", linewidth=1)
    ax.text(thr[(ref, False)], 0.05, f" chosen {thr[(ref, False)]:.2f}", fontsize=8.5, color=TEXT2)
    ax.set(xlabel="Alert when P(Poor or worse) ≥ threshold", ylabel="score on 2019", ylim=(0, 1.02), title=f"Choosing the alert threshold ({ref}, validation 2019)")
    ax.legend(loc="center right")
    B.V.finish(fig, F / "cls_threshold.png", "A lower threshold catches more Poor hours (recall) at the cost of more false alarms (precision). The F1-optimal point is below 0.5 because Poor hours are the minority class.")

    # 6. calibration
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.plot([0, 1], [0, 1], color=TEXT2, linestyle=":", linewidth=1)
    for m in B.ORDER:
        yt, st = load(m, "test")
        fr, mp = calibration_curve(yt, st, n_bins=10, strategy="quantile")
        ax.plot(mp, fr, marker="o", markersize=3, color=COL[m], linewidth=1.4, label=f"{m} (Brier {brier_score_loss(yt, st):.3f})")
    ax.set(xlabel="Predicted P(Poor or worse)", ylabel="Observed share of Poor-or-worse hours", title="Calibration on the 2020 test", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7.5, loc="upper left")
    B.V.finish(fig, F / "cls_calibration.png", "Close to the diagonal = trustworthy probabilities. Most models are well calibrated, slightly over-confident above ~0.3 (2020 was cleaner than training). AdaBoost is badly calibrated: it gives 10-35% where almost no hours are Poor.")

    # 7. recall by true band / false alarms by true band
    bands = B.CATEGORY_NAMES
    fig, ax = plt.subplots(figsize=(10, 4.2))
    xb = np.arange(len(bands))
    w = 0.8 / (len(B.ORDER) + 1)
    for i, m in enumerate(B.ORDER + ["Persistence"]):
        if m == "Persistence":
            tv, aa = pt[B.TARGET].to_numpy(), pa
        else:
            p = pd.read_parquet(B.PRED / f"{m}_raw_test.parquet")
            tv, aa = p[B.TARGET].to_numpy(), p.prob_poor.to_numpy() >= thr[(m, False)]
        c = B.category_of(tv)
        share = [aa[c == k].mean() for k in range(len(bands))]
        ax.bar(xb + (i - 3.5) * w, share, width=w, color=COL[m], label=m)
    ax.axvline(2.5, color=TEXT, linewidth=1)
    ax.set_xticks(xb, bands)
    ax.set(ylabel="Share of hours with an alert", ylim=(0, 1), title="Alert rate by the true CPCB category (2020 test)")
    ax.legend(ncols=4, fontsize=7.5, loc="upper left")
    B.V.finish(fig, F / "cls_alert_by_band.png", "Left of the line: false alarms (should be low). Right: hits (should be high). Misses concentrate just above the 90 µg/m³ boundary (Poor); Very Poor and Severe hours are almost always caught. False alarms come mostly from Moderate hours.")
    print(test.round(3).to_string(index=False))
    print("reference model:", ref)


if __name__ == "__main__":
    main()
