"""Step 9: figures for the six-class CPCB category classifiers (07_multiclass.py), with and without PCA.

Reads results/multiclass_metrics.csv, multiclass_per_class.csv and the saved category predictions
(data/predictions/<Model>_<raw|pca>_test_cat.parquet). The reference model is the one with the best 2019 validation
macro-F1 (never chosen on test).
Writes figures/multi_pca_comparison.png, multi_per_class_recall.png, multi_confusion.png.
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import bench as B
from viz import CAT, TEXT

F = B.FIG
NAMES = B.CATEGORY_NAMES
SHORT = ["Good", "Satisf.", "Moder.", "Poor", "V. Poor", "Severe"]
COL = dict(zip(B.ORDER, CAT)) | {"Persistence": TEXT}


def main():
    m = pd.read_csv(B.RESULTS / "multiclass_metrics.csv")
    pc = pd.read_csv(B.RESULTS / "multiclass_per_class.csv")
    t = m[(m.split == "test") & (m.subset == "all")]
    v = m[(m.split == "val") & (m.subset == "all") & ~m.pca & m.model.isin(B.ORDER)].set_index("model").macro_F1
    ref = v.idxmax()
    (B.RESULTS / "multiclass_reference_model.json").write_text(json.dumps(
        {"reference_model": ref, "chosen_by": "2019 validation macro-F1", "val_macro_F1": v.round(4).to_dict()}, indent=2))

    # 1. with vs without PCA
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    y = np.arange(len(B.ORDER))
    for ax, met, title in zip(axes, ["accuracy", "macro_F1", "kappa_quadratic"], ["accuracy", "macro-F1", "quadratic-weighted kappa"]):
        tt = t[t.model.isin(B.ORDER)].pivot_table(index="model", columns="pca", values=met).reindex(B.ORDER)
        ax.barh(y - 0.19, tt[False], height=0.36, color=CAT[0], label="without PCA (80 features)")
        ax.barh(y + 0.19, tt[True], height=0.36, color=CAT[1], label="with PCA (42 components)")
        pv = t[t.model == "Persistence"][met].iloc[0]
        ax.axvline(pv, color=TEXT, linestyle="--", linewidth=1.1)
        ax.text(pv, len(B.ORDER) - 0.3, f" persistence {pv:.3f}", fontsize=8, color=TEXT)
        lo = min(tt.min().min(), pv)
        ax.set(xlim=(lo - 0.05, min(1.0, max(tt.max().max(), pv) + 0.04)), title=f"Test {title}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, B.ORDER)
    axes[0].invert_yaxis()
    axes[2].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    B.V.finish(fig, F / "multi_pca_comparison.png", "Six-class CPCB category classifiers on the Jan-Jun 2020 test. Dashed line: persistence (tomorrow's category = today's).")

    # 2. recall per class (without PCA)
    r = pc[(pc.split == "test") & ~pc.pca].pivot_table(index="model", columns="category", values="recall")[NAMES]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    models = B.ORDER + ["Persistence"]
    w = 0.85 / len(models)
    for i, mm in enumerate(models):
        if mm in r.index:
            ax.bar(np.arange(len(NAMES)) + (i - len(models) / 2 + 0.5) * w, r.loc[mm], width=w, color=COL[mm], label=mm)
    ax.set_xticks(range(len(NAMES)), NAMES)
    ax.set(ylabel="Recall (share of hours of that class predicted correctly)", ylim=(0, 1), title="Recall per CPCB category (2020 test, without PCA)")
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    B.V.finish(fig, F / "multi_per_class_recall.png", "The narrow Poor band (90-120 µg/m³) is the hardest class for every model; Good and Very Poor are the easiest.")

    # 3. confusion matrices: reference without / with PCA, persistence
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (name, pca) in zip(axes, [(ref, False), (ref, True), ("Persistence", None)]):
        f = B.PRED / (f"Persistence_test_cat.parquet" if name == "Persistence" else f"{name}_{'pca' if pca else 'raw'}_test_cat.parquet")
        p = pd.read_parquet(f)
        cm = confusion_matrix(p.true_cat, p.pred_cat, labels=range(6), normalize="true")
        ax.imshow(cm, cmap=B.V.SEQ, vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(6), SHORT, fontsize=8, rotation=30)
        ax.set_yticks(range(6), SHORT, fontsize=8)
        ax.set(xlabel="predicted", ylabel="observed")
        ax.grid(False)
        acc = float(np.mean(p.true_cat == p.pred_cat))
        ax.set_title(f"{name}{' + PCA' if pca else ''} (accuracy {acc:.1%})", fontsize=10)
    fig.tight_layout()
    B.V.finish(fig, F / "multi_confusion.png", "Row-normalised: each row shows where the hours of one observed category were predicted. Mistakes are almost always one category away.")
    print("reference model:", ref)


if __name__ == "__main__":
    main()
