"""Step 6: comparison figures and the summary tables used by the notebook."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

import bench as B
from viz import CAT, TEXT, TEXT2

F = B.FIG


def main():
    F.mkdir(parents=True, exist_ok=True)
    bm = pd.read_csv(B.RESULTS / "benchmark_metrics.csv")
    bl = pd.read_csv(B.RESULTS / "baseline_metrics.csv")
    eff = pd.read_csv(B.RESULTS / "efficiency.csv")
    allrows = pd.concat([bl, bm], ignore_index=True)
    order = [m for m in B.ORDER if m in set(bm.model)]
    sel = lambda d, split, approach="regression", subset="all": d[(d.split == split) & (d.approach == approach) & (d.subset == subset)]

    # ---- summary tables
    reg = sel(allrows, "test")
    reg_tab = reg.assign(PCA=np.where(reg.pca, "with PCA", "without PCA"))[
        ["model", "PCA", "n_inputs", "MAE", "RMSE", "R2", "MAE_top5pct", "MAE_top1pct", "bias"]]
    reg_tab.round(3).to_csv(B.RESULTS / "summary_regression_test.csv", index=False)
    cls = allrows[(allrows.split == "test") & (allrows.subset == "all") & (~allrows.pca)]
    cls_tab = cls[["model", "approach", "threshold", "precision", "recall", "F1", "F1_default_threshold", "PR_AUC",
                   "recall_very_poor", "recall_severe", "alert_rate"]].copy()
    cls_tab["approach"] = cls_tab.approach.replace({"regression": "derived from forecast"})
    cls_tab.round(3).to_csv(B.RESULTS / "summary_classification_test.csv", index=False)

    # ---- 1. regression comparison
    persist = sel(bl, "test").set_index("model").MAE
    t = sel(bm, "test").pivot_table(index="model", columns="pca", values="MAE").reindex(order)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    y = np.arange(len(order))
    ax.barh(y - 0.19, t[False], height=0.36, color=CAT[0], label="without PCA (80 features)")
    ax.barh(y + 0.19, t[True], height=0.36, color=CAT[1], label="with PCA (42 components)")
    for i, (a, b) in enumerate(zip(t[False], t[True])):
        ax.text(a + 0.2, i - 0.19, f"{a:.2f}", va="center", fontsize=8, color=TEXT)
        ax.text(b + 0.2, i + 0.19, f"{b:.2f}", va="center", fontsize=8, color=TEXT)
    ax.axvline(persist["Persistence"], color=TEXT, linestyle="--", linewidth=1.2)
    ax.text(persist["Persistence"], len(order) - 0.35, f" persistence {persist['Persistence']:.2f}", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set(xlabel="Test MAE, Jan-Jun 2020 (µg/m³) - lower is better", xlim=(15, max(t.max()) + 3),
           title="Regression: 6 of 7 models beat persistence without PCA; PCA always hurts")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    B.V.finish(fig, F / "model_comparison_mae.png", f"Seasonal-median baseline: {persist['Seasonal median']:.1f} µg/m³ (off the chart). Same 61,900 test rows for every model.")

    # ---- 2. derived vs direct classification
    c = cls[cls.model.isin(order)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, metric in zip(axes, ["F1", "PR_AUC"]):
        p = c.pivot_table(index="model", columns="approach", values=metric).reindex(order)
        ax.barh(y - 0.19, p["regression"], height=0.36, color=CAT[0], label="derived: forecast ≥ threshold")
        ax.barh(y + 0.19, p["direct classifier"], height=0.36, color=CAT[2], label="direct classifier")
        pv = cls[(cls.model == "Persistence") & (cls.approach == "regression")][metric].iloc[0]
        ax.axvline(pv, color=TEXT, linestyle="--", linewidth=1.2)
        ax.text(pv, len(order) - 0.35, f" persistence {pv:.3f}", fontsize=8.5, color=TEXT)
        lo = min(p.min().min(), pv)
        ax.set(xlim=(lo - 0.05, min(1, p.max().max() + 0.04)), title=f"Poor alerts on test: {metric.replace('_', '-')}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, order)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    B.V.finish(fig, F / "classification_derived_vs_direct.png", "No PCA. Thresholds were chosen for best F1 on 2019 and applied unchanged to 2020.")

    # ---- 3. precision-recall curves for the best regressor family
    best = sel(bm, "val").query("~pca").sort_values("MAE").model.iloc[0]
    p = pd.read_parquet(B.PRED / f"{best}_raw_test.parquet")
    q = pd.read_parquet(B.PRED / "Persistence_test.parquet")
    lab = p[B.TARGET] > B.POOR
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for col, (score, name) in zip(CAT, [(p.pred, f"{best} forecast (derived)"), (p.prob_poor, f"{best} direct classifier"), (q.pred, "Persistence")]):
        pr, rc, _ = precision_recall_curve(lab, score)
        ax.plot(rc, pr, color=col, label=name, linewidth=2)
    ax.axhline(lab.mean(), color=TEXT2, linestyle=":", linewidth=1)
    ax.text(0.02, lab.mean() + 0.01, f"prevalence {lab.mean():.1%}", fontsize=8, color=TEXT2)
    ax.set(xlabel="Recall (share of Poor hours warned)", ylabel="Precision (share of warnings that were right)", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall on the 2020 test")
    ax.legend(loc="lower left")
    B.V.finish(fig, F / "pr_curves.png")

    # ---- 4. breakdown by subset: skill vs persistence
    sub = allrows[(allrows.split == "test") & (allrows.approach == "regression") & (~allrows.pca)]
    pv = sub.pivot_table(index="model", columns="subset", values="MAE")
    cols = ["all", "known stations", "new stations", "pre-lockdown", "lockdown", "unlock"]
    skill = (1 - pv.div(pv.loc["Persistence"], axis=1)).reindex(order)[cols]
    skill.round(4).to_csv(B.RESULTS / "skill_by_subset_test.csv")
    pv.reindex(["Persistence", "Seasonal median", *order])[cols].round(2).to_csv(B.RESULTS / "mae_by_subset_test.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    im = ax.imshow(skill.values, cmap=B.V.DIV.reversed(), vmin=-0.25, vmax=0.25, aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{c}\n(n={int(sub[(sub.subset == c)].n.iloc[0]):,})" for c in cols], fontsize=8.5)
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    for i in range(skill.shape[0]):
        for j in range(skill.shape[1]):
            ax.text(j, i, f"{skill.iloc[i, j]:+.0%}", ha="center", va="center", fontsize=8.5, color=TEXT)
    fig.colorbar(im, ax=ax, shrink=0.8, format=PercentFormatter(1)).set_label("MAE improvement over persistence", color=TEXT2)
    ax.set_title("Where models beat persistence on the 2020 test (no PCA)")
    B.V.finish(fig, F / "skill_by_subset.png", "Blue = better than persistence on the same rows. Lockdown months are clean and stable, so persistence is hard to beat there.")

    # ---- 5. scenarios
    sc_path = B.RESULTS / "scenario_metrics.csv"
    if sc_path.exists():
        sc = pd.read_csv(sc_path)
        folds = ["WF-2018", "WF-2019"] + sorted(f for f in sc.fold.unique() if f.startswith("City"))
        s = sc[sc.model != "Persistence"].pivot_table(index="model", columns="fold", values="skill_vs_persistence").reindex(order)[folds]
        fig, ax = plt.subplots(figsize=(10, 4.3))
        im = ax.imshow(s.values, cmap=B.V.DIV.reversed(), vmin=-0.3, vmax=0.3, aspect="auto")
        lab_ = {r.fold: r.eval_cities for r in sc[sc.model == "Persistence"].itertuples()}
        short = lambda f: f if not f.startswith("City") else (f"{f}\n{lab_[f]}" if "," not in lab_[f] else f"{f}\n({lab_[f].count(',') + 1} cities)")
        ax.set_xticks(range(len(folds)), [short(f) for f in folds], fontsize=8)
        ax.set_yticks(range(len(order)), order)
        ax.grid(False)
        for i in range(s.shape[0]):
            for j in range(s.shape[1]):
                ax.text(j, i, f"{s.iloc[i, j]:+.0%}", ha="center", va="center", fontsize=8.5, color=TEXT)
        fig.colorbar(im, ax=ax, shrink=0.8, format=PercentFormatter(1)).set_label("MAE improvement over persistence", color=TEXT2)
        ax.set_title("Walk-forward years and unseen cities")
        B.V.finish(fig, F / "scenario_skill.png", "WF = walk-forward (fit on earlier years). City folds: fitted without any station of those cities, evaluated on 2019.")

    # ---- 6. accuracy vs cost
    e = eff[(eff.task == "reg") & (~eff.pca)].set_index("model").reindex(order)
    m = t[False]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, name in enumerate(order):
        ax.scatter(e.fit_s[name], m[name], s=40 + 4 * np.sqrt(e.size_mb[name]) * 10, color=CAT[i % 8], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{name}\n{e.size_mb[name]:.1f} MB", (e.fit_s[name], m[name]), xytext=(9, -4), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set(xlabel="Training time on 131,806 rows (s, log scale)", ylabel="Test MAE (µg/m³)",
           title="Accuracy vs training cost (regressors, no PCA)")
    B.V.finish(fig, F / "accuracy_vs_cost.png", "Marker area grows with model size on disk. Full timings, prediction latency and sizes: results/efficiency.csv.")
    print(reg_tab.round(2).to_string(index=False))
    print(cls_tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
