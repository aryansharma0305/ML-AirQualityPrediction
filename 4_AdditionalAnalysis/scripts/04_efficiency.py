"""Analysis C (bonus) - training time, inference time and model size vs accuracy, for all seven families.

Batch timings and in-memory sizes come from the stage-3 benchmark (same machine, same 131,806 training rows).
Added here: single-forecast latency (what the UI pays per click) and compressed size on disk.
"""
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common4 as K
from common4 import B
from viz import TEXT, TEXT2


def main():
    K.FIG.mkdir(parents=True, exist_ok=True)
    eff = pd.read_csv(B.RESULTS / "efficiency.csv")
    bm = pd.read_csv(B.RESULTS / "benchmark_metrics.csv")
    acc = bm[(bm.split == "test") & (bm.subset == "all") & (bm.approach == "regression")].set_index(["model", "pca"]).MAE
    X = B.features()
    one = pd.read_parquet(B.STAGE2 / "data" / "final_dataset.parquet", filters=[("split", "==", "test")]).iloc[:200][X]
    rows = []
    for m in B.ORDER:
        est = K.model(m)["reg"]
        est.predict(one.iloc[:1])                                   # warm-up
        lat = []
        for i in range(60):
            t = time.perf_counter()
            est.predict(one.iloc[[i]])
            lat.append(time.perf_counter() - t)
        rows.append({"model": m, "single_forecast_ms": 1000 * float(np.median(lat)), "joblib_mb_on_disk": (B.MODELS / f"{m}.joblib").stat().st_size / 1e6})
    lat = pd.DataFrame(rows).set_index("model")
    reg = eff[eff.task == "reg"].copy()
    reg["test_MAE"] = [acc[(m, p)] for m, p in zip(reg.model, reg.pca)]
    t = reg[~reg.pca].set_index("model").join(lat)
    t["fit_s_with_pca"] = reg[reg.pca].set_index("model").fit_s
    t["MAE_with_pca"] = reg[reg.pca].set_index("model").test_MAE
    t = t.reindex(B.ORDER)
    # Pareto frontier on (fit time, MAE): no other model is both faster and more accurate
    t["pareto_fit_time_vs_MAE"] = [not ((t.fit_s < r.fit_s) & (t.test_MAE < r.test_MAE)).any() for r in t.itertuples()]
    cols = ["n_inputs", "fit_s", "fit_s_with_pca", "predict_ms_per_1k_rows", "single_forecast_ms", "size_mb", "joblib_mb_on_disk",
            "test_MAE", "MAE_with_pca", "pareto_fit_time_vs_MAE"]
    t[cols].round(3).to_csv(K.RESULTS / "efficiency_table.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, col, lab in [(axes[0], "fit_s", "Training time (s)"), (axes[1], "predict_ms_per_1k_rows", "Batch prediction (ms per 1,000 rows)"),
                         (axes[2], "size_mb", "Model size in memory (MB)")]:
        for m in B.ORDER:
            r = t.loc[m]
            ax.scatter(r[col], r.test_MAE, s=70, color=K.MODEL_COLOR[m], edgecolor="white", linewidth=1.2, zorder=3, label=m)
            if col == "fit_s":
                ax.annotate("", xy=(r.fit_s_with_pca, r.MAE_with_pca), xytext=(r.fit_s, r.test_MAE),
                            arrowprops=dict(arrowstyle="->", color=K.MODEL_COLOR[m], lw=0.9, alpha=0.7))
        ax.set_xscale("log")
        from matplotlib.ticker import NullFormatter, FuncFormatter
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set(xlabel=f"{lab}, log scale")
    front = t[t.pareto_fit_time_vs_MAE].sort_values("fit_s")
    axes[0].plot(front.fit_s, front.test_MAE, color=TEXT2, linestyle=":", linewidth=1, zorder=1)
    axes[0].set(ylabel="Test MAE (µg/m³)", title="Accuracy vs training cost")
    axes[1].set_title("… vs inference cost")
    axes[2].set_title("… vs model size")
    axes[2].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    B.V.finish(fig, K.FIG / "efficiency.png", "Arrows (left): effect of PCA - it shortens training for some models but always raises the error. "
               "Dotted line: Pareto frontier (no model is both faster to train and more accurate).")
    print(t[cols].round(2).to_string())


if __name__ == "__main__":
    main()
