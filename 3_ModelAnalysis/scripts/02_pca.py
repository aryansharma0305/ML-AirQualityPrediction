"""Step 2: PCA on the 80 engineered features, fitted on training rows only (PDF: report explained variance).

The same StandardScaler + PCA(95 %) is used inside every 'with PCA' model pipeline in step 4.
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import bench as B
from viz import CAT, TEXT, TEXT2


def main():
    B.FIG.mkdir(parents=True, exist_ok=True)
    X = B.features()
    tr, va, te = B.splits(B.load())
    Z = StandardScaler().fit_transform(tr[X])
    full = PCA(svd_solver="full", random_state=B.SEED).fit(Z)
    cum = np.cumsum(full.explained_variance_ratio_)
    k = {q: int(np.searchsorted(cum, q) + 1) for q in (0.80, 0.90, 0.95, 0.99)}
    load = pd.DataFrame(full.components_[:5].T, index=X, columns=[f"PC{i + 1}" for i in range(5)])
    top = {pc: load[pc].abs().sort_values(ascending=False).head(8).index.tolist() for pc in load}
    load.round(4).to_csv(B.RESULTS / "pca_loadings.csv")
    info = {"fit_rows": len(tr), "fit_split": "train (targets 2015-2018)", "n_features": len(X), "standardised": True,
            "components_for_variance": k, "n_components_used": k[0.95], "variance_used": float(cum[k[0.95] - 1]),
            "explained_variance_ratio_first_20": full.explained_variance_ratio_[:20].round(5).tolist(),
            "top_loadings": top}
    (B.RESULTS / "pca_summary.json").write_text(json.dumps(info, indent=2))

    fig, ax = plt.subplots(figsize=(9, 3.8))
    n = np.arange(1, len(cum) + 1)
    ax.bar(n, full.explained_variance_ratio_, color="#b6d5f8", width=0.8, label="Per component")
    ax.plot(n, cum, color=CAT[0], label="Cumulative")
    ax.axhline(0.95, color=TEXT2, linestyle="--", linewidth=1)
    ax.axvline(k[0.95], color=TEXT2, linestyle="--", linewidth=1)
    ax.annotate(f"95 % of variance with {k[0.95]} of {len(X)} components", (k[0.95], 0.95), xytext=(8, -18),
                textcoords="offset points", fontsize=9, color=TEXT)
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio", ylim=(0, 1.02), xlim=(0, len(X) + 1),
           title="PCA on the 80 standardised features (fitted on 2015-18)")
    ax.legend(loc="center right")
    B.V.finish(fig, B.FIG / "pca_variance.png", f"80 % / 90 % / 99 % of variance need {k[0.8]} / {k[0.9]} / {k[0.99]} components. "
               "Variance is not the same as predictive value: PC1 is dominated by the correlated PM history block.")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, pc, col in zip(axes, ["PC1", "PC2", "PC3"], CAT):
        s = load[pc].loc[top[pc]].iloc[::-1]
        ax.barh(s.index, s.values, color=[col if v > 0 else "#9c9c9c" for v in s.values], height=0.7)
        ax.axvline(0, color=TEXT2, linewidth=0.8)
        ax.set_title(f"{pc} ({full.explained_variance_ratio_[int(pc[2:]) - 1]:.1%} of variance)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    B.V.finish(fig, B.FIG / "pca_loadings.png", "Top-8 absolute loadings. PC1 = overall pollution level (PM history), PC2 = humidity / boundary layer, PC3 = dispersion (wind, stagnation).")
    print(json.dumps({k_: info[k_] for k_ in ("components_for_variance", "n_components_used", "variance_used")}, indent=2))
    print({pc: v[:4] for pc, v in top.items()})


if __name__ == "__main__":
    main()
