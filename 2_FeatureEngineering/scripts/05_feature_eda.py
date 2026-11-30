"""Step 5 (stage 2): EDA of the engineered features for the classification task (training rows only).

1. class separation: distribution of key features for 'Poor or worse' vs other hours
2. single-feature ROC-AUC for 'Poor or worse' (how well each feature alone separates the classes)
3. correlation structure of the 80 selected features, grouped by family
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import features as FE
import viz as V
from viz import CAT, TEXT, TEXT2

FAMILY = {"pollutant_now": "Pollutant history", "pollutant_lag": "Pollutant history", "pollutant_rolling": "Pollutant history",
          "pollutant_trend": "Pollutant history", "neighbour": "Neighbour stations", "missingness": "Missingness",
          "meteorology": "Meteorology", "fire": "Fires", "calendar": "Calendar", "station": "Station location"}
FAM_COLOR = dict(zip(["Pollutant history", "Neighbour stations", "Meteorology", "Fires", "Calendar", "Missingness", "Station location"], CAT))
KEY = [("pm25_t0", "PM2.5 now (µg/m³)", True), ("pm25_roll168h_mean", "PM2.5, 7-day mean", True), ("city_pm25_t0", "Same-city PM2.5 now", True),
       ("met_blh", "Boundary-layer height (m)", True), ("met_ws", "Wind speed (m/s)", False), ("met_vent", "Ventilation index (m²/s)", True),
       ("met_t2m", "Temperature (°C)", False), ("met_rh", "Relative humidity (%)", False), ("met_precip_24h_sum", "Rain, last 24 h (mm)", True),
       ("fire_count_300km_24h", "Fires within 300 km (24 h)", True), ("latitude", "Latitude (°N)", False), ("month_cos", "Month (cosine)", False)]


def main():
    d = pd.read_csv(FE.RESULTS / "feature_dictionary.csv")
    sel = d[d.selected].copy()
    s = pd.read_parquet(FE.DATA / "features_sample.parquet", filters=[("split", "==", "train")])
    y = (s.target_pm25_t24 > 90).to_numpy()

    # 2. single-feature ROC-AUC on training rows (direction-free: max(AUC, 1-AUC))
    auc = []
    for f in sel.feature:
        a = roc_auc_score(y, s[f])
        auc.append({"feature": f, "family": FAMILY[sel.set_index("feature").group[f]], "roc_auc": a, "separation": max(a, 1 - a),
                    "direction": "higher in Poor" if a >= 0.5 else "lower in Poor"})
    auc = pd.DataFrame(auc).sort_values("separation", ascending=False)
    auc.round(4).to_csv(FE.RESULTS / "feature_class_separation.csv", index=False)

    # 1. distributions by class
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5))
    for ax, (f, lab, logx) in zip(axes.flat, KEY):
        v = s[f].to_numpy()
        lo, hi = np.nanquantile(v, [0.005, 0.995])
        if logx:
            v = np.log10(np.clip(v, max(lo, 0) + 1, None)) if lo <= 0 else np.log10(v)
            lo, hi = np.nanquantile(v, [0.005, 0.995])
        bins = np.linspace(lo, hi, 50)
        ax.hist(v[~y], bins=bins, density=True, color=CAT[0], alpha=0.55, label="not Poor")
        ax.hist(v[y], bins=bins, density=True, color=CAT[7], alpha=0.55, label="Poor or worse")
        a = auc.set_index("feature").roc_auc.get(f, np.nan)
        ax.set_title(f"{lab}{'  (log)' if logx else ''}", fontsize=9.5)
        ax.text(0.98, 0.92, f"AUC {a:.2f}", transform=ax.transAxes, ha="right", fontsize=8.5, color=TEXT)
        ax.set_yticks([])
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Class separation: training distributions of key features for 'Poor or worse' (t+24 h) vs other hours", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    V.finish(fig, FE.FIG / "feature_class_distributions.png", "AUC = single-feature ROC-AUC (0.5 = no separation; values below 0.5 mean lower values in Poor hours). "
             "Pollution history separates the classes strongly; weather and season shift the distributions; no single feature is sufficient.")

    # 2b. top-25 separation bar chart
    top = auc.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.barh(top.feature, top.separation, color=[FAM_COLOR[x] for x in top.family], height=0.7)
    ax.axvline(0.5, color=TEXT2, linewidth=0.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=FAM_COLOR[x], label=x) for x in FAM_COLOR if x in set(top.family)], loc="lower right", fontsize=8)
    ax.set(xlim=(0.5, 1.0), xlabel="Single-feature ROC-AUC for 'Poor or worse' (direction-free)", title="Which features separate the classes on their own?")
    ax.grid(axis="y", visible=False)
    V.finish(fig, FE.FIG / "feature_class_separation.png", "Training rows. A univariate screen only: the models combine features, and weaker features can add information the strong ones lack.")

    # 3. correlation of the 80 selected features, ordered by family
    order = sel.assign(family=sel.group.map(FAMILY)).sort_values(["family", "feature"])
    cols = order.feature.tolist()
    c = s[cols].sample(30_000, random_state=0).rank().corr()
    fig, ax = plt.subplots(figsize=(11.5, 10.5))
    im = ax.imshow(c.values, cmap=V.DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=5.5)
    ax.set_yticks(range(len(cols)), cols, fontsize=5.5)
    ax.grid(False)
    edges = order.family.ne(order.family.shift()).to_numpy().nonzero()[0]
    for e in edges[1:]:
        ax.axhline(e - 0.5, color=TEXT, linewidth=0.6)
        ax.axvline(e - 0.5, color=TEXT, linewidth=0.6)
    fig.colorbar(im, ax=ax, shrink=0.6).set_label("Spearman ρ (training rows)", color=TEXT2)
    ax.set_title("Correlation of the 80 selected features (blocks = feature families)")
    V.finish(fig, FE.FIG / "feature_correlation.png", "Pollution-history features form one strongly correlated block (hence the redundancy filter at |ρ| ≥ 0.98, and why PCA can compress them); weather and fire blocks are largely independent of it.")
    print(auc.head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
