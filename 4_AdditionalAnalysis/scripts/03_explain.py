"""Analysis F - which features drive the forecasts, and are the explanations physically sensible?

For all seven saved stage-3 regressors (no PCA), on 2019 validation rows:
  1. permutation importance, per feature and per feature FAMILY (a family is shuffled jointly, so
     correlated features cannot hide each other's importance)
  2. SHAP (TreeExplainer) for the six models it supports - AdaBoost is not supported by TreeExplainer
  3. partial dependence (model-agnostic) on the physical drivers, with an expected-sign check
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common4 as K
from common4 import B
from viz import CAT, TEXT, TEXT2

RNG = np.random.default_rng(7)
# expected direction of PM2.5 response from atmospheric physics (+ higher PM, - lower PM)
PHYSICS = {"met_ws": ("-", "wind disperses pollution"), "met_blh": ("-", "deeper mixing layer dilutes"),
           "met_vent": ("-", "ventilation = mixing height x wind"), "met_precip_24h_sum": ("-", "rain washes out particles"),
           "met_stagnation_hours_24h": ("+", "stagnant air accumulates pollution"), "fire_count_300km_24h": ("+", "biomass-burning smoke"),
           "met_t2m": ("-", "cold air = shallow inversions (winter)"), "met_rh": ("?", "hygroscopic growth vs. monsoon washout"),
           "pm25_t0": ("+", "persistence of the air mass")}
LABEL = {"met_ws": "Wind speed (m/s)", "met_blh": "Boundary-layer height (m)", "met_vent": "Ventilation index (m²/s)",
         "met_precip_24h_sum": "Rain, last 24 h (mm)", "met_stagnation_hours_24h": "Stagnant hours, last 24 h",
         "fire_count_300km_24h": "Fires within 300 km, 24 h", "met_t2m": "Temperature (°C)", "met_rh": "Relative humidity (%)",
         "pm25_t0": "PM2.5 now (µg/m³)"}


def main():
    K.FIG.mkdir(parents=True, exist_ok=True)
    X = B.features()
    va = pd.read_parquet(B.STAGE2 / "data" / "final_dataset.parquet", filters=[("split", "==", "val")])
    ev = va.sample(8000, random_state=1).reset_index(drop=True)
    y = ev[B.TARGET].to_numpy()
    fam = K.groups()
    models = {m: K.model(m)["reg"] for m in B.ORDER}

    # ---- 1. permutation importance (MAE increase), feature and family level
    feat_rows, fam_rows = [], []
    for m, est in models.items():
        base = np.mean(np.abs(np.maximum(est.predict(ev[X]), 0) - y))
        t0 = time.perf_counter()
        for f in X:
            inc = []
            for r in range(2):
                Z = ev[X].copy()
                Z[f] = RNG.permutation(Z[f].to_numpy())
                inc.append(np.mean(np.abs(np.maximum(est.predict(Z), 0) - y)) - base)
            feat_rows.append({"model": m, "feature": f, "importance": float(np.mean(inc))})
        for g, cols in fam.items():
            inc = []
            for r in range(3):
                Z = ev[X].copy()
                perm = RNG.permutation(len(Z))
                Z[cols] = Z[cols].to_numpy()[perm]          # shuffle the family jointly (keeps within-family structure)
                inc.append(np.mean(np.abs(np.maximum(est.predict(Z), 0) - y)) - base)
            fam_rows.append({"model": m, "family": g, "importance": float(np.mean(inc)), "base_mae": base})
        print(f"permutation {m}: {time.perf_counter() - t0:.0f}s", flush=True)
    fi = pd.DataFrame(feat_rows)
    fi["rank"] = fi.groupby("model").importance.rank(ascending=False)
    fi.to_csv(K.RESULTS / "permutation_importance.csv", index=False)
    fg = pd.DataFrame(fam_rows)
    fg.to_csv(K.RESULTS / "permutation_importance_family.csv", index=False)

    # ---- 2. SHAP for tree models
    import shap
    shap_rows, shap_store = [], {}
    sv_rows = ev.sample(600, random_state=2).reset_index(drop=True)
    for m, est in models.items():
        if m == "AdaBoost":
            continue
        n = 200 if m == "RandomForest" else 600
        Xs = sv_rows[X].iloc[:n]
        t0 = time.perf_counter()
        sv = shap.TreeExplainer(est).shap_values(Xs, check_additivity=False)
        sv = np.asarray(sv)
        shap_store[m] = (sv, Xs)
        for f, v in zip(X, np.abs(sv).mean(0)):
            shap_rows.append({"model": m, "feature": f, "mean_abs_shap": float(v)})
        print(f"shap {m}: {time.perf_counter() - t0:.0f}s", flush=True)
    sh = pd.DataFrame(shap_rows)
    sh.to_csv(K.RESULTS / "shap_importance.csv", index=False)

    # ---- 3. partial dependence + physics sign check
    pd_rows, sign_rows = [], []
    base_rows = ev.sample(1500, random_state=3).reset_index(drop=True)
    for f in PHYSICS:
        grid = np.unique(np.quantile(va[f], np.linspace(0.05, 0.95, 15)))
        for m, est in models.items():
            vals = []
            for g in grid:
                Z = base_rows[X].copy()
                Z[f] = g
                vals.append(float(np.mean(np.maximum(est.predict(Z), 0))))
            pd_rows += [{"feature": f, "model": m, "x": float(g), "pdp": v} for g, v in zip(grid, vals)]
            delta = vals[-1] - vals[0]
            exp = PHYSICS[f][0]
            ok = "n/a" if exp == "?" else ("yes" if (delta < 0) == (exp == "-") else "no")
            sign_rows.append({"feature": f, "model": m, "expected": exp, "pdp_change_p5_to_p95": delta, "consistent": ok})
    pdp = pd.DataFrame(pd_rows)
    pdp.to_csv(K.RESULTS / "partial_dependence.csv", index=False)
    signs = pd.DataFrame(sign_rows)
    signs.to_csv(K.RESULTS / "physics_check.csv", index=False)

    # ---- figures
    piv = fg.pivot_table(index="family", columns="model", values="importance")[B.ORDER]
    piv = piv.loc[piv.mean(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(piv.values, cmap=B.V.SEQ, aspect="auto", vmin=0)
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color="white" if v > piv.values.max() * 0.6 else TEXT)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("MAE increase when shuffled (µg/m³)", color=TEXT2)
    ax.set_title("Which feature families matter? (joint permutation, 2019)")
    B.V.finish(fig, K.FIG / "importance_families.png", "Each family is shuffled as a block, so correlated features cannot mask each other. Same ranking for every model family.")

    top = fi.groupby("feature").importance.mean().sort_values(ascending=False).head(15).index[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    yy = np.arange(len(top))
    for k, m in enumerate(B.ORDER):
        v = fi[fi.model == m].set_index("feature").importance.reindex(top)
        ax.scatter(v.values, yy, color=K.MODEL_COLOR[m], s=28, label=m, zorder=3, edgecolor="white", linewidth=0.8)
    ax.set_yticks(yy, top)
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set(xlabel="MAE increase when shuffled (µg/m³, symlog)", title="Top-15 single features: all models agree on the leaders")
    ax.legend(loc="lower right", fontsize=8)
    B.V.finish(fig, K.FIG / "importance_features.png", "Single-feature permutation understates groups of correlated features (e.g. the many PM2.5 lags) - see the family view.")

    feats = list(PHYSICS)
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, f in zip(axes.flat, feats):
        for m in B.ORDER:
            d = pdp[(pdp.feature == f) & (pdp.model == m)]
            ax.plot(d.x, d.pdp, color=K.MODEL_COLOR[m], linewidth=1.6, label=m)
        exp, why = PHYSICS[f]
        ax.set_title(f"{LABEL[f]}  (expected {exp})", fontsize=10)
        ax.text(0.02, 0.03, why, transform=ax.transAxes, fontsize=7.5, color=TEXT2)
        ax.set_ylabel("mean forecast (µg/m³)", fontsize=8)
    axes.flat[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Partial dependence: forecast PM2.5 as each driver varies (5th-95th percentile), all seven models",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    B.V.finish(fig, K.FIG / "partial_dependence.png", "Other inputs held at their observed values (1,500 random 2019 rows). Sign check in results/physics_check.csv.")

    import shap as _s
    sv, Xs = shap_store["LightGBM"]
    plt.figure()
    _s.summary_plot(sv, Xs, max_display=15, show=False, plot_size=(9, 6.5))
    plt.title("SHAP summary, LightGBM (2019 sample)", loc="left", fontweight="bold")
    plt.savefig(K.FIG / "shap_lightgbm.png", bbox_inches="tight", dpi=150)
    plt.close("all")

    summary = {"family_importance_mean": piv.mean(1).round(2).to_dict(),
               "physics_consistent_share": float((signs.consistent == "yes").sum() / (signs.consistent != "n/a").sum()),
               "physics_inconsistent": signs[signs.consistent == "no"][["feature", "model"]].values.tolist(),
               "shap_top5": {m: sh[sh.model == m].nlargest(5, "mean_abs_shap").feature.tolist() for m in sh.model.unique()}}
    (K.RESULTS / "explain_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(signs.pivot_table(index="feature", columns="model", values="pdp_change_p5_to_p95").round(1).to_string())


if __name__ == "__main__":
    main()
