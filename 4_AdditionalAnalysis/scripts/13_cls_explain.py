"""Analysis F (classification) - what drives P(Poor or worse), and is it physically sensible? All seven families.

On 2019 validation rows, for the saved direct classifiers (no PCA):
  1. permutation importance as the DROP in PR-AUC, per feature and per feature family (family shuffled jointly)
  2. SHAP (TreeExplainer, log-odds) for the six models it supports (not AdaBoost)
  3. partial dependence of P(Poor or worse) on physical drivers + expected-sign check
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

import common4 as K
from common4 import B
from viz import TEXT, TEXT2

OUT, FIG = K.RESULTS / "classification", K.FIG / "classification"
RNG = np.random.default_rng(11)
PHYSICS = {"met_ws": ("-", "wind disperses pollution"), "met_blh": ("-", "deeper mixing layer dilutes"),
           "met_vent": ("-", "ventilation = mixing height x wind"), "met_precip_24h_sum": ("-", "rain washes out particles"),
           "met_stagnation_hours_24h": ("+", "stagnant air accumulates pollution"), "fire_count_300km_24h": ("+", "biomass-burning smoke"),
           "met_t2m": ("-", "cold air = shallow inversions"), "met_rh": ("?", "hygroscopic growth vs washout"), "pm25_t0": ("+", "persistence")}
LABEL = {"met_ws": "Wind speed (m/s)", "met_blh": "Boundary-layer height (m)", "met_vent": "Ventilation index (m²/s)",
         "met_precip_24h_sum": "Rain, last 24 h (mm)", "met_stagnation_hours_24h": "Stagnant hours, last 24 h",
         "fire_count_300km_24h": "Fires within 300 km, 24 h", "met_t2m": "Temperature (°C)", "met_rh": "Relative humidity (%)", "pm25_t0": "PM2.5 now (µg/m³)"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    X = B.features()
    va = pd.read_parquet(B.STAGE2 / "data" / "final_dataset.parquet", filters=[("split", "==", "val")])
    ev = va.sample(8000, random_state=1).reset_index(drop=True)
    y = ev[B.TARGET].to_numpy() > B.POOR
    fam = K.groups()
    models = {m: K.model(m)["cls"] for m in B.ORDER}
    P = lambda est, Z: est.predict_proba(Z)[:, 1]

    feat_rows, fam_rows = [], []
    for m, est in models.items():
        t0 = time.perf_counter()
        base = average_precision_score(y, P(est, ev[X]))
        for f in X:
            dec = []
            for _ in range(2):
                Z = ev[X].copy()
                Z[f] = RNG.permutation(Z[f].to_numpy())
                dec.append(base - average_precision_score(y, P(est, Z)))
            feat_rows.append({"model": m, "feature": f, "importance": float(np.mean(dec))})
        for g, cols in fam.items():
            dec = []
            for _ in range(3):
                Z = ev[X].copy()
                Z[cols] = Z[cols].to_numpy()[RNG.permutation(len(Z))]
                dec.append(base - average_precision_score(y, P(est, Z)))
            fam_rows.append({"model": m, "family": g, "importance": float(np.mean(dec)), "base_PR_AUC": base})
        print(f"permutation {m}: {time.perf_counter() - t0:.0f}s", flush=True)
    fi, fg = pd.DataFrame(feat_rows), pd.DataFrame(fam_rows)
    fi.to_csv(OUT / "permutation_importance_cls.csv", index=False)
    fg.to_csv(OUT / "permutation_importance_family_cls.csv", index=False)

    import shap
    sh_rows, store = [], {}
    rows = ev.sample(600, random_state=2).reset_index(drop=True)
    for m, est in models.items():
        if m == "AdaBoost":
            continue
        Xs = rows[X].iloc[: 200 if m == "RandomForest" else 600]
        sv = shap.TreeExplainer(est).shap_values(Xs, check_additivity=False)
        sv = np.asarray(sv)
        if sv.ndim == 3:                                   # (n, features, classes) or (classes, n, features)
            sv = sv[..., 1] if sv.shape[-1] == 2 else sv[1]
        elif isinstance(sv, list):
            sv = np.asarray(sv[1])
        store[m] = (sv, Xs)
        sh_rows += [{"model": m, "feature": f, "mean_abs_shap": float(v)} for f, v in zip(X, np.abs(sv).mean(0))]
    sh = pd.DataFrame(sh_rows)
    sh.to_csv(OUT / "shap_importance_cls.csv", index=False)

    pd_rows, sign = [], []
    base_rows = ev.sample(1500, random_state=3).reset_index(drop=True)
    for f in PHYSICS:
        grid = np.unique(np.quantile(va[f], np.linspace(0.05, 0.95, 15)))
        for m, est in models.items():
            vals = []
            for g in grid:
                Z = base_rows[X].copy()
                Z[f] = g
                vals.append(float(P(est, Z).mean()))
            pd_rows += [{"feature": f, "model": m, "x": float(g), "p_poor": v} for g, v in zip(grid, vals)]
            delta, exp = vals[-1] - vals[0], PHYSICS[f][0]
            sign.append({"feature": f, "model": m, "expected": exp, "change_p5_to_p95": delta,
                         "consistent": "n/a" if exp == "?" else ("yes" if (delta < 0) == (exp == "-") else "no")})
    pdp, sign = pd.DataFrame(pd_rows), pd.DataFrame(sign)
    pdp.to_csv(OUT / "partial_dependence_cls.csv", index=False)
    sign.to_csv(OUT / "physics_check_cls.csv", index=False)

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
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5, color="white" if v > piv.values.max() * 0.6 else TEXT)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("drop in PR-AUC when shuffled", color=TEXT2)
    ax.set_title("Which feature families drive the 'Poor or worse' classifiers? (2019)")
    B.V.finish(fig, FIG / "cls_importance_families.png", "Each family is shuffled as a block. Same ranking for every model family; the boosted models use weather, calendar and location more.")

    feats = list(PHYSICS)
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, f in zip(axes.flat, feats):
        for m in B.ORDER:
            d = pdp[(pdp.feature == f) & (pdp.model == m)]
            ax.plot(d.x, d.p_poor, color=K.MODEL_COLOR[m], linewidth=1.6, label=m)
        exp, why = PHYSICS[f]
        ax.set_title(f"{LABEL[f]}  (expected {exp})", fontsize=10)
        ax.text(0.02, 0.03, why, transform=ax.transAxes, fontsize=7.5, color=TEXT2)
        ax.set_ylabel("mean P(Poor or worse)", fontsize=8)
    axes.flat[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Partial dependence of P(Poor or worse) on each driver (5th-95th percentile), all seven classifiers", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    B.V.finish(fig, FIG / "cls_partial_dependence.png", "Other inputs held at observed values (1,500 random 2019 rows). Sign check in results/classification/physics_check_cls.csv.")

    import shap as _s
    sv, Xs = store["LightGBM"]
    plt.figure()
    _s.summary_plot(sv, Xs, max_display=15, show=False, plot_size=(9, 6.5))
    plt.title("SHAP summary, LightGBM classifier (log-odds of Poor or worse, 2019 sample)", loc="left", fontweight="bold", fontsize=10)
    plt.savefig(FIG / "cls_shap_lightgbm.png", bbox_inches="tight", dpi=150)
    plt.close("all")

    valid = sign.consistent.isin(["yes", "no"])
    summary = {"family_importance_mean": piv.mean(1).round(4).to_dict(),
               "physics_consistent_share": float((sign.consistent == "yes").sum() / valid.sum()),
               "physics_inconsistent": sign[sign.consistent == "no"][["feature", "model"]].values.tolist(),
               "shap_top5": {m: sh[sh.model == m].nlargest(5, "mean_abs_shap").feature.tolist() for m in sh.model.unique()},
               "perm_top5": {m: fi[fi.model == m].nlargest(5, "importance").feature.tolist() for m in B.ORDER}}
    (OUT / "explain_summary_cls.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("family_importance_mean", "physics_consistent_share", "physics_inconsistent")}, indent=2))
    print(sign.pivot_table(index="feature", columns="model", values="change_p5_to_p95").round(3).to_string())


if __name__ == "__main__":
    main()
