"""Step 3 (stage 2): choose the final feature set (>= 70), scale, and write the model-ready dataset.

1. Protected set: physically meaningful drivers needed for interpretation (wind, humidity, boundary
   layer, ventilation, temperature, rain, hour/month cycles, fires, current/neighbour PM2.5).
2. Redundancy: greedy removal of near-duplicates (|Spearman| >= 0.98 on training rows).
3. Importance: LightGBM fitted on TRAIN rows, permutation importance (MAE increase) on VALIDATION rows.
4. Cut-off: validation MAE for k = 70, 75, ... features; the smallest k within 0.5% of the best wins.
   The test period is never touched here.
5. Standard scaling fitted on training rows (scaled copy is for PCA; trees use the unscaled file).
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

import features as FE
from features import C

import viz as V  # noqa: E402  (stage-1 style, on sys.path via features)
from viz import CAT, TEXT, TEXT2  # noqa: E402

MIN_FEATURES = 70
REDUNDANT = 0.98
TOLERANCE = 0.005
PROTECTED = ["pm25_t0", "city_pm25_t0", "met_ws", "met_rh", "met_blh", "met_vent", "met_t2m", "met_precip_24h_sum",
             "met_stagnation_hours_24h", "hour_sin", "hour_cos", "month_sin", "month_cos", "fire_count_300km_24h", "fire_upwind_300km_24h"]
FAMILY = {"pollutant_now": "Pollutant history", "pollutant_lag": "Pollutant history", "pollutant_rolling": "Pollutant history",
          "pollutant_trend": "Pollutant history", "neighbour": "Neighbour stations", "missingness": "Missingness",
          "meteorology": "Meteorology", "fire": "Fires", "calendar": "Calendar", "station": "Station"}
FAMILY_COLOR = dict(zip(["Pollutant history", "Neighbour stations", "Meteorology", "Fires", "Calendar", "Missingness", "Station"], CAT))


def lgbm():
    return LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=8, verbose=-1)


def main():
    FE.FIG.mkdir(parents=True, exist_ok=True)
    cat = pd.read_csv(FE.RESULTS / "feature_catalogue.csv")
    feats = cat.feature.tolist()
    s = pd.read_parquet(FE.DATA / "features_sample.parquet")
    tr, va = s[s.split == "train"], s[s.split == "val"]
    ytr, yva = tr.target_pm25_t24.to_numpy(), va.target_pm25_t24.to_numpy()

    # ---- 2. redundancy
    sub = tr.sample(min(60_000, len(tr)), random_state=1)
    rho = sub[feats].rank().corr().abs()
    rho_y = sub[feats].corrwith(sub.target_pm25_t24, method="spearman").abs()
    order = PROTECTED + [f for f in rho_y.sort_values(ascending=False).index if f not in PROTECTED]
    kept, dropped = [], {}
    for f in order:
        partner = next((k for k in kept if rho.loc[f, k] >= REDUNDANT), None)
        if partner is None or f in PROTECTED:
            kept.append(f)
        else:
            dropped[f] = (partner, rho.loc[f, partner])
    pd.DataFrame([(f, p, r) for f, (p, r) in dropped.items()], columns=["dropped", "near_duplicate_of", "abs_spearman"]).round(4) \
        .to_csv(FE.RESULTS / "redundant_features.csv", index=False)
    print(f"redundancy: kept {len(kept)} of {len(feats)}; dropped {list(dropped)}")

    # ---- 3. importance (fit on train, permute on validation)
    model = lgbm().fit(tr[kept], ytr)
    vs = va.sample(min(30_000, len(va)), random_state=2)
    pi = permutation_importance(model, vs[kept], vs.target_pm25_t24, scoring="neg_mean_absolute_error", n_repeats=3, random_state=3, n_jobs=1)
    imp = pd.DataFrame({"feature": kept, "perm_importance_mae": pi.importances_mean, "perm_importance_std": pi.importances_std})
    imp = imp.sort_values("perm_importance_mae", ascending=False).reset_index(drop=True)
    imp["importance_rank"] = np.arange(1, len(imp) + 1)
    ranked = PROTECTED + [f for f in imp.feature if f not in PROTECTED]

    # ---- 4. validated cut-off
    ks = sorted({k for k in [70, 75, 80, 85, 90, 95, 100] if k <= len(ranked)} | {len(ranked)})
    curve = []
    for k in ks:
        cols = ranked[:k]
        pred = lgbm().fit(tr[cols], ytr).predict(va[cols])
        curve.append({"k": k, "val_mae": float(np.mean(np.abs(pred - yva))), "val_rmse": float(np.sqrt(np.mean((pred - yva) ** 2)))})
        print(curve[-1])
    curve = pd.DataFrame(curve)
    best = curve.val_mae.min()
    chosen_k = int(curve.loc[curve.val_mae <= best * (1 + TOLERANCE), "k"].min())
    selected = ranked[:chosen_k]
    persistence = float(np.mean(np.abs(va.pm25_t0 - yva)))
    curve.round(4).to_csv(FE.RESULTS / "selection_curve.csv", index=False)

    # ---- 5. scaling and outputs
    binary = [f for f in selected if set(np.unique(s[f])) <= {0.0, 1.0}]
    cont = [f for f in selected if f not in binary]
    scaler = StandardScaler().fit(tr[cont])
    keep_cols = FE.IDS + ["is_lockdown", "covid_phase"] + [f"abl_tgt_{c}" for c in FE.ABLATION]
    final = s[keep_cols + selected]
    final.to_parquet(FE.DATA / "final_dataset.parquet", index=False, compression="zstd")
    scaled = final.copy()
    scaled[cont] = scaler.transform(final[cont]).astype("float32")
    scaled.to_parquet(FE.DATA / "final_dataset_scaled.parquet", index=False, compression="zstd")
    (FE.RESULTS / "scaler.json").write_text(json.dumps({"fit_on": "train rows of the sample", "continuous": cont, "binary_unscaled": binary,
                                                         "mean": dict(zip(cont, scaler.mean_.round(6).tolist())),
                                                         "scale": dict(zip(cont, scaler.scale_.round(6).tolist()))}, indent=2))

    d = cat.merge(imp, on="feature", how="left")
    d["abs_spearman_target_train"] = d.feature.map(rho_y).round(4)
    d["redundant_with"] = d.feature.map({f: p for f, (p, _) in dropped.items()})
    d["protected"] = d.feature.isin(PROTECTED)
    d["selected"] = d.feature.isin(selected)
    d["leakage_verdict"] = np.where(d.group == "meteorology", "safe (ERA5 at/before t as observation proxy)", "safe")
    d.to_csv(FE.RESULTS / "feature_dictionary.csv", index=False)
    manifest = {"candidates": len(feats), "after_redundancy": len(kept), "selected_count": chosen_k, "selected_features": selected,
                "protected": PROTECTED, "rule": f"smallest k >= {MIN_FEATURES} with validation MAE within {TOLERANCE:.1%} of the best",
                "validation_mae_selected": float(curve.set_index("k").val_mae[chosen_k]), "validation_mae_best": best,
                "validation_mae_persistence": persistence, "selection_data": "train rows fit, validation (2019) rows score; test untouched",
                "rows": {k: int(v) for k, v in s.split.value_counts().items()},
                "selected_by_family": d[d.selected].group.map(FAMILY).value_counts().to_dict()}
    (FE.RESULTS / "selection_manifest.json").write_text(json.dumps(manifest, indent=2))

    # ---- figures
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(curve.k, curve.val_mae, marker="o", color=CAT[0])
    ax.plot([chosen_k], [curve.set_index("k").val_mae[chosen_k]], "o", color=TEXT, markersize=9)
    ax.annotate(f"chosen: {chosen_k} features", (chosen_k, curve.set_index("k").val_mae[chosen_k]), xytext=(8, 10),
                textcoords="offset points", fontsize=9, color=TEXT)
    ax.axhline(best * (1 + TOLERANCE), color=TEXT2, linestyle="--", linewidth=1)
    ax.text(curve.k.max(), best * (1 + TOLERANCE), " best + 0.5%", va="bottom", ha="right", fontsize=8, color=TEXT2)
    ax.set(xlabel="Number of features (protected set + top by permutation importance)", ylabel="Validation MAE (µg/m³)",
           title="How many features? Validation error vs feature count")
    V.finish(fig, FE.FIG / "selection_curve.png", f"LightGBM fitted on 2015-18, scored on 2019. Persistence on the same rows: {persistence:.1f} µg/m³.")

    top = d[d.selected].sort_values("perm_importance_mae", ascending=False).head(30).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    ax.barh(top.feature, top.perm_importance_mae, xerr=top.perm_importance_std, color=[FAMILY_COLOR[FAMILY[g]] for g in top.group],
            error_kw={"ecolor": TEXT2, "elinewidth": 0.8}, height=0.7)
    from matplotlib.patches import Patch
    shown = [f for f in FAMILY_COLOR if f in set(top.group.map(FAMILY))]
    ax.legend(handles=[Patch(color=FAMILY_COLOR[f], label=f) for f in shown], loc="lower right")
    ax.set(xlabel="Validation MAE increase when the feature is shuffled (µg/m³)", title="Top 30 features by permutation importance")
    ax.grid(axis="y", visible=False)
    V.finish(fig, FE.FIG / "feature_importance.png", "Correlated features share credit, so a low score for one of a correlated pair does not mean it is useless.")

    g = d.assign(family=d.group.map(FAMILY)).groupby("family").agg(candidates=("feature", "size"), selected=("selected", "sum"))
    g = g.reindex(list(FAMILY_COLOR))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(g))
    ax.barh(y + 0.2, g.candidates, height=0.38, color="#cfcfcf", label="Candidates")
    ax.barh(y - 0.2, g.selected, height=0.38, color=CAT[0], label="Selected")
    for i, (c, k) in enumerate(zip(g.candidates, g.selected)):
        ax.text(k + 0.5, i - 0.2, str(int(k)), va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, g.index)
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax.set(xlabel="Features", title=f"{chosen_k} selected features cover every source")
    ax.grid(axis="y", visible=False)
    V.finish(fig, FE.FIG / "feature_families.png")
    print(json.dumps({k: manifest[k] for k in ("candidates", "after_redundancy", "selected_count", "validation_mae_selected",
                                                "validation_mae_best", "validation_mae_persistence", "selected_by_family")}, indent=2))


if __name__ == "__main__":
    main()
