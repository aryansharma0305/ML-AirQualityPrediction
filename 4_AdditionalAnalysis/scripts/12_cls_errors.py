"""Analysis E (classification) - where and why the 'Poor or worse' classifiers fail, across all seven families.

Uses the stage-3 probabilities (no retraining) and each model's 2019-chosen threshold.
Misses (false negatives) and false alarms by season (2019 has all four), hour, city, true PM2.5 band and the
size of the day-to-day change; how much the models' mistakes overlap; and an hour-by-hour episode replay.
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, f1_score

import common4 as K
from common4 import B
from viz import TEXT, TEXT2

OUT, FIG = K.RESULTS / "classification", K.FIG / "classification"
MODELS = B.ORDER


def frame(split, thr):
    d = pd.read_parquet(B.STAGE2 / "data" / "final_dataset.parquet", columns=["StationId", "City", "target_datetime", "split", "pm25_t0", B.TARGET])
    d = d[d.split == split].reset_index(drop=True)
    d["y"] = d[B.TARGET] > B.POOR
    for m in MODELS:
        p = K.predictions(m, split)
        d[f"p_{m}"] = p.prob_poor.to_numpy()
        d[f"a_{m}"] = d[f"p_{m}"] >= thr[m]
    pth = float(pd.read_csv(B.RESULTS / "baseline_metrics.csv").query("model == 'Persistence' and split == 'test' and subset == 'all'").threshold.iloc[0])
    d["a_Persistence"] = d.pm25_t0 >= pth
    import common as C1
    d["season"] = d.target_datetime.dt.month.map(C1.SEASON)
    d["hour"] = d.target_datetime.dt.hour
    d["change"] = pd.cut((d[B.TARGET] - d.pm25_t0).abs(), [0, 10, 25, 50, 100, 200, 5000],
                         labels=["< 10", "10-25", "25-50", "50-100", "100-200", "> 200"], include_lowest=True)
    d["band"] = pd.Categorical(np.array(B.CATEGORY_NAMES)[B.category_of(d[B.TARGET])], categories=B.CATEGORY_NAMES)
    return d


def rates(d, by, models):
    """miss rate = Poor hours without alert; false-alarm rate = non-Poor hours with an alert"""
    out = []
    for key, g in d.groupby(by, observed=True):
        for m in models:
            a, y = g[f"a_{m}"], g.y
            out.append({by: key, "model": m, "poor_hours": int(y.sum()), "miss_rate": float((~a[y]).mean()) if y.any() else np.nan,
                        "false_alarm_rate": float(a[~y].mean()) if (~y).any() else np.nan,
                        "F1": f1_score(y, a, zero_division=0) if y.any() else np.nan})
    return pd.DataFrame(out)


def heat(ax, t, fmt, cmap, vmin, vmax):
    im = ax.imshow(t.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_yticks(range(len(t.index)), t.index)
    ax.set_xticks(range(len(t.columns)), t.columns, fontsize=8.5)
    ax.grid(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iloc[i, j]
            if not pd.isna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color=TEXT)
    return im


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    bm = pd.read_csv(B.RESULTS / "benchmark_metrics.csv")
    thr = bm[(bm.approach == "direct classifier") & ~bm.pca & (bm.split == "test") & (bm.subset == "all")].set_index("model").threshold.to_dict()
    va, te = frame("val", thr), frame("test", thr)
    allm = ["Persistence", *MODELS]
    both = pd.concat([va, te], ignore_index=True)

    s = rates(va, "season", allm)
    s.to_csv(OUT / "errors_by_season_2019.csv", index=False)
    hr = rates(both, "hour", allm)
    hr.to_csv(OUT / "errors_by_hour.csv", index=False)
    ch = rates(both, "change", allm)
    ch.to_csv(OUT / "errors_by_change.csv", index=False)
    ct = rates(va, "City", allm)
    ct.to_csv(OUT / "errors_by_city_2019.csv", index=False)

    # overlap of mistakes: correlation of 'wrong' indicators, and an averaged-probability ensemble
    wrong = pd.DataFrame({m: (both[f"a_{m}"] != both.y).astype(float) for m in allm})
    wrong.corr().round(3).to_csv(OUT / "mistake_correlation.csv")
    top3 = ["RandomForest", "GradientBoosting", "LightGBM"]
    ens = {sp: float(average_precision_score(d.y, d[[f"p_{m}" for m in top3]].mean(axis=1))) for sp, d in (("val", va), ("test", te))}
    single = {sp: float(average_precision_score(d.y, d["p_LightGBM"])) for sp, d in (("val", va), ("test", te))}

    # ---- figure 1: season (2019): miss and false-alarm rates
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for ax, col, title, cm in [(axes[0], "miss_rate", "Missed Poor-or-worse hours (2019)", B.V.SEQ), (axes[1], "false_alarm_rate", "False alarms among other hours (2019)", B.V.SEQ)]:
        t = s.pivot_table(index="model", columns="season", values=col).reindex(allm)[["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]]
        im = heat(ax, t, "{:.0%}", cm, 0, max(0.6, float(np.nanmax(t.values))))
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("rate", color=TEXT2)
    B.V.finish(fig, FIG / "cls_errors_season.png", "Misses are rare in winter (pollution is persistently high) and frequent in the monsoon and pre-monsoon, when the few Poor hours are short, isolated spikes. "
               "Post-monsoon has the most false alarms: episodes start and stop abruptly.")

    # ---- figure 2: change size + hour
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(ch.change.nunique())
    for m in ["Persistence", "DecisionTree", "AdaBoost", "RandomForest", "LightGBM"]:
        g = ch[ch.model == m].set_index("change")
        err = [float(1 - (both.loc[both.change == c, f"a_{m}"] == both.loc[both.change == c, "y"]).mean()) for c in g.index]
        axes[0].plot(x, err, marker="o", color=K.MODEL_COLOR[m], linestyle="--" if m == "Persistence" else "-", label=m)
    share = both.change.value_counts(normalize=True).reindex(ch.change.unique())
    axes[0].set_xticks(x, [f"{c}\n{v:.0%} of hours" for c, v in share.items()], fontsize=8)
    axes[0].set(ylabel="share of hours misclassified", xlabel="|PM2.5 at t+24 − PM2.5 at t| (µg/m³)", title="Errors grow with the day-to-day change")
    axes[0].legend(fontsize=8)
    for m in ["Persistence", "RandomForest", "LightGBM", "AdaBoost"]:
        g = hr[hr.model == m]
        axes[1].plot(g.hour, g.F1, color=K.MODEL_COLOR[m], linestyle="--" if m == "Persistence" else "-", label=m)
    axes[1].set(xlabel="Target hour (IST)", ylabel="F1 (2019 + 2020)", xticks=range(0, 24, 3), title="Alert quality by hour of day")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    B.V.finish(fig, FIG / "cls_errors_change_hour.png", "When tomorrow resembles today persistence is nearly perfect; the models win when the category changes by a lot within a day (episode onsets and ends).")

    # ---- figure 3: mistake overlap
    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    rc = wrong.corr()
    im = heat(ax, rc, "{:.2f}", B.V.SEQ, 0.3, 1.0)
    ax.set_xticklabels(rc.columns, rotation=40, ha="right")
    fig.colorbar(im, ax=ax, shrink=0.7).set_label("correlation of 'wrong' indicators", color=TEXT2)
    ax.set_title("The classifiers make largely the same mistakes")
    B.V.finish(fig, FIG / "cls_mistake_overlap.png", f"Averaging the probabilities of RF + GB + LightGBM: test PR-AUC {ens['test']:.3f} vs {single['test']:.3f} for LightGBM alone.")

    # ---- figure 4: episode replay, every hour (Delhi, Oct-Nov 2019)
    full = pd.read_parquet(B.STAGE2 / "data" / "features_full.parquet", filters=[("City", "==", "Delhi"),
                           ("target_datetime", ">=", pd.Timestamp("2019-10-25")), ("target_datetime", "<", pd.Timestamp("2019-11-25"))])
    sid = full.groupby("StationId")[B.TARGET].count().idxmax()
    ep = full[full.StationId == sid].sort_values("target_datetime").reset_index(drop=True)
    X = B.features()
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.fill_between(ep.target_datetime, 0, 1, where=ep[B.TARGET] > B.POOR, color="#fde0d6", step="mid", label="observed Poor or worse")
    for m in ("RandomForest", "LightGBM", "AdaBoost"):
        mod = K.model(m)
        ax.plot(ep.target_datetime, mod["cls"].predict_proba(ep[X])[:, 1], color=K.MODEL_COLOR[m], linewidth=1.3, label=f"P(Poor) {m}")
    ax.axhline(thr["LightGBM"], color=TEXT2, linestyle=":", linewidth=1)
    ax.set(ylim=(0, 1.02), ylabel="P(Poor or worse at t+24)", title=f"Episode replay, every hour: {sid} (Delhi), stubble-burning and Diwali season 2019")
    ax.legend(ncols=4, fontsize=8, loc="lower left")
    hit = {m: float(((K.model(m)["cls"].predict_proba(ep[X])[:, 1] >= thr[m]) == (ep[B.TARGET] > B.POOR)).mean()) for m in ("RandomForest", "LightGBM", "AdaBoost")}
    B.V.finish(fig, FIG / "cls_episode_delhi_nov2019.png", "Shaded = hours actually Poor or worse. The classifiers stay near 1 through the episode and drop at clean spells, "
               "but react a few hours late when the air clears suddenly. Share of hours classified correctly: " + ", ".join(f"{k} {v:.0%}" for k, v in hit.items()))

    summ = {"ensemble_top3_PR_AUC": ens, "lightgbm_PR_AUC": single, "episode_station": sid, "episode_accuracy": hit,
            "miss_rate_by_season_2019": s.pivot_table(index="model", columns="season", values="miss_rate").round(3).to_dict(),
            "false_alarm_by_season_2019": s.pivot_table(index="model", columns="season", values="false_alarm_rate").round(3).to_dict(),
            "mistake_corr_tree_models_min": float(wrong[MODELS].corr().where(~np.eye(len(MODELS), dtype=bool)).min().min())}
    (OUT / "errors_summary.json").write_text(json.dumps(summ, indent=2))
    print(s.pivot_table(index="model", columns="season", values=["miss_rate", "false_alarm_rate"]).round(3).to_string())
    print(json.dumps({k: summ[k] for k in ("ensemble_top3_PR_AUC", "lightgbm_PR_AUC", "episode_accuracy", "mistake_corr_tree_models_min")}, indent=2))
    print(ct.pivot_table(index="City", columns="model", values="F1").round(2)[["Persistence", "RandomForest", "LightGBM"]].to_string())


if __name__ == "__main__":
    main()
