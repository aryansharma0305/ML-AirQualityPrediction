"""Analysis E - where and why the models fail, compared across all seven families.

Uses the stage-3 predictions (no retraining). Slices: season (2019 has all four; the 2020 test has only
Jan-Jun), hour of day, CPCB pollution band, size of the day-to-day change, city, extremes; plus how
correlated the models' errors are, and a full-resolution episode replay (Delhi, Nov 2019).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import common4 as K
from common4 import B
from viz import CAT, TEXT, TEXT2

MODELS = B.ORDER
BANDS = [0, 30, 60, 90, 120, 250, 2000]
BAND_LABELS = ["Good\n≤30", "Satisfactory\n31-60", "Moderate\n61-90", "Poor\n91-120", "Very poor\n121-250", "Severe\n>250"]


def frame(split):
    d = pd.read_parquet(B.STAGE2 / "data" / "final_dataset.parquet", columns=["StationId", "City", "target_datetime", "split", "pm25_t0", B.TARGET])
    d = d[d.split == split].reset_index(drop=True)
    for m in ["Persistence", *MODELS]:
        p = K.predictions(m, split)
        assert (p.target_datetime.to_numpy() == d.target_datetime.to_numpy()).all()
        d[m] = p.pred.to_numpy()
    return d


def mae_table(d, by, models=("Persistence", *MODELS)):
    g = d.groupby(by, observed=True)
    out = pd.DataFrame({m: g.apply(lambda x: np.mean(np.abs(x[m] - x[B.TARGET]))) for m in models})
    out["rows"] = g.size()
    return out


def heat(ax, t, fmt="{:.0f}", cmap=None, vmin=None, vmax=None, center_text=TEXT):
    im = ax.imshow(t.values, cmap=cmap or B.V.SEQ, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_yticks(range(len(t.index)), t.index)
    ax.set_xticks(range(len(t.columns)), t.columns, fontsize=8.5)
    ax.grid(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iloc[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color=center_text)
    return im


def main():
    K.FIG.mkdir(parents=True, exist_ok=True)
    import common as C1  # stage-1 constants
    va, te = frame("val"), frame("test")
    for d in (va, te):
        d["season"] = d.target_datetime.dt.month.map(C1.SEASON)
        d["hour"] = d.target_datetime.dt.hour
        d["band"] = pd.cut(d[B.TARGET], BANDS, labels=BAND_LABELS, include_lowest=True)
        d["change"] = pd.cut((d[B.TARGET] - d.pm25_t0).abs(), [0, 10, 25, 50, 100, 200, 5000],
                             labels=["< 10", "10-25", "25-50", "50-100", "100-200", "> 200"], include_lowest=True)

    # 1. season (2019)
    s = mae_table(va, "season").reindex(C1.SEASON_ORDER)
    s.round(2).to_csv(K.RESULTS / "errors_by_season_2019.csv")
    skill = 1 - s[MODELS].div(s.Persistence, axis=0)
    # 2. band and bias
    band_mae = mae_table(pd.concat([va, te]), "band")
    band_bias = pd.concat([va, te]).groupby("band", observed=True).apply(lambda x: pd.Series({m: np.mean(x[m] - x[B.TARGET]) for m in ["Persistence", *MODELS]}))
    band_mae.round(2).to_csv(K.RESULTS / "errors_by_band.csv")
    band_bias.round(2).to_csv(K.RESULTS / "bias_by_band.csv")
    # 3. change size
    ch = mae_table(pd.concat([va, te]), "change")
    ch.round(2).to_csv(K.RESULTS / "errors_by_change.csv")
    # 4. hour of day
    hr = mae_table(pd.concat([va, te]), "hour")
    hr.round(2).to_csv(K.RESULTS / "errors_by_hour.csv")
    # 5. city (2019)
    ct = mae_table(va, "City")
    ct = ct[ct.rows >= 500].sort_values("Persistence", ascending=False)
    ct["best_model"] = ct[MODELS].idxmin(axis=1)
    ct["best_skill_vs_persistence"] = 1 - ct[MODELS].min(axis=1) / ct.Persistence
    ct.round(3).to_csv(K.RESULTS / "errors_by_city_2019.csv")
    # 6. error correlation and a simple ensemble
    both = pd.concat([va, te])
    res = pd.DataFrame({m: both[m] - both[B.TARGET] for m in ["Persistence", *MODELS]})
    res.corr().round(3).to_csv(K.RESULTS / "error_correlation.csv")
    top3 = ["RandomForest", "GradientBoosting", "LightGBM"]
    ens = {split: float(np.mean(np.abs(d[top3].mean(axis=1) - d[B.TARGET]))) for split, d in (("val", va), ("test", te))}
    # 7. extremes
    ext = []
    for split, d in (("val", va), ("test", te)):
        hi = d[B.TARGET] >= d[B.TARGET].quantile(0.99)
        for m in ["Persistence", *MODELS]:
            e = d.loc[hi, m] - d.loc[hi, B.TARGET]
            ext.append({"split": split, "model": m, "rows": int(hi.sum()), "MAE_top1pct": e.abs().mean(), "bias_top1pct": e.mean(),
                        "share_forecast_below_half_of_truth": float((d.loc[hi, m] < 0.5 * d.loc[hi, B.TARGET]).mean())})
    pd.DataFrame(ext).round(3).to_csv(K.RESULTS / "errors_extremes.csv", index=False)

    # ---------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
    t = skill.T.reindex(MODELS)
    im = heat(axes[0], t, "{:+.0%}", B.V.DIV.reversed(), -0.25, 0.25)
    axes[0].set_title("Skill vs persistence by season (2019)")
    t2 = band_bias.T.reindex(["Persistence", *MODELS])
    im2 = heat(axes[1], t2, "{:+.0f}", B.V.DIV, -150, 150)
    axes[1].set_title("Mean error (forecast − truth, µg/m³) by true PM2.5 band")
    fig.colorbar(im2, ax=axes[1], shrink=0.8).set_label("bias µg/m³", color=TEXT2)
    fig.tight_layout()
    B.V.finish(fig, K.FIG / "errors_season_band.png", "Left: models add most in winter (stable inversions, +12-17% for the best families) and least post-monsoon, when stubble-burning and Diwali spikes arrive suddenly. "
               "Right: every model over-forecasts clean air and under-forecasts severe air - forecasts are pulled towards the typical value.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(ch))
    share = ch.rows / ch.rows.sum()
    for m in ["Persistence", "DecisionTree", "AdaBoost", "RandomForest", "LightGBM"]:
        axes[0].plot(x, ch[m], marker="o", color=K.MODEL_COLOR[m], linestyle="--" if m == "Persistence" else "-", label=m)
    axes[0].set_xticks(x, [f"{c}\n{sh:.0%} of rows" for c, sh in zip(ch.index, share)])
    axes[0].set_yscale("log")
    axes[0].set(xlabel="|PM2.5 at t+24 − PM2.5 at t| (µg/m³)", ylabel="MAE (log scale)", title="Errors grow with the day-to-day change")
    axes[0].legend(loc="upper left")
    for m in ["Persistence", "RandomForest", "LightGBM", "AdaBoost"]:
        axes[1].plot(hr.index, hr[m], color=K.MODEL_COLOR[m], linestyle="--" if m == "Persistence" else "-", label=m)
    axes[1].set(xlabel="Target hour (IST)", ylabel="MAE (µg/m³)", xticks=range(0, 24, 3), title="Error by hour of day (2019 + 2020)")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    B.V.finish(fig, K.FIG / "errors_change_hour.png", "When tomorrow is like today (40% of hours) persistence is nearly exact and beats every model; models win once the change exceeds ~20 µg/m³. "
               "The 5% of hours with changes > 100 µg/m³ (episode onsets) carry 27% of all error. Night hours are hardest.")

    fig, ax = plt.subplots(figsize=(8, 6.3))
    rc = res.corr().loc[["Persistence", *MODELS], ["Persistence", *MODELS]]
    im = heat(ax, rc, "{:.2f}", B.V.SEQ, 0.5, 1.0, TEXT)
    ax.set_xticklabels(rc.columns, rotation=40, ha="right")
    fig.colorbar(im, ax=ax, shrink=0.7).set_label("correlation of residuals", color=TEXT2)
    ax.set_title("The models make the same mistakes")
    B.V.finish(fig, K.FIG / "error_correlation.png", f"Residual correlation (2019 + 2020). Tree models agree at 0.9+, so averaging them helps little: "
               f"mean of RF+GB+LightGBM has test MAE {ens['test']:.2f} vs {float(np.mean(np.abs(te.RandomForest - te[B.TARGET]))):.2f} for RF alone.")

    # 8. episode replay at full hourly resolution: Delhi, Nov 2019 (validation year)
    full = pd.read_parquet(B.STAGE2 / "data" / "features_full.parquet", filters=[("City", "==", "Delhi"),
                           ("target_datetime", ">=", pd.Timestamp("2019-10-25")), ("target_datetime", "<", pd.Timestamp("2019-11-25"))])
    sid = full.groupby("StationId")[B.TARGET].count().idxmax()
    ep = full[full.StationId == sid].sort_values("target_datetime").reset_index(drop=True)
    X = B.features()
    for m in ("RandomForest", "LightGBM", "AdaBoost"):
        ep[m] = np.maximum(K.model(m)["reg"].predict(ep[X]), 0)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.plot(ep.target_datetime, ep[B.TARGET], color=TEXT, linewidth=1.6, label="Observed (t+24)")
    ax.plot(ep.target_datetime, ep.pm25_t0, color="#9c9c9c", linewidth=1, linestyle="--", label="Persistence")
    for i, m in enumerate(("RandomForest", "LightGBM", "AdaBoost")):
        ax.plot(ep.target_datetime, ep[m], color=K.MODEL_COLOR[m], linewidth=1.3, label=m)
    for lvl, lab in ((90, "Poor"), (250, "Severe")):
        ax.axhline(lvl, color=TEXT2, linewidth=0.7, linestyle=":")
        ax.text(ep.target_datetime.iloc[0], lvl + 8, lab, fontsize=8, color=TEXT2)
    ax.set(ylabel="PM2.5 (µg/m³)", title=f"Episode replay: {sid} (Delhi), stubble-burning season 2019, every hour")
    ax.legend(ncols=5, loc="upper left")
    mae_ep = {m: float(np.mean(np.abs(ep[m] - ep[B.TARGET]))) for m in ("RandomForest", "LightGBM", "AdaBoost")}
    mae_ep["Persistence"] = float(np.mean(np.abs(ep.pm25_t0 - ep[B.TARGET])))
    B.V.finish(fig, K.FIG / "episode_delhi_nov2019.png", "Validation-year replay with the saved stage-3 models on every hour (not only sampled rows). "
               "Models track the build-up but lag and cap the peaks. MAE over the window: " + ", ".join(f"{k} {v:.0f}" for k, v in mae_ep.items()))

    summary = {"ensemble_top3_mae": ens, "episode_station": sid, "episode_mae": mae_ep,
               "season_skill_2019": skill.round(3).to_dict(),
               "change_share_of_abs_error_top2_bins": float(((both.change.isin(["100-200", "> 200"])) * (both.RandomForest - both[B.TARGET]).abs()).sum()
                                                            / (both.RandomForest - both[B.TARGET]).abs().sum()),
               "change_share_of_rows_top2_bins": float(both.change.isin(["100-200", "> 200"]).mean())}
    pd.Series(summary).to_json(K.RESULTS / "errors_summary.json", indent=2)
    print(s.round(2).to_string())
    print(band_bias.round(1).to_string())
    print(ch.round(1).to_string())
    print(ct.round(2)[["Persistence", "RandomForest", "LightGBM", "best_model", "best_skill_vs_persistence", "rows"]].to_string())
    print(summary)


if __name__ == "__main__":
    main()
