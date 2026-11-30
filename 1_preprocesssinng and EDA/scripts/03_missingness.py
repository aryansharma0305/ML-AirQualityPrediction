"""Step 3: how data go missing - by pollutant, year, season, station, gap length and pollution level."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import common as C
import viz as V
from viz import CAT, TEXT, TEXT2

F = C.FIG
BUCKETS = [(1, 1, "1 h"), (2, 6, "2-6 h"), (7, 24, "7-24 h"), (25, 168, "1-7 days"), (169, 720, "1-4 weeks"), (721, 10 ** 9, "> 4 weeks")]


def gap_runs(x: np.ndarray, sid: np.ndarray) -> np.ndarray:
    """Lengths of every run of consecutive NaNs within a station."""
    miss = np.isnan(x)
    start = miss & ~np.r_[False, miss[:-1] & (sid[1:] == sid[:-1])]
    run = np.cumsum(start)
    return np.bincount(run[miss])[1:]


def main():
    h = pd.read_parquet(C.DATA / "hourly_clean.parquet")
    st = C.load_stations()
    raw_valid = pd.read_csv(C.RESULTS / "pollutant_summary.csv").set_index("column").valid_pct
    sid = h.StationId.to_numpy()
    miss = h[C.P].isna()

    # by pollutant x year / season / hour
    yr = miss.groupby(h.Datetime.dt.year).mean().mul(100).T
    season = miss.groupby(h.Datetime.dt.month.map(C.SEASON)).mean().mul(100).T[C.SEASON_ORDER]
    hour = miss.groupby(h.Datetime.dt.hour).mean().mul(100).T
    overall = pd.DataFrame({"missing_raw_pct": 100 - raw_valid, "missing_after_qc_pct": miss.mean().mul(100)}).round(2)
    overall.join(yr.round(1)).join(season.round(1)).to_csv(C.RESULTS / "missing_by_pollutant.csv")
    by_station = miss.groupby(sid).mean().mul(100).round(1)
    by_station.to_csv(C.RESULTS / "missing_by_station.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, tab, title in [(axes[0], yr, "by year"), (axes[1], season, "by season")]:
        im = ax.imshow(tab.values, cmap=V.SEQ, vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(tab.shape[1]), tab.columns, rotation=0 if tab is yr else 20)
        ax.set_yticks(range(len(C.P)), [C.LABEL[p] for p in C.P])
        ax.grid(False)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.iloc[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 55 else TEXT)
        ax.set_title(f"Missing % {title}")
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("% of station-hours missing", color=TEXT2)
    V.finish(fig, F / "missing_pollutant_year_season.png", "After QC, on each station's own operating period. Missingness falls as the network matures; season matters little except for PM10/NH3.")

    # station x pollutant coverage: which series simply do not exist
    order = by_station.mean(1).sort_values().index
    fig, ax = plt.subplots(figsize=(7.5, 15))
    im = ax.imshow(by_station.loc[order].values, cmap=V.SEQ, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(C.P)), [C.LABEL[p] for p in C.P], rotation=45, ha="right")
    ax.set_yticks(range(len(order)), order, fontsize=6)
    ax.grid(False)
    ax.set_title("Missing % per station and pollutant")
    fig.colorbar(im, ax=ax, shrink=0.3, pad=0.02).set_label("% missing", color=TEXT2)
    V.finish(fig, F / "missing_station_pollutant.png", "Dark cells (> 95%) are sensors a station never had - not outages. Imputation must not invent these series: they get a flag and a constant.")
    never = (by_station > 95).sum().rename("stations_without_sensor")
    never.to_csv(C.RESULTS / "stations_without_sensor.csv")

    # gap-length distribution
    rows = []
    for p in C.P:
        g = gap_runs(h[p].to_numpy(), sid)
        for lo, hi, lab in BUCKETS:
            m = (g >= lo) & (g <= hi)
            rows.append({"pollutant": p, "bucket": lab, "gaps": int(m.sum()), "missing_hours": int(g[m].sum())})
    gaps = pd.DataFrame(rows)
    gaps["share_of_gaps"] = gaps.gaps / gaps.groupby("pollutant").gaps.transform("sum")
    gaps["share_of_hours"] = gaps.missing_hours / gaps.groupby("pollutant").missing_hours.transform("sum")
    gaps.round(4).to_csv(C.RESULTS / "gap_lengths.csv", index=False)
    piv = gaps.pivot(index="pollutant", columns="bucket", values="share_of_hours").loc[C.P[::-1], [b[2] for b in BUCKETS]]
    ramp = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    left = np.zeros(len(piv))
    for j, b in enumerate(piv.columns):
        ax.barh(range(len(piv)), piv[b], left=left, color=ramp[j], edgecolor="white", linewidth=1.5, label=b, height=0.75)
        left += piv[b].to_numpy()
    ax.set_yticks(range(len(piv)), [C.LABEL[p] for p in piv.index])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlim=(0, 1), title="Where the missing hours come from: gap length")
    ax.legend(ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="y", visible=False)
    V.finish(fig, F / "gap_lengths.png", "Share of missing station-hours by the length of the gap they belong to. Short gaps are many, but most missing hours sit in multi-week outages - forward fill alone cannot cover them.")

    # is missingness informative? P(PM2.5 missing next hour | PM2.5 level now)
    x = h.pm25.to_numpy()
    nxt_miss = np.r_[np.isnan(x[1:]) & (sid[1:] == sid[:-1]), False]
    next6 = pd.Series(np.isnan(x).astype(float)).rolling(6).max().shift(-6).to_numpy()
    d = pd.DataFrame({"x": x, "next1": nxt_miss, "next6": next6}).dropna(subset=["x", "next6"])
    d["bin"] = pd.qcut(d.x, 20, duplicates="drop")
    lvl = d.groupby("bin", observed=True).agg(pm25=("x", "median"), next1=("next1", "mean"), next6=("next6", "mean"))
    lvl.round(4).to_csv(C.RESULTS / "missing_vs_pm25_level.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, (col, lab) in enumerate([("next1", "Missing in the next hour"), ("next6", "Any missing in the next 6 h")]):
        ax.plot(lvl.pm25, lvl[col], marker="o", color=CAT[i])
        V.end_label(ax, lvl.pm25.iloc[-1], lvl[col].iloc[-1], lab)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set(xlabel="PM2.5 now (µg/m³, median of each 5% bin, log scale)", ylabel="Probability",
           title="Missingness is not random: dropout depends on pollution level", xlim=(None, lvl.pm25.iloc[-1] * 6))
    V.finish(fig, F / "missing_vs_level.png", "U-shaped: dropout is 3-4x more likely after near-zero readings (a failing sensor drifts low) and rises again in the top 5% bin. "
             "Missingness carries information, so indicators are kept as features and rows are never deleted for missing inputs.")
    C.save_json({"pollutant_missing_after_qc_pct": overall.missing_after_qc_pct.to_dict(),
                 "stations_without_sensor": never.to_dict(),
                 "pm25_next_hour_missing_low_vs_high": [float(lvl.next1.iloc[:5].mean()), float(lvl.next1.iloc[-2:].mean())]},
                C.RESULTS / "missingness_facts.json")
    print(overall.join(never))


if __name__ == "__main__":
    main()
