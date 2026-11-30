"""Step 2: exploratory analysis of the cleaned hourly grid (all rows, no sampling).

Writes figures to results/figures/ and tables to results/.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

import common as C
import viz as V
from viz import CAT, TEXT, TEXT2

F = C.FIG


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def station_map(h, st):
    inv = h.groupby("StationId").agg(hours=("pm25", "count"), first=("Datetime", "min")).join(st.set_index("StationId"))
    fig, ax = plt.subplots(figsize=(7, 6.6))
    sc = ax.scatter(inv.longitude, inv.latitude, s=12 + inv.hours / 900, c=inv["first"].dt.year, cmap=V.SEQ,
                    vmin=2014, vmax=2020, edgecolor="white", linewidth=0.8, zorder=3)
    offset = {"Gurugram": (8, -9, "left"), "Chennai": (8, 6, "left"), "Bengaluru": (-9, -3, "right"),
              "Guwahati": (-8, 6, "right"), "Delhi": (8, 6, "left"), "Ahmedabad": (0, -15, "center"), "Jaipur": (-8, -3, "right"), "Visakhapatnam": (8, -11, "left")}
    for city, g in inv.groupby("City"):
        if len(g) >= 3 or city in ("Ahmedabad", "Amritsar", "Guwahati", "Visakhapatnam", "Bhopal", "Jorapokhar"):
            dx, dy, ha = offset.get(city, (7, 4, "left"))
            ax.annotate(f"{city} ({len(g)})", (g.longitude.mean(), g.latitude.mean()), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8, color=TEXT, ha=ha)
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.08)
    cb.set_label("Year the station starts reporting", color=TEXT2)
    ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)", title="110 CPCB stations in 26 cities")
    ax.set_aspect("equal")
    V.finish(fig, F / "station_map.png", "Marker size = valid PM2.5 hours. Label = city (number of stations).")


def network_growth(h):
    m = h.assign(month=h.Datetime.dt.to_period("M").dt.to_timestamp())
    rep = m.groupby("month").agg(pm25=("pm25", lambda s: 0), stations_total=("StationId", "nunique"))
    for p in ("pm25", "pm10"):
        rep[p] = m[m[p].notna()].groupby("month").StationId.nunique()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (col, lab) in enumerate([("pm25", "Reporting PM2.5"), ("pm10", "Reporting PM10")]):
        ax.plot(rep.index, rep[col], color=CAT[i])
        V.end_label(ax, rep.index[-1], rep[col].iloc[-1], lab)
    ax.axvspan(pd.Timestamp("2019-01-01"), pd.Timestamp("2020-01-01"), color="#f2f2f2", zorder=0)
    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-07-01"), color="#e6e6e6", zorder=0)
    ax.text(pd.Timestamp("2019-07-01"), 4, "validation", ha="center", fontsize=8, color=TEXT2)
    ax.text(pd.Timestamp("2020-04-01"), 4, "test", ha="center", fontsize=8, color=TEXT2)
    ax.set(ylabel="Stations", title="The network grows from 15 to 100+ stations", xlim=(rep.index[0], pd.Timestamp("2021-03-01")))
    V.finish(fig, F / "network_growth.png", "Stations with at least one valid reading in the month. Later years dominate any row-based sample.")
    return rep


def distributions(h):
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.5))
    for ax, p in zip(axes.flat, C.P):
        v = h[p].dropna()
        v = v[v > 0]
        ax.hist(np.log10(v), bins=60, color=CAT[0], edgecolor="white", linewidth=0.3)
        ax.set_title(f"{C.LABEL[p]} ({C.UNITS[p]})", fontsize=10)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{10 ** x:g}"))
        ax.set_yticks([])
        ax.axvline(np.log10(v.median()), color=TEXT, linewidth=1)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.5, "Log-scaled x axis.\nVertical line = median.\nAll pollutants are\nright-skewed: tree models\nneed no transform; PCA\nuses standardised inputs.",
                       fontsize=9, color=TEXT2, va="center")
    fig.suptitle("Pollutant distributions after QC", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    V.finish(fig, F / "pollutant_distributions.png")


def correlation(h):
    s = h[C.P].dropna(subset=["pm25"]).sample(400_000, random_state=1)
    c = s.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(c, cmap=V.DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(C.P)), [C.LABEL[p] for p in C.P], rotation=45, ha="right")
    ax.set_yticks(range(len(C.P)), [C.LABEL[p] for p in C.P])
    ax.grid(False)
    for i in range(len(C.P)):
        for j in range(len(C.P)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(c.iloc[i, j]) > 0.6 else TEXT)
    fig.colorbar(im, ax=ax, shrink=0.7).set_label("Spearman ρ", color=TEXT2)
    ax.set_title("Same-hour correlation between pollutants")
    V.finish(fig, F / "pollutant_correlation.png", "400k random station-hours. PM2.5-PM10 and the NO/NOx family are near-duplicates.")
    c.to_csv(C.RESULTS / "pollutant_correlation.csv")


def seasonal(h, st):
    d = h.assign(month=h.Datetime.dt.month, City=h.StationId.map(st.set_index("StationId").City))
    top = d.groupby("City").pm25.count().nlargest(16).index
    pv = d[d.City.isin(top)].groupby(["City", "month"]).pm25.median().unstack()
    pv = pv.loc[pv.mean(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, 6.4))
    im = ax.imshow(pv, cmap=V.SEQ, aspect="auto")
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(pv)), pv.index)
    ax.grid(False)
    for i in range(pv.shape[0]):
        for j in range(12):
            v = pv.iloc[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 90 else TEXT)
    fig.colorbar(im, ax=ax, shrink=0.6).set_label("Median PM2.5 (µg/m³)", color=TEXT2)
    ax.set_title("Seasonality: winter peak in the north, flat in the south")
    V.finish(fig, F / "seasonal_city_heatmap.png", "16 cities with the most PM2.5 data. Cities sorted by annual mean.")
    return pv


def diurnal(h):
    d = h.assign(hour=h.Datetime.dt.hour, season=h.Datetime.dt.month.map(C.SEASON))
    pv = d.groupby(["season", "hour"]).pm25.median().unstack(0)[C.SEASON_ORDER]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for s in C.SEASON_ORDER:
        ax.plot(pv.index, pv[s], color=V.SEASON_COLOR[s], marker="o", markersize=3)
        V.end_label(ax, 23, pv[s].iloc[-1], s)
    ax.set(xlabel="Hour of day (IST)", ylabel="Median PM2.5 (µg/m³)", xticks=range(0, 24, 3), xlim=(0, 26),
           title="Diurnal cycle: night-time build-up, afternoon minimum")
    V.finish(fig, F / "diurnal_by_season.png", "Boundary layer collapses after sunset and traps emissions; mixing peaks mid-afternoon.")
    return pv


def acf(h):
    lags = list(range(1, 49)) + list(range(54, 337, 6))
    rows = []
    for sid, g in h.groupby("StationId"):
        s = g.pm25.reset_index(drop=True)
        if s.notna().sum() < 5000:
            continue
        rows.append([s.autocorr(k) for k in lags])
    a = pd.DataFrame(rows, columns=lags)
    med = a.median()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(lags, a.quantile(.25), a.quantile(.75), color="#cce3fd", linewidth=0)
    ax.plot(lags, med, color=CAT[0])
    for k in (1, 24, 168):
        ax.annotate(f"lag {k} h: {med[k]:.2f}", (k, med[k]), xytext=(6, 8), textcoords="offset points", fontsize=8.5, color=TEXT)
        ax.plot([k], [med[k]], "o", color=CAT[0], markersize=6)
    ax.set(xlabel="Lag (hours)", ylabel="Autocorrelation", ylim=(0, 1), xticks=[0, 24, 48, 72, 96, 120, 144, 168, 240, 336],
           title="PM2.5 memory: strong persistence with daily peaks")
    V.finish(fig, F / "acf_pm25.png", f"Median across {len(a)} stations (band = interquartile range). Bumps at 24-h multiples justify same-hour lags (24, 48, 72, 168 h).")
    return med


def spatial(h, st):
    d = h.assign(day=h.Datetime.dt.floor("D"))
    daily = d.groupby(["StationId", "day"]).pm25.agg(["mean", "count"])
    daily = daily.loc[daily["count"] >= 18, "mean"].unstack(0)
    corr = daily.corr(min_periods=180)
    s = st.set_index("StationId")
    rows = []
    ids = corr.columns
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if not np.isnan(corr.loc[a, b]):
                rows.append({"a": a, "b": b, "r": corr.loc[a, b], "same_city": s.City[a] == s.City[b],
                             "km": haversine(s.latitude[a], s.longitude[a], s.latitude[b], s.longitude[b])})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(C.RESULTS / "station_pair_correlation.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for same, col, lab in [(False, CAT[1], "Different city"), (True, CAT[0], "Same city")]:
        g = pairs[pairs.same_city == same]
        ax.scatter(g.km.clip(lower=0.5), g.r, s=6, alpha=0.35, color=col, label=f"{lab} ({len(g)} pairs)", linewidth=0)
    bins = np.logspace(np.log10(0.5), np.log10(3000), 16)
    b = pairs.assign(bin=pd.cut(pairs.km.clip(lower=0.5), bins)).groupby("bin", observed=True).agg(km=("km", "median"), r=("r", "median"))
    ax.plot(b.km, b.r, color=TEXT, linewidth=1.5, label="Median by distance")
    ax.set_xscale("log")
    ax.set(xlabel="Distance between stations (km, log scale)", ylabel="Correlation of daily PM2.5",
           title="Spatial dependence: nearby stations move together")
    ax.legend(loc="lower left")
    V.finish(fig, F / "spatial_correlation.png", "Pairs with >= 180 overlapping days. Same-city correlation makes random row splits leak; it also makes neighbour readings a useful causal feature.")
    return pairs


def targets(h, st):
    t = C.add_targets(h[["StationId", "Datetime", "pos", "pm25"]].copy())
    t = t[t.usable].copy()
    t["City"] = t.StationId.map(st.set_index("StationId").City)
    t["season"] = t.target_datetime.dt.month.map(C.SEASON)
    y = t.target_pm25_t24
    pct = y.quantile([.5, .75, .9, .95, .99, .999]).round(1)
    pct.index = [f"p{int(q * 1000) / 10:g}" for q in pct.index]
    pct.to_csv(C.RESULTS / "target_percentiles.csv", header=["pm25"])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.hist(np.log10(y.clip(lower=1)), bins=90, color=CAT[0], edgecolor="white", linewidth=0.3)
    for v, lab in [(30, "Good"), (60, "Satisfactory"), (90, "Moderate | Poor"), (120, "Very poor"), (250, "Severe")]:
        ax.axvline(np.log10(v), color=TEXT2, linewidth=0.8, linestyle="--")
        ax.text(np.log10(v), ax.get_ylim()[1] * 0.97, f" {v}", fontsize=8, color=TEXT2, va="top")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{10 ** x:g}"))
    ax.set(xlabel="PM2.5 at t + 24 h (µg/m³, log scale)", yticks=[], title="Target distribution with CPCB category bounds")
    V.finish(fig, F / "target_distribution.png", f"{len(y):,} usable rows. Median {y.median():.0f}, 99th percentile {y.quantile(.99):.0f}. The 90 µg/m³ bound defines the 'Poor or worse' alert class.")

    cls = t.groupby("split").agg(rows=("target_pm25_t24", "size"), stations=("StationId", "nunique"),
                                 poor_rate=("target_poor_t24", "mean"),
                                 very_poor_rate=("target_pm25_t24", lambda s: (s > 120).mean()),
                                 severe_rate=("target_pm25_t24", lambda s: (s > 250).mean()),
                                 median_pm25=("target_pm25_t24", "median")).reindex(["train", "val", "test"])
    cls.round(4).to_csv(C.RESULTS / "class_balance.csv")
    by = t.groupby(["season", "split"]).target_poor_t24.mean().unstack().reindex(C.SEASON_ORDER)[["train", "val", "test"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    ax.bar(cls.index, cls.poor_rate, color=[CAT[0], CAT[1], CAT[2]], width=0.6)
    for i, v in enumerate(cls.poor_rate):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=9, color=TEXT)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="'Poor' (> 90) share by split", ylim=(0, 0.45))
    ax = axes[1]
    x = np.arange(4)
    for i, s in enumerate(["train", "val", "test"]):
        ax.bar(x + (i - 1) * 0.26, by[s].fillna(0), width=0.24, color=CAT[i], label=s)
    ax.set_xticks(x, C.SEASON_ORDER)
    for j, s in enumerate(C.SEASON_ORDER):
        if np.isnan(by.loc[s, "test"]):
            ax.text(j + 0.26, 0.01, "no test\ndata", ha="center", fontsize=7.5, color=TEXT2)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="… and by target season")
    ax.legend(ncols=3, loc="upper right")
    fig.tight_layout()
    V.finish(fig, F / "class_balance.png", "The test period (Jan-Jun 2020) has no post-monsoon months and includes the COVID lockdown, so its Poor share is roughly half of training. Report precision/recall/F1/PR-AUC, not accuracy.")

    m = t.assign(month=t.target_datetime.dt.to_period("M").dt.to_timestamp()).groupby("month").target_poor_t24.mean()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(m.index, m.values, color=CAT[0])
    ax.axvspan(pd.Timestamp("2019-01-01"), pd.Timestamp("2020-01-01"), color="#f2f2f2", zorder=0)
    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-07-01"), color="#e6e6e6", zorder=0)
    ax.axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-06-01"), color="#fde3d7", zorder=0)
    ax.text(pd.Timestamp("2020-04-28"), 0.62, "lockdown", ha="center", fontsize=8, color=TEXT2)
    ax.text(pd.Timestamp("2019-07-01"), 0.62, "validation", ha="center", fontsize=8, color=TEXT2)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(ylabel="Share of rows 'Poor'", ylim=(0, 0.7), title="Distribution shift: the alert class is seasonal and falls in 2020")
    V.finish(fig, F / "poor_share_timeline.png")
    city = t.groupby("City").agg(stations=("StationId", "nunique"), rows=("target_pm25_t24", "size"),
                                 median_pm25=("target_pm25_t24", "median"), poor_rate=("target_poor_t24", "mean"))
    city.sort_values("rows", ascending=False).round(3).to_csv(C.RESULTS / "city_summary.csv")
    seen = set(t.loc[t.split == "train", "StationId"])
    spl = t.groupby("split").StationId.agg(lambda s: pd.Series({"stations": s.nunique(), "unseen_in_train": len(set(s) - seen)}).to_dict())
    return cls, spl


def outliers(h):
    train = h.Datetime <= C.TRAIN_END
    rows = []
    for p in C.P:
        lo, hi = h.loc[train, p].quantile([0.001, 0.999])
        for split, m in [("train", train), ("val", (h.Datetime > C.TRAIN_END) & (h.Datetime <= C.VAL_END)), ("test", h.Datetime > C.VAL_END)]:
            v = h.loc[m, p].dropna()
            rows.append({"pollutant": p, "split": split, "fence_low": lo, "fence_high": hi,
                         "above_pct": round(100 * (v > hi).mean(), 3), "below_pct": round(100 * (v < lo).mean(), 3)})
    pd.DataFrame(rows).to_csv(C.RESULTS / "outlier_summary.csv", index=False)
    hi = h.loc[train, "pm25"].quantile(0.999)
    d = h.dropna(subset=["pm25"])
    share = (d.pm25 > hi).groupby(d.Datetime.dt.month).mean()
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.bar(share.index, share.values * 100, color=CAT[0], width=0.7)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set(ylabel="% of readings", title=f"PM2.5 above the training 99.9th percentile ({hi:.0f} µg/m³) by month")
    V.finish(fig, F / "outliers_by_month.png", "Extremes cluster in Oct-Jan (stubble burning, Diwali, winter inversions), so they are genuine episodes: flagged in EDA, never removed or clipped.")


def qc_examples(clean, st):
    raw = C.load_raw()
    codes = pd.read_parquet(C.DATA / "qc_codes.parquet")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    # R3a: CO unit fault
    ax = axes[0, 0]
    co = raw.assign(m=raw.Datetime.dt.to_period("M").dt.to_timestamp())
    co = co[co.co > 0]
    g = co[co.StationId == "GJ001"].groupby("m").co.median()
    n = co[co.StationId != "GJ001"].groupby("m").co.median()
    ax.plot(n.index, n.values, color=CAT[0]); V.end_label(ax, n.index[-1], n.iloc[-1], "Network median")
    ax.plot(g.index, g.values, color=CAT[1]); V.end_label(ax, g.index[-1], g.iloc[-1], "GJ001 (Ahmedabad)")
    ax.set_yscale("log")
    ax.set(title="R3a: CO 10-30x the network (unit/instrument fault)", ylabel="Monthly median CO (mg/m³)")
    # R3b: O3 diurnal fault
    ax = axes[0, 1]
    o = raw[raw.o3 > 0].assign(hr=raw.Datetime.dt.hour)
    for i, (sid, lab) in enumerate([(None, "Network median"), ("DL028", "DL028"), ("DL031", "DL031")]):
        sel = o[~o.StationId.isin(["DL028", "DL031", "TN002"])] if sid is None else o[o.StationId == sid]
        s = sel.groupby("hr").o3.median()
        ax.plot(s.index, s.values, color=CAT[i]); V.end_label(ax, 23, s.iloc[-1], lab)
    ax.set(title="R3b: ozone peaking at night (photochemically impossible)", xlabel="Hour of day", ylabel="Median O3 (µg/m³)", xlim=(0, 27))
    # R4 stuck sensor and R5 isolated spike
    # Illustrative cases (selection only, not part of the rules): the longest non-saturated stuck run,
    # and a flagged spike that the series indeed fell back from in the next hour.
    x = raw.pm25.to_numpy()
    c4 = codes.pm25.to_numpy() == 4
    run_id = np.cumsum(~c4)
    runs = pd.Series(run_id[c4]).value_counts()
    long_run = [r for r in runs.index if x[np.flatnonzero(run_id == r)[1]] < 900][0]
    i4 = np.flatnonzero((run_id == long_run) & c4)[0] + 13      # window opens 24 h before the run starts
    c5 = np.flatnonzero(codes.pm25.to_numpy() == 5)
    nxt = np.r_[x[1:], np.nan]
    prv = np.r_[np.nan, x[:-1]]
    clear = c5[(nxt[c5] < 0.4 * x[c5]) & (prv[c5] < 0.4 * x[c5])]
    i5 = clear[len(clear) // 2]
    for ax, rule, p, i, title in [(axes[1, 0], 4, "pm25", i4, "R4: sensor stuck on one value for 12+ h"),
                                  (axes[1, 1], 5, "pm25", i5, "R5: one-hour spike, no other city station rising")]:
        lo, hi = i - 48, i + 48
        win = raw.iloc[lo:hi]
        win = win[win.StationId == raw.StationId.iloc[i]]
        flagged = codes[p].iloc[win.index] == rule
        ax.plot(win.Datetime, win[p], color=CAT[0], linewidth=1.5)
        ax.scatter(win.Datetime[flagged], win[p][flagged], color=CAT[7], s=22, zorder=3, label="Removed by rule")
        ax.set(title=f"{title} ({raw.StationId.iloc[i]})", ylabel=f"{C.LABEL[p]} (µg/m³)")
        ax.legend(loc="upper left")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    V.finish(fig, F / "qc_examples.png")


def main():
    F.mkdir(parents=True, exist_ok=True)
    st = C.load_stations()
    h = pd.read_parquet(C.DATA / "hourly_clean.parquet")
    station_map(h, st)
    rep = network_growth(h)
    distributions(h)
    correlation(h)
    seasonal(h, st)
    diurnal(h)
    med = acf(h)
    pairs = spatial(h, st)
    cls, spl = targets(h, st)
    outliers(h)
    qc_examples(h, st)
    C.save_json({"acf_lag1": med[1], "acf_lag24": med[24], "acf_lag168": med[168],
                 "same_city_median_r": float(pairs[pairs.same_city].r.median()),
                 "diff_city_median_r": float(pairs[~pairs.same_city].r.median()),
                 "stations_by_split": spl.to_dict(), "class_balance": cls.round(4).to_dict("index")},
                C.RESULTS / "eda_facts.json")
    print(cls)


if __name__ == "__main__":
    main()
