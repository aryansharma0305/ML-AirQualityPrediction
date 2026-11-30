"""Small plotting helpers for the notebooks (matplotlib).

Colours follow a fixed categorical order (colour-blind-checked reference palette); thin marks,
recessive grid, one axis per chart.
"""
import matplotlib.pyplot as plt
import numpy as np

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8a5cd1", "#d1453b"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
POOR = 90

plt.rcParams.update({
    "figure.dpi": 110, "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.size": 10,
})


def pred_vs_actual(y, pred, title="Predicted vs actual PM2.5 (test, Jan-Jun 2020)"):
    """Hexbin density of forecast vs observed, with the y = x line and the Poor threshold."""
    y, pred = np.asarray(y), np.asarray(pred)
    lim = float(np.percentile(np.r_[y, pred], 99.5))
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    hb = ax.hexbin(y, pred, gridsize=60, extent=(0, lim, 0, lim), mincnt=1, bins="log", cmap="Blues")
    ax.plot([0, lim], [0, lim], color=INK, lw=1, label="perfect forecast")
    ax.axvline(POOR, color=PALETTE[1], lw=1, ls="--", label="Poor threshold (90)")
    ax.axhline(POOR, color=PALETTE[1], lw=1, ls="--")
    ax.set(xlabel="Observed PM2.5 at t+24 (µg/m³)", ylabel="Forecast PM2.5 (µg/m³)", title=title,
           xlim=(0, lim), ylim=(0, lim))
    fig.colorbar(hb, ax=ax, label="hours (log scale)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def station_week(preds, station, start, days=7, title=None):
    """Observed vs forecast PM2.5 for one station over a few days. preds: model -> DataFrame
    with columns StationId, target_datetime, target_pm25_t24, pred."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    first = next(iter(preds.values()))
    end = np.datetime64(start) + np.timedelta64(days, "D")
    obs = first[(first.StationId == station) & (first.target_datetime >= start) & (first.target_datetime < end)]
    obs = obs.sort_values("target_datetime")
    ax.plot(obs.target_datetime, obs.target_pm25_t24, color=INK, lw=2, marker="o", ms=3, label="observed")
    for i, (name, p) in enumerate(preds.items()):
        s = p[(p.StationId == station) & (p.target_datetime >= start) & (p.target_datetime < end)].sort_values("target_datetime")
        ax.plot(s.target_datetime, s.pred, color=PALETTE[i], lw=2, marker="o", ms=3, label=name)
    ax.axhline(POOR, color=MUTED, lw=1, ls="--")
    ax.set(ylabel="PM2.5 at t+24 (µg/m³)", title=title or f"{station}: observed vs 24 h forecast")
    ax.legend(ncol=len(preds) + 1, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def bars(labels, values, ref=None, ref_label=None, title="", xlabel="", color=PALETTE[0]):
    """Horizontal bars (one series) with an optional reference line, e.g. the persistence MAE."""
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(labels) + 1.2))
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=0.6)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:.2f}", va="center", color=INK, fontsize=9)
    if ref is not None:
        ax.axvline(ref, color=PALETTE[1], lw=1.5, ls="--", label=ref_label)
        ax.legend(loc="lower right")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(title=title, xlabel=xlabel)
    fig.tight_layout()
    return fig
