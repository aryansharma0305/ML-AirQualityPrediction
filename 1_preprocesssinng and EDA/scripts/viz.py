"""One plotting style for every figure in stages 1-2 (validated reference palette, light mode)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#b3262a"])
# Season colours follow the entity, never its rank.
SEASON_COLOR = {"Winter": CAT[0], "Pre-monsoon": CAT[1], "Monsoon": CAT[2], "Post-monsoon": CAT[3]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.labelsize": 10, "legend.frameon": False,
    "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 4, "font.size": 10,
    "axes.prop_cycle": matplotlib.cycler(color=CAT), "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def finish(fig, path, note=None):
    if note:
        fig.text(0.0, -0.02, note, fontsize=8, color=TEXT2, ha="left", va="top", wrap=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def end_label(ax, x, y, text, color=TEXT, dx=4):
    """Direct label at a line's end, in text ink (identity comes from the adjacent mark)."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center", fontsize=8.5, color=color)
