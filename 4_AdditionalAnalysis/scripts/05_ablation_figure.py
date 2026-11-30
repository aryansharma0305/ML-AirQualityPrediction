"""Figure for analysis A: MAE change of every variant vs the full 80-feature model, for every family."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common4 as K
from common4 import B
from viz import TEXT, TEXT2

ORDER = ["- Pollutant history", "- Meteorology", "- Calendar", "- Fires", "- Neighbour stations", "- Missingness", "- Station location",
         "all 110 candidates", "top 40 only", "PCA (42 components)", "+ target-hour weather"]


def main():
    a = pd.read_csv(K.RESULTS / "ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, split, title in [(axes[0], "val", "2019 validation"), (axes[1], "test", "2020 test")]:
        t = a.pivot_table(index="variant", columns="model", values=f"{split}_MAE_change").reindex(ORDER)[B.ORDER]
        shown = t.clip(-3, 3)
        im = ax.imshow(shown.values, cmap=B.V.DIV, vmin=-3, vmax=3, aspect="auto")
        ax.set_xticks(range(len(t.columns)), t.columns, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(t.index)), t.index)
        ax.grid(False)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.iloc[i, j]
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 2.2 else TEXT)
        ax.axhline(6.5, color=TEXT2, linewidth=0.8)
        ax.axhline(9.5, color=TEXT2, linewidth=0.8)
        ax.set_title(title)
    fig.suptitle("Ablation: MAE change vs the full 80-feature model (µg/m³)", x=0.02, ha="left", fontweight="bold")
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("µg/m³ (red = worse, blue = better; clipped at ±3)", color=TEXT2)
    B.V.finish(fig, K.FIG / "ablation.png", "Rows 1-7: one feature family removed. Rows 8-10: feature-selection and PCA alternatives. "
               "Last row: adding the TRUE weather at the target hour (a perfect weather forecast) - not a legitimate input, an upper bound.")


if __name__ == "__main__":
    main()
