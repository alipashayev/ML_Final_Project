"""Paper-quality versions of the phase-1 EDA figures (class balance, boxplots, correlations)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src import config as C
from src import plotting as P
from src.data import load_dataframe


def run() -> None:
    """Create fig01-fig03 from the full dataset (no modelling involved)."""
    df = load_dataframe()

    # fig01: class distribution (single series -> one colour, direct labels, no legend).
    counts = df[C.LABEL_COL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(P.ONE_COL, 1.9))
    ax.bar(C.CLASS_NAMES, counts.values, color=P.CLASS_COLORS[0], width=0.6)
    for i, n in enumerate(counts.values):
        ax.text(i, n + 80, f"{n}", ha="center", va="bottom", fontsize=7, color=P.TEXT)
    ax.set_ylabel("Samples")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="x", visible=False)
    P.save_fig(fig, "fig01_class_distribution")

    # fig02: per-feature boxplots by class; whiskers span the full min-max range
    # so the hard per-class bounds of the synthetic generator are visible.
    fig, axes = plt.subplots(2, 4, figsize=(P.TWO_COL, 3.4), sharey=True)
    for ax, feat in zip(axes.flat, C.FEATURES):
        data = [df.loc[df[C.LABEL_COL] == c, feat] for c in range(len(C.CLASS_NAMES))]
        bp = ax.boxplot(data, whis=(0, 100), widths=0.55, patch_artist=True,
                        medianprops={"color": P.TEXT, "linewidth": 1})
        for patch, col in zip(bp["boxes"], P.CLASS_COLORS):
            patch.set(facecolor=col, alpha=0.55, edgecolor=P.NEUTRAL, linewidth=0.6)
        for key in ("whiskers", "caps"):
            for line in bp[key]:
                line.set(color=P.NEUTRAL, linewidth=0.6)
        ax.set_xticks(range(1, 5), C.CLASS_NAMES, rotation=30)
        ax.set_title(C.SHORT[feat] + (" (no signal)" if feat in C.NON_INFORMATIVE else ""))
        ax.grid(axis="x", visible=False)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.0, 0.5, "Box: quartiles\nWhiskers: min-max\nAll features are\nmin-max scaled to [0, 1]",
                       fontsize=7, color=P.MUTED, va="center")
    for ax in axes[:, 0]:
        ax.set_ylabel("Scaled value")
    fig.tight_layout()
    P.save_fig(fig, "fig02_feature_boxplots")

    # fig03: correlation heatmap of the features (label omitted: it is nominal).
    corr = df[C.FEATURES].corr().to_numpy()
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#ec4647"])
    fig, ax = plt.subplots(figsize=(P.ONE_COL, 3.0))
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    names = [C.SHORT[f] for f in C.FEATURES]
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr[i, j]) > 0.6 else P.TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pearson r")
    cb.outline.set_visible(False)
    P.save_fig(fig, "fig03_correlation_heatmap")
    print("Saved fig01-fig03 (EDA).")
