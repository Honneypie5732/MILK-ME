# -*- coding: utf-8 -*-
"""
plot_confusion.py
================================================================================
Draw the three 5x5 confusion matrices (MILK-ME / without-ME / MaE) as heatmaps.

Outputs:
    confusion_raw.png      raw counts, with row percentage in each cell
    confusion_rownorm.png  row-normalized (each row sums to 100%)

Labels 1-5 follow the 5-point hedonic scale (1 = extremely disliked,
3 = neutral, 5 = extremely liked). Rows = true rating, columns = predicted.

Run (in your ML env with matplotlib/numpy):
    python plot_confusion.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASS_LABELS = ["1", "2", "3", "4", "5"]

# rows = true class, cols = predicted class (values 0..4 -> labels 1..5)
CM = {
    "MILK-ME":    np.array([[13, 5, 7, 13, 5],
                            [2, 68, 13, 26, 16],
                            [0, 13, 107, 43, 18],
                            [1, 9, 16, 295, 43],
                            [3, 11, 18, 52, 234]], dtype=float),
    "without-ME": np.array([[16, 4, 4, 14, 5],
                            [5, 68, 12, 22, 18],
                            [3, 13, 101, 34, 30],
                            [2, 9, 18, 54, 235]], dtype=float),
    "MaE":        np.array([[6, 3, 7, 15, 12],
                            [2, 49, 18, 35, 21],
                            [1, 4, 94, 56, 26],
                            [1, 8, 28, 278, 49],
                            [0, 10, 18, 56, 234]], dtype=float),
}
METHOD_ORDER = ["MILK-ME", "without-ME", "MaE"]


def draw_heatmap(ax, cm, cmap, vmin, vmax, text_mode, title):
    im = ax.imshow(cm, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASS_LABELS)
    ax.set_yticks(range(5)); ax.set_yticklabels(CLASS_LABELS)
    ax.set_xlabel("Predicted rating", fontsize=10)
    ax.set_ylabel("True rating", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.grid(False)

    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(5):
        for j in range(5):
            if text_mode == "raw":
                pct = cm[i, j] / row_sums[i, 0] * 100 if row_sums[i, 0] > 0 else 0
                txt = f"{int(cm[i, j])}\n({pct:.0f}%)"
                color = "white" if cm[i, j] > 0.55 * vmax else "black"
            else:  # row-normalized
                frac = cm[i, j] / row_sums[i, 0] if row_sums[i, 0] > 0 else 0
                txt = f"{frac * 100:.0f}%"
                color = "white" if frac > 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    return im


def plot_figure(text_mode, out_path, title_suffix):
    # dedicated GridSpec slot for the colorbar so it never overlaps a heatmap
    fig = plt.figure(figsize=(15.5, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.045])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax = fig.add_subplot(gs[0, 3])

    if text_mode == "raw":
        cmap, vmin, vmax = "Blues", 0.0, 300.0
    else:
        cmap, vmin, vmax = "viridis", 0.0, 1.0

    for ax, name in zip(axes, METHOD_ORDER):
        im = draw_heatmap(ax, CM[name], cmap, vmin, vmax, text_mode, name)

    cbar = fig.colorbar(im, cax=cax)
    if text_mode == "raw":
        cbar.set_label("Number of videos")
    else:
        cbar.set_label("Fraction of true class")
    fig.suptitle(title_suffix, fontsize=12)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print("saved", out_path)


def main():
    plot_figure("raw", "confusion_raw.png",
                "Confusion matrices (raw counts; row percentage in parentheses)")
    plot_figure("rownorm", "confusion_rownorm.png",
                "Confusion matrices (row-normalized)")


if __name__ == "__main__":
    main()
