"""Static figures from published_accuracy.json, for reports/papers.

WHY
---
The Artifact memo (see the session that produced this) is for a quick share;
this script produces the same underlying numbers as standalone PNG/PDF files
that can go straight into a slide deck or a manuscript, without depending on
a browser or a live link.

Reads accuracy/published_accuracy.json directly -- no pandas, no rasterio, no
dependency on the rest of the pipeline. Only matplotlib + numpy + stdlib json.

OUTPUT
------
figures/aci_accuracy_trend.png / .pdf
    National-mean ACI overall accuracy by year, crop classes vs
    non-agriculture land cover (the latter only from 2015, when AAFC started
    publishing it separately).

figures/copernicus_confusion_matrix.png / .pdf
    Copernicus CGLS-LC100 North America 2015 confusion matrix, re-aggregated
    to the project's 8-class scheme, row-normalized (each row reads as "of
    the pixels the map called this class, where did they really belong").

USAGE
-----
    python make_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "published_accuracy.json")

# -- palette: validated in the session that produced this (dataviz skill's
#    validate_palette.js), NOT the tool's own default -- picked to pair with
#    the project's report memo. Light-surface pair only; these figures are
#    static exports, not theme-aware pages.
INK = "#1c231d"
INK_SOFT = "#454c41"
MUTED = "#767a6c"
LINE = "#dedcce"
LINE_STRONG = "#c7c5b3"
PAPER = "#f6f5ee"
SURFACE = "#fcfcf8"
ACCENT = "#127a53"       # crop classes / diagonal
ACCENT_INK = "#0d5c3f"
AMBER = "#cc7a1c"        # non-agriculture land cover
AMBER_INK = "#9c5c12"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["IBM Plex Serif", "Georgia", "DejaVu Serif"],
    "text.color": INK,
    "axes.edgecolor": LINE_STRONG,
    "axes.labelcolor": INK_SOFT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": PAPER,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": PAPER,
})


def load():
    with open(DATA_PATH) as f:
        return json.load(f)


def fig_aci_trend(data, out_base):
    by_year = data["sources"]["aci"]["by_year"]
    years = sorted(int(y) for y in by_year)
    crop, nonag = [], []
    for y in years:
        rec = by_year[str(y)]
        c = [v["overall_accuracy_pct"] for v in rec["crop_classes"].values()
             if v.get("overall_accuracy_pct") is not None]
        n = [v["overall_accuracy_pct"] for v in rec["non_agriculture_land_cover"].values()
             if v.get("overall_accuracy_pct") is not None]
        crop.append(np.mean(c) if c else np.nan)
        nonag.append(np.mean(n) if n else np.nan)
    crop = np.array(crop)
    nonag = np.array(nonag)

    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=200)

    for y in [60, 70, 80, 90, 100]:
        ax.axhline(y, color=LINE, linewidth=0.8, zorder=0)

    ax.plot(years, crop, color=ACCENT, linewidth=2.2, marker="o",
            markersize=5, markerfacecolor=ACCENT, markeredgecolor=SURFACE,
            markeredgewidth=1, zorder=3, solid_capstyle="round",
            label="Crop classes (our class 0, and 1 by inheritance)")

    valid = ~np.isnan(nonag)
    ax.plot(np.array(years)[valid], nonag[valid], color=AMBER, linewidth=2.2,
            marker="o", markersize=5, markerfacecolor=AMBER,
            markeredgecolor=SURFACE, markeredgewidth=1, zorder=3,
            solid_capstyle="round",
            label="Non-agriculture land cover (classes 2,3,4,5,6,8, blended)")

    ax.axvline(2015, color=LINE_STRONG, linewidth=1, linestyle=(0, (2, 3)), zorder=1)
    ax.text(2015.15, 61.5, "non-ag split begins 2015", fontsize=8,
            color=MUTED, fontfamily="monospace")

    ax.annotate(f"{crop[-1]:.1f}%", (years[-1], crop[-1]),
                xytext=(8, 2), textcoords="offset points",
                fontsize=10, fontweight="bold", color=ACCENT_INK,
                fontfamily="monospace")
    ax.annotate(f"{nonag[-1]:.1f}%", (years[-1], nonag[-1]),
                xytext=(8, -10), textcoords="offset points",
                fontsize=10, fontweight="bold", color=AMBER_INK,
                fontfamily="monospace")

    ax.set_xlim(years[0] - 0.4, years[-1] + 1.6)
    ax.set_ylim(58, 100)
    ax.set_xticks(years[::3] + ([years[-1]] if years[-1] not in years[::3] else []))
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_yticklabels([f"{v}%" for v in [60, 70, 80, 90, 100]])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(LINE_STRONG)
    ax.tick_params(length=0)

    ax.legend(loc="upper left", frameon=False, fontsize=8.5,
              labelcolor=INK_SOFT, handlelength=1.6)

    fig.suptitle("ACI accuracy over time", fontsize=15, fontweight="bold",
                 color=INK, x=0.02, y=0.985, ha="left")
    fig.text(0.02, 0.935, "National mean of published per-province overall accuracy",
             fontsize=9.5, color=MUTED, fontstyle="italic", ha="left")

    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_base + ".png")
    fig.savefig(out_base + ".pdf")
    plt.close(fig)


def fig_copernicus_matrix(data, out_base):
    agg = data["sources"]["copernicus"]["aggregated_to_8class"]["north_america_2015"]
    classes = agg["classes"]
    names = data["class_scheme_8"]
    labels = [names[str(c)] for c in classes]
    M = np.array(agg["confusion_matrix_pct_area_rows_map_cols_reference"])
    row_sums = M.sum(axis=1, keepdims=True)
    norm = np.divide(M, row_sums, out=np.zeros_like(M), where=row_sums != 0) * 100

    fig, ax = plt.subplots(figsize=(7.2, 6.3), dpi=200)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "moss", ["#f3f2e9", "#cfe4d5", "#9bc9ac", "#5fa87e", "#2c7d54"])
    im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=100, aspect="equal")

    n = len(classes)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("reference (ground truth)", fontsize=10, labelpad=8)
    ax.set_ylabel("mapped (Copernicus said)", fontsize=10, labelpad=8)

    for i in range(n):
        for j in range(n):
            v = norm[i, j]
            if v == 0:
                continue
            txt_color = "white" if v >= 45 else INK
            weight = "bold" if i == j else "normal"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=9, color=txt_color, fontweight=weight,
                    fontfamily="monospace")
            if i == j:
                rect = mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                           fill=False, edgecolor=ACCENT,
                                           linewidth=2.2)
                ax.add_patch(rect)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=3)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("% of mapped-class area", fontsize=8.5, color=MUTED)
    cbar.ax.tick_params(labelsize=8, color=MUTED, labelcolor=MUTED)
    cbar.outline.set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.suptitle("Copernicus confusion, re-aggregated to our 8 classes",
                 fontsize=14, fontweight="bold", color=INK, x=0.02, y=0.99, ha="left")
    fig.text(0.02, 0.935,
             "North America, 2015 · row-normalized (% of that row's mapped area) · "
             "diagonal outlined = user's accuracy ·\nclasses 1 and 7 absent from "
             "Copernicus's legend",
             fontsize=8.5, color=MUTED, fontstyle="italic", ha="left", va="top")
    fig.savefig(out_base + ".png")
    fig.savefig(out_base + ".pdf")
    plt.close(fig)


def main():
    data = load()
    fig_aci_trend(data, os.path.join(HERE, "aci_accuracy_trend"))
    fig_copernicus_matrix(data, os.path.join(HERE, "copernicus_confusion_matrix"))
    for name in ["aci_accuracy_trend", "copernicus_confusion_matrix"]:
        for ext in ["png", "pdf"]:
            path = os.path.join(HERE, f"{name}.{ext}")
            print(f"wrote {path} ({os.path.getsize(path):,} bytes)")


if __name__ == "__main__":
    main()
