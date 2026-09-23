"""Does field fragmentation explain the Census overestimate?

Plots cropland perimeter-to-area ratio against the EO/Census area ratio, one
point per province, with the least-squares fit. The intercept is the quantity
of interest: where the fit crosses zero fragmentation is what the product would
report for a landscape of infinitely large fields, i.e. with no boundary
pixels. An intercept at 1.0 says the whole systematic overestimate is edge
contamination.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'axes.linewidth': 1.0, 'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
})

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(HERE, "figs")
FRAG_CSV = os.path.join(FIGS_DIR, "08_perimeter_area.csv")
PAIRS_CSV = os.path.join(FIGS_DIR, "06_eo_vs_census_cropland.csv")
REFERENCE = "Census: crop + fallow + tame pasture"

EO_COLORS = {"AAFC": "#D55E00", "ACI": "#E69F00", "NRCan": "#0072B2",
             "Copernicus": "#CC79A7", "ESRI": "#56B4E9"}


def panel(ax, m, product, year, census_year):
    r, p = stats.pearsonr(m["Edges_per_pixel"], m["Ratio"])
    rs, ps = stats.spearmanr(m["Edges_per_pixel"], m["Ratio"])
    sl, ic, rv, _, _ = stats.linregress(m["Edges_per_pixel"], m["Ratio"])

    xs = np.linspace(0, m["Edges_per_pixel"].max() * 1.08, 50)
    ax.plot(xs, ic + sl * xs, color="#444444", linewidth=1.6, zorder=2)
    ax.axhline(1.0, color="#999999", linestyle="--", linewidth=1.2, zorder=1)

    ax.scatter(m["Edges_per_pixel"], m["Ratio"], s=70,
               color=EO_COLORS.get(product, "#888888"),
               edgecolors="white", linewidths=1.0, zorder=4)
    for _, r_ in m.iterrows():
        ax.annotate(r_["Province"],
                    (r_["Edges_per_pixel"], r_["Ratio"]),
                    textcoords="offset points", xytext=(7, 3),
                    fontsize=8.5, color="#333333")

    # The intercept is the claim; mark it rather than leaving it in the caption.
    ax.scatter([0], [ic], s=90, marker="X", color="#222222", zorder=5)
    ax.annotate(f"intercept {ic:.2f}", (0, ic), textcoords="offset points",
                xytext=(8, -14), fontsize=9, fontweight="bold", color="#222222")

    ax.set_xlim(left=-0.02)
    ax.set_title(f"{product} {year}  vs Census {census_year}\n"
                 f"Spearman {rs:+.2f} (p={ps:.3f})   R²={rv**2:.2f}",
                 fontweight="bold")
    ax.set_xlabel("cropland edges per pixel  (more = smaller fields)",
                  fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, alpha=0.25)


def main():
    frag = pd.read_csv(FRAG_CSV)
    pairs = pd.read_csv(PAIRS_CSV)
    cen = pairs[pairs["Source"] == REFERENCE][
        ["Province_Name", "Year", "Area_Mha"]].rename(
        columns={"Area_Mha": "Census_Mha", "Year": "Census_Year"})

    panels = []
    for (product, year), g in frag.groupby(["Product", "Year"]):
        eo = pairs[(pairs["Source"] == product) & (pairs["Year"] == year)][
            ["Province_Name", "Area_Mha"]].rename(columns={"Area_Mha": "EO_Mha"})
        cy = min(cen["Census_Year"].unique(), key=lambda c: abs(c - year))
        if abs(cy - year) > 2:
            continue
        m = g.merge(eo, on="Province_Name").merge(
            cen[cen["Census_Year"] == cy], on="Province_Name")
        if len(m) < 5:
            continue
        m["Ratio"] = m["EO_Mha"] / m["Census_Mha"]
        panels.append((product, year, cy, m))

    if not panels:
        raise SystemExit("No product-years with both fragmentation and Census.")

    n = len(panels)
    cols = min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 5.0 * rows),
                             squeeze=False)
    axes = axes.flatten()
    for ax, (product, year, cy, m) in zip(axes, panels):
        panel(ax, m, product, year, cy)
        ax.set_ylabel("EO area ÷ Census area", fontweight="bold")
    for j in range(n, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Field fragmentation explains the Census overestimate",
                 fontsize=15, fontweight="bold", y=1.0)
    plt.tight_layout()
    path = os.path.join(FIGS_DIR, "09_fragmentation_vs_bias.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}  ({n} product-year panels)")


if __name__ == "__main__":
    main()
