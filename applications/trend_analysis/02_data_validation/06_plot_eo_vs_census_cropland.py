"""Plot cropland area from every EO product against the Census of Agriculture,
per province and for Canada as a whole.

EO side
-------
LULC_Class 0 (Cropland). ACI 122 Pasture/Forage was folded into class 0
upstream, so class 0 is the single "agriculture" class on the satellite side.

Census side -- THREE definitions, deliberately
----------------------------------------------
The satellite class does not map cleanly onto one Census category, so the
Census is drawn as a BAND rather than a single truth line. Ordered narrowest
to broadest, and inked dark to light to match:

  cropland = cropland alone, as reported

  narrow  = cropland + summerfallow
            Summerfallow is cultivated land left unsown for a season. It sits
            inside the field boundary and the EO maps see it, so leaving it out
            understates the Census. Material in the Prairies, ~zero elsewhere.

  broad   = cropland + summerfallow + tame/seeded pasture
            Tame pasture is seeded, managed forage. Because ACI 122
            (Pasture/Forages) was merged into EO class 0, this is the closer
            like-for-like comparison for ACI-derived products -- but it also
            sweeps in grazing land that some EO products call grassland.

A product sitting between the narrowest and broadest lines is consistent with
the Census under at least one reasonable definition. One above the broad line
is mapping more cropland than the Census finds improved farmland.

Resolution
----------
EO products here are read at 100 m. The Census has no resolution -- it is an
enumeration of farm returns, not a raster -- so the comparison is of hectares
against hectares. The 30 m and 100 m EO tables agree on cropland area to three
decimal places, so the choice of EO grid does not drive any result here.

Outputs
-------
figs/06_eo_vs_census_cropland.png          per-province panels
figs/06_eo_vs_census_cropland_canada.png   national totals
figs/06_eo_vs_census_cropland.csv          the merged table behind both
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 10,
    'axes.linewidth': 1.0,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
})

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA_DIR = os.path.join(REPO, "applications", "trend_analysis",
                        "01_area_extraction", "outputs")
CENSUS_CSV = os.path.join(DATA_DIR, "area_stats_census_agr.csv")
FIGS_DIR = os.path.join(HERE, "figs")

CROPLAND_CLASS = 0

PROVINCE_NAMES = {
    10: "Newfoundland and Labrador", 11: "Prince Edward Island",
    12: "Nova Scotia", 13: "New Brunswick",
    24: "Quebec", 35: "Ontario",
    46: "Manitoba", 47: "Saskatchewan",
    48: "Alberta", 59: "British Columbia",
}

# Fixed order, fixed colours -- a product keeps its hue no matter which others
# are present in a panel. Colours validated colourblind-safe; the marker shape
# is a second, redundant channel so identity never rests on colour alone.
EO_PRODUCTS = [
    ("AAFC",       "area_stats_lulc_100m.csv",            "#D55E00", "o"),
    ("ACI",        "area_stats_lulc_aci_100m.csv",        "#E69F00", "s"),
    ("NRCan",      "area_stats_lulc_nrcan_100m.csv",      "#0072B2", "^"),
    ("Copernicus", "area_stats_lulc_copernicus_100m.csv", "#CC79A7", "D"),
    ("ESRI",       "area_stats_lulc_esri_100m.csv",       "#56B4E9", "v"),
]

# Reference series wear neutral ink, not categorical hues, so they read as
# "the yardstick" rather than as two more products.
# Ordered narrowest -> broadest, and inked dark -> light to match: the darker
# the line, the tighter the definition of "agriculture" behind it.
CENSUS_SERIES = [
    ("Census: cropland",
     ["census_agr_cropland"],
     "#111111", "o", "-", 7),
    ("Census: crop + fallow",
     ["census_agr_cropland", "census_agr_summerfallow"],
     "#555555", "*", "--", 13),
    ("Census: crop + fallow + tame pasture",
     ["census_agr_cropland", "census_agr_summerfallow", "census_agr_tame"],
     "#999999", "P", ":", 9),
]
# Deliberately NOT plotted: census_agr_total (all land in census farms). It
# adds "other" -- unimproved natural pasture, farm woodland, wetland, yards --
# roughly 20 Mha nationally that no EO product would call cropland, so it
# stretches the axis without bounding anything useful.


def load_eo(path, source):
    if not os.path.exists(path):
        print(f"[skip] {os.path.basename(path)} not found")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df[df["LULC_Class"] == CROPLAND_CLASS]
    agg = df.groupby(["Year", "Province"])["Area_Hectares"].sum().reset_index()
    agg["Source"] = source
    agg["Area_Mha"] = agg["Area_Hectares"] / 1e6
    return agg


def load_census(path, label, products):
    if not os.path.exists(path):
        raise SystemExit(f"Census file not found: {path}")
    df = pd.read_csv(path)
    df = df[df["LULC_Product"].isin(products)]
    agg = df.groupby(["Year", "Province"])["Area_Hectares"].sum().reset_index()
    agg["Source"] = label
    agg["Area_Mha"] = agg["Area_Hectares"] / 1e6
    return agg


def draw_series(ax, sub, markersize_scale=1.0):
    """Every EO product then every Census line, in fixed order, onto one axes."""
    for name, _, color, marker in EO_PRODUCTS:
        s = sub[sub["Source"] == name].sort_values("Year")
        if s.empty:
            continue
        ax.plot(s["Year"], s["Area_Mha"], color=color, marker=marker,
                linewidth=2, markersize=5 * markersize_scale, label=name)

    for label, _, color, marker, ls, ms in CENSUS_SERIES:
        c = sub[sub["Source"] == label].sort_values("Year")
        if c.empty:
            continue
        ax.plot(c["Year"], c["Area_Mha"], color=color, marker=marker,
                linewidth=2.5, markersize=ms * markersize_scale, linestyle=ls,
                label=label, zorder=5)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="-", alpha=0.3)
    ax.xaxis.grid(False)
    ax.set_ylim(bottom=0)


def figure_legend(fig, axes, y=-0.04):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    ncol = min(len(labels), 4)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=ncol, frameon=False)


def plot_provinces(combined):
    provinces = [p for p in PROVINCE_NAMES.values()
                 if p in set(combined["Province_Name"])]
    cols = 3
    rows = -(-len(provinces) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.4 * rows), sharex=True)
    axes = axes.flatten()

    for i, prov in enumerate(provinces):
        ax = axes[i]
        draw_series(ax, combined[combined["Province_Name"] == prov])
        ax.set_title(prov, fontweight="bold", pad=8)
        style_axes(ax)
        if i % cols == 0:
            ax.set_ylabel("Cropland area (Mha)", fontweight="bold")

    for j in range(len(provinces), len(axes)):
        fig.delaxes(axes[j])

    figure_legend(fig, axes[:len(provinces)])
    fig.suptitle("Cropland area by province: EO products vs Census of Agriculture",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = os.path.join(FIGS_DIR, "06_eo_vs_census_cropland.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def plot_canada(combined):
    """National totals: sum the ten provinces.

    Only province-years that a source actually covers are summed, so a national
    total is only comparable across years where the source's coverage is
    constant. Coverage is printed alongside so a partial year is visible rather
    than silently reading as a drop.
    """
    national = (combined.groupby(["Source", "Year"])
                .agg(Area_Mha=("Area_Mha", "sum"),
                     N_Provinces=("Province", "nunique"))
                .reset_index())

    fig, ax = plt.subplots(figsize=(11, 6.5))
    draw_series(ax, national, markersize_scale=1.3)
    style_axes(ax)

    # Every series sits between ~38 and ~51 Mha, so a zero baseline would
    # compress the entire disagreement -- which is the subject of the chart --
    # into the top fifth of the panel. Lines encode position, not length, so a
    # non-zero baseline is legitimate here in a way it would not be for bars.
    lo, hi = national["Area_Mha"].min(), national["Area_Mha"].max()
    pad = (hi - lo) * 0.12
    ax.set_ylim(lo - pad, hi + pad)

    ax.set_ylabel("Cropland area (Mha)", fontweight="bold")
    ax.set_xlabel("Year", fontweight="bold")
    ax.set_title("Canada: cropland area, EO products vs Census of Agriculture\n"
                 "(sum of the ten provinces)",
                 fontweight="bold", pad=12)
    figure_legend(fig, [ax], y=-0.12)
    plt.tight_layout()

    path = os.path.join(FIGS_DIR, "06_eo_vs_census_cropland_canada.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nNational coverage (provinces summed per source-year):")
    for src in national["Source"].unique():
        s = national[national["Source"] == src]
        counts = sorted(set(s["N_Provinces"]))
        flag = "" if counts == [10] else "   <-- INCOMPLETE in some years"
        print(f"  {src:<38} provinces per year: {counts}{flag}")

    return path, national


def main():
    os.makedirs(FIGS_DIR, exist_ok=True)

    frames = [load_eo(os.path.join(DATA_DIR, fname), name)
              for name, fname, _, _ in EO_PRODUCTS]
    frames += [load_census(CENSUS_CSV, label, products)
               for label, products, _, _, _, _ in CENSUS_SERIES]
    combined = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    combined = combined[combined["Year"].between(2000, 2025)]
    combined["Province_Name"] = combined["Province"].map(PROVINCE_NAMES)
    combined = combined[combined["Province_Name"].notna()]

    table_path = os.path.join(FIGS_DIR, "06_eo_vs_census_cropland.csv")
    (combined[["Year", "Province", "Province_Name", "Source", "Area_Mha"]]
     .sort_values(["Province_Name", "Source", "Year"])
     .to_csv(table_path, index=False))

    prov_path = plot_provinces(combined)
    canada_path, national = plot_canada(combined)

    national_path = os.path.join(FIGS_DIR, "06_eo_vs_census_cropland_canada.csv")
    national.to_csv(national_path, index=False)

    print(f"\nSaved provincial figure: {prov_path}")
    print(f"Saved national figure:   {canada_path}")
    print(f"Saved tables:            {table_path}")
    print(f"                         {national_path}")


if __name__ == "__main__":
    main()
