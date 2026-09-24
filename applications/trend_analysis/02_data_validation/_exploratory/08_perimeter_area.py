"""Cropland perimeter-to-area ratio per province, straight off the 30 m cube.

WHY THIS EXISTS
---------------
Every EO product overestimates provincial cropland against the Census, but not
by a constant factor: Nova Scotia and New Brunswick run ~2x while Manitoba and
Saskatchewan run ~1.1x. If that spread tracks FIELD GEOMETRY rather than
anything about the classifier, the bias is a mixed-pixel artifact -- boundary
pixels straddling field and hedgerow get called cropland whole -- and it is
predictable from the map itself instead of needing reference data.

For ACI 2021 the relationship is:

    EO/Census ratio = 1.00 + 1.07 * edges_per_pixel      (Spearman 0.79, p=0.006)

The intercept sitting on 1.00 is the whole point: extrapolated to zero
fragmentation -- infinitely large fields, no boundary -- the overestimate
vanishes. That is the signature of an edge effect, not of misclassified field
interiors.

WHAT IS MEASURED
----------------
Perimeter is counted in 4-connected pixel edges: every adjacent pair where one
pixel is cropland and the other is not contributes one edge, attributed to the
province of the CROPLAND pixel (which is what makes the split well defined
along a provincial boundary). Area is the cropland pixel count.

  Edges_per_pixel   perimeter per unit area, dimensionless. The comparison
                    metric. Scale-dependent in absolute terms, so only ever
                    compare values computed at the same resolution.
  Perim_km_per_ha   the same thing in physical units.
  Implied_field_px  4 / Edges_per_pixel -- the side length, in pixels, of a
                    square patch with that perimeter-to-area ratio. A rough
                    but interpretable "typical field width".

COST
----
One pass reads a full 88,260 x 199,751 layer plus the province grid -- roughly
35 GB off disk per product-year, several minutes each. Results are appended to
one CSV so runs can be accumulated incrementally rather than redone.

USAGE
-----
    # one product, one year
    python 08_perimeter_area.py --products lulc_aci --years 2021

    # everything available, in one go (hours -- run it in the background)
    python 08_perimeter_area.py --all

    # then correlate fragmentation against the Census overestimate
    python 08_perimeter_area.py --report
"""
from __future__ import annotations

import argparse
import os

import dask
import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

ZARR_30M = "/Volumes/Expansion/AGR_data/data/proc/canada_lulc_30m_v6.zarr"
CROPLAND = 0
MAXCODE = 6500
PIXEL_HA = 0.09
PIXEL_M = 30

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(HERE, "figs")
OUT_CSV = os.path.join(FIGS_DIR, "08_perimeter_area.csv")
PAIRS_CSV = os.path.join(FIGS_DIR, "06_eo_vs_census_cropland.csv")

PRUID = {10: "NL", 11: "PE", 12: "NS", 13: "NB", 24: "QC",
         35: "ON", 46: "MB", 47: "SK", 48: "AB", 59: "BC", 60: "YT"}
PROVINCE_NAMES = {
    "NL": "Newfoundland and Labrador", "PE": "Prince Edward Island",
    "NS": "Nova Scotia", "NB": "New Brunswick", "QC": "Quebec",
    "ON": "Ontario", "MB": "Manitoba", "SK": "Saskatchewan",
    "AB": "Alberta", "BC": "British Columbia", "YT": "Yukon",
}

# Cube variable -> the product name used in the 06_* comparison table.
VAR_TO_PRODUCT = {
    "lulc": "AAFC", "lulc_aci": "ACI", "lulc_nrcan": "NRCan",
    "lulc_copernicus": "Copernicus", "lulc_esri": "ESRI",
}


def measure(ds, var, year):
    """Cropland area and 4-connected edge count per province, one pass."""
    sel = ds.sel(time=year)
    lulc = sel[var].data
    prov = sel["province"].data.astype(np.int32)
    mask = (lulc == CROPLAND)

    # Province-coded tallies so a single bincount yields every province at once.
    area_counts = da.bincount(da.where(mask, prov, 0).ravel(), minlength=MAXCODE)

    # Each adjacency is tested from both sides so the edge lands on the
    # cropland pixel's province.
    edge_codes = [
        da.where(mask[:, :-1] & ~mask[:, 1:], prov[:, :-1], 0),
        da.where(~mask[:, :-1] & mask[:, 1:], prov[:, 1:], 0),
        da.where(mask[:-1, :] & ~mask[1:, :], prov[:-1, :], 0),
        da.where(~mask[:-1, :] & mask[1:, :], prov[1:, :], 0),
    ]
    edge_counts = sum(da.bincount(e.ravel(), minlength=MAXCODE)
                      for e in edge_codes)

    area, edges = da.compute(area_counts, edge_counts)

    rows = []
    for code, abbr in PRUID.items():
        a, e = int(area[code]), int(edges[code])
        if a == 0:
            continue
        rows.append({
            "Product": VAR_TO_PRODUCT.get(var, var),
            "Variable": var,
            "Year": int(year),
            "Province": abbr,
            "Province_Name": PROVINCE_NAMES[abbr],
            "Cropland_Mha": a * PIXEL_HA / 1e6,
            "Edges_per_pixel": e / a,
            "Perim_km_per_ha": (e * PIXEL_M / 1000) / (a * PIXEL_HA),
            "Implied_field_px": 4.0 / (e / a) if e else np.nan,
            "Implied_field_m": 4.0 / (e / a) * PIXEL_M if e else np.nan,
        })
    return pd.DataFrame(rows)


def run(products, years, workers):
    dask.config.set(scheduler="threads", num_workers=workers)
    if not os.path.exists(ZARR_30M):
        raise SystemExit(f"Cube not found: {ZARR_30M}\n"
                         f"Is the external drive mounted?")
    ds = xr.open_zarr(ZARR_30M, mask_and_scale=False)
    store_years = [int(v) for v in ds.time.values]

    done = set()
    if os.path.exists(OUT_CSV):
        prev = pd.read_csv(OUT_CSV)
        done = set(zip(prev["Variable"], prev["Year"]))

    todo = [(v, y) for v in products for y in years
            if v in ds.data_vars and y in store_years and (v, y) not in done]
    skipped = [(v, y) for v in products for y in years
               if (v, y) in done]
    if skipped:
        print(f"already measured, skipping {len(skipped)}: "
              f"{sorted({v for v, _ in skipped})}")
    if not todo:
        print("nothing left to measure.")
        return

    print(f"{len(todo)} product-years to measure, ~35 GB read each\n")
    for i, (var, year) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {var} {year} ...", flush=True)
        df = measure(ds, var, year)
        header = not os.path.exists(OUT_CSV)
        df.to_csv(OUT_CSV, mode="a", header=header, index=False)
        print(df[["Province", "Cropland_Mha", "Edges_per_pixel",
                  "Implied_field_m"]].round(3).to_string(index=False))
        print()
    print(f"appended to {OUT_CSV}")


def report():
    """Does fragmentation predict the Census overestimate?"""
    from scipy import stats

    if not os.path.exists(OUT_CSV):
        raise SystemExit(f"{OUT_CSV} not found -- run a measurement first.")
    frag = pd.read_csv(OUT_CSV)
    pairs = pd.read_csv(PAIRS_CSV)

    census = pairs[pairs["Source"] == "Census: crop + fallow + tame pasture"]
    census = census[["Province_Name", "Year", "Area_Mha"]].rename(
        columns={"Area_Mha": "Census_Mha", "Year": "Census_Year"})

    print("=" * 74)
    print("FRAGMENTATION vs CENSUS OVERESTIMATE")
    print("reference: Census crop + fallow + tame pasture")
    print("=" * 74)

    for (prod, year), g in frag.groupby(["Product", "Year"]):
        eo = pairs[(pairs["Source"] == prod) & (pairs["Year"] == year)]
        eo = eo[["Province_Name", "Area_Mha"]].rename(
            columns={"Area_Mha": "EO_Mha"})
        # Nearest census year within 2 -- census runs every 5 years.
        cy = min(census["Census_Year"].unique(),
                 key=lambda c: abs(c - year))
        if abs(cy - year) > 2:
            continue
        c = census[census["Census_Year"] == cy]
        m = g.merge(eo, on="Province_Name").merge(c, on="Province_Name")
        if len(m) < 5:
            continue
        m["Ratio"] = m["EO_Mha"] / m["Census_Mha"]

        r, p = stats.pearsonr(m["Edges_per_pixel"], m["Ratio"])
        rs, ps = stats.spearmanr(m["Edges_per_pixel"], m["Ratio"])
        sl, ic, rv, _, _ = stats.linregress(m["Edges_per_pixel"], m["Ratio"])
        print(f"\n{prod} {year}  (vs Census {cy}, n={len(m)})")
        print(f"   Pearson r={r:+.3f} p={p:.4f}   Spearman r={rs:+.3f} p={ps:.4f}")
        print(f"   ratio = {ic:.3f} + {sl:.3f} * edges_per_pixel   R2={rv**2:.3f}")
        print(f"   -> at zero fragmentation the product would sit at {ic:.3f}x "
              f"the Census")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--products", nargs="+", default=["lulc_aci"],
                    choices=list(VAR_TO_PRODUCT))
    ap.add_argument("--years", nargs="+", type=int, default=[2021])
    ap.add_argument("--all", action="store_true",
                    help="Every product at every year it exists (hours)")
    ap.add_argument("--census-years", action="store_true",
                    help="Every product at 2011/2016/2021 only")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report", action="store_true",
                    help="Correlate existing measurements against the Census")
    a = ap.parse_args()

    os.makedirs(FIGS_DIR, exist_ok=True)

    if a.report:
        report()
        return

    products, years = a.products, a.years
    if a.all:
        products = list(VAR_TO_PRODUCT)
        years = list(range(2000, 2026))
    elif a.census_years:
        products = list(VAR_TO_PRODUCT)
        years = [2011, 2016, 2021]

    run(products, years, a.workers)


if __name__ == "__main__":
    main()
