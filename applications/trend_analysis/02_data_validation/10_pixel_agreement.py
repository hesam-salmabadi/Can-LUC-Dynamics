"""Pixel-by-pixel agreement between the land cover products.

WHY THIS AND NOT THE AREA COMPARISON
------------------------------------
The pairwise panel in 07_product_intercomparison.py compares provincial area
TOTALS. That is a weak test of whether two products are independent: they can
report identical hectares for a province while disagreeing about every field in
it, because one product's false positives can cancel another's false negatives
in a sum. Agreement on totals is necessary for the products to be saying the
same thing, but nowhere near sufficient.

This compares the maps cell by cell, which is the question actually being asked
when we ask whether five products are five pieces of evidence or fewer.

WHAT IS REPORTED
----------------
For each pair, on their latest common year, over all pixels both observe:

  overall_agree   fraction of pixels given the same class by both products.
                  Dominated by forest and water, which are easy and cover most
                  of Canada, so it is always high and discriminates poorly.

  cropland_iou    intersection over union for cropland: of all pixels either
                  product calls cropland, the fraction both do. This is the
                  number that matters here. It cannot be inflated by offsetting
                  errors the way an area total can, and it collapses when two
                  products put cropland in different places even if they agree
                  on how much there is.

  cropland_a/b    each product's cropland pixel count, so the IoU can be read
                  against how much each is claiming.

COMMON FOOTPRINT
----------------
All pairs are evaluated on ONE mask: pixels inside the ten provinces that every
one of the five products observes. Without this each pair sits on a different
extent and the numbers cannot be compared. ACI, AAFC and NRCan carry nodata
outside the agricultural extent, so a pair drawn from those three covers only
southern Canada, while Copernicus and ESRI cover the whole country including
the northern territories -- the first version of this script reported Copernicus
holding 39.7 Mha of cropland when paired with ACI and 92.8 Mha when paired with
ESRI, which is the same product measured over two different countries.

Run at 100 m: the comparison is of spatial coincidence, and the same conclusion
at 30 m would cost ten times the I/O for a number that would differ only at the
field edges.
"""
from __future__ import annotations

import argparse
import itertools
import os

import dask
import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

ZARR_100M = "/Volumes/Expansion/AGR_data/data/proc/canada_lulc_100m_v6.zarr"
CROPLAND = 0
NODATA = -9999

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(HERE, "figs")
OUT_CSV = os.path.join(FIGS_DIR, "10_pixel_agreement.csv")

VARS = {
    "AAFC": ("lulc", [2000, 2005, 2010, 2015, 2020]),
    "ACI": ("lulc_aci", list(range(2011, 2026))),
    "NRCan": ("lulc_nrcan", [2010, 2015, 2020]),
    "Copernicus": ("lulc_copernicus", list(range(2015, 2020))),
    "ESRI": ("lulc_esri", list(range(2017, 2026))),
}
ORDER = list(VARS)


TARGET_YEAR = 2020


def year_for(product):
    """The vintage each product contributes to the 2020 comparison.

    Pinning one year matters. Choosing each pair's latest common year instead
    put NRCan against Copernicus at 2015 and ACI against ESRI at 2025, so two
    products could appear less alike merely because their maps were a decade
    apart. All five are compared at 2020, which four of them publish directly.
    Copernicus ends in 2019 and contributes that vintage; the substitution is
    reported in the output rather than hidden, and one year of drift is small
    against the decade it replaces.
    """
    years = VARS[product][1]
    return TARGET_YEAR if TARGET_YEAR in years else max(years)


PRUIDS = [10, 11, 12, 13, 24, 35, 46, 47, 48, 59]


def common_mask(ds):
    """Pixels in the ten provinces that all five products observe.

    Each product is checked at the vintage it contributes to the comparison:
    2020 for four of them, 2019 for Copernicus.
    """
    prov = ds["province"].data
    m = da.zeros(prov.shape, dtype=bool)
    for code in PRUIDS:
        m = m | (prov == code)
    for name in VARS:
        m = m & (ds[VARS[name][0]].sel(time=year_for(name)).data != NODATA)
    return m


def compare(ds, a, b, mask):
    ya, yb = year_for(a), year_for(b)
    A = ds[VARS[a][0]].sel(time=ya).data
    B = ds[VARS[b][0]].sel(time=yb).data

    both = mask & (A != NODATA) & (B != NODATA)
    ca, cb = (A == CROPLAND) & both, (B == CROPLAND) & both

    n_both = both.sum()
    same = ((A == B) & both).sum()
    inter = (ca & cb).sum()
    union = ((ca | cb) & both).sum()
    na, nb = ca.sum(), cb.sum()

    n_both, same, inter, union, na, nb = dask.compute(
        n_both, same, inter, union, na, nb)

    return {
        "A": a, "B": b, "Year_A": int(ya), "Year_B": int(yb),
        "n_observed_Mpx": int(n_both) / 1e6,
        "overall_agree_pct": 100.0 * same / n_both if n_both else np.nan,
        "cropland_iou_pct": 100.0 * inter / union if union else np.nan,
        # A 100 m pixel is exactly 1 ha, so the pixel count IS the area in
        # hectares; Mha is therefore count / 1e6, not / 1e4.
        "cropland_A_Mha": int(na) / 1e6,
        "cropland_B_Mha": int(nb) / 1e6,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    dask.config.set(scheduler="threads", num_workers=a.workers)
    if not os.path.exists(ZARR_100M):
        raise SystemExit(f"Cube not found: {ZARR_100M}")
    ds = xr.open_zarr(ZARR_100M, mask_and_scale=False)
    os.makedirs(FIGS_DIR, exist_ok=True)

    print("building the common footprint (ten provinces, observed by all five)...")
    mask = common_mask(ds).persist()
    print(f"  {int(mask.sum().compute())/1e6:.1f} Mpx in the common footprint\n")

    rows = []
    pairs = [(x, y) for x, y in itertools.combinations(ORDER, 2)]
    for i, (x, y) in enumerate(pairs, 1):
        print(f"[{i}/{len(pairs)}] {x} ({year_for(x)}) vs {y} ({year_for(y)}) ...",
              flush=True)
        r = compare(ds, x, y, mask)
        rows.append(r)
        print(f"      overall {r['overall_agree_pct']:.1f}%   "
              f"cropland IoU {r['cropland_iou_pct']:.1f}%   "
              f"({x} {r['cropland_A_Mha']:.1f} Mha vs {y} {r['cropland_B_Mha']:.1f} Mha)",
              flush=True)

    df = pd.DataFrame(rows).sort_values("cropland_iou_pct", ascending=False)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n{df.round(1).to_string(index=False)}")
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
