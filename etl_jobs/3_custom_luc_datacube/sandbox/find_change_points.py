"""Find pixels that CHANGED class between two AAFC vintages, ready to plot.

AAFC publishes land use for 2000, 2005, 2010, 2015 and 2020 on the same grid.
Comparing two of them tells you exactly where the land changed, and what it
changed into. This script does that over whatever tiles you have features for,
samples a balanced set of each transition, and writes a CSV that
extract_points.py can consume directly.

The point of it: a forest-to-urban pixel should show a clear, permanent drop in
NDVI and a rise in built-up index somewhere between the two dates. If it does,
the cube is measuring real land-use change and not just noise. If it doesn't,
that is worth knowing before training anything.

PURE PIXELS ONLY (default)
--------------------------
A pixel that changed right on a boundary is usually a mixed pixel -- half road,
half field -- and its time series is mush. By default a pixel is only kept if
its whole 3x3 neighbourhood holds the SAME class in the earlier year AND the
same class in the later year. That throws away most candidates and keeps the
ones whose trajectory means something. Pass --no-pure to disable.

Usage:
    # what changed between 2010 and 2020 in the Toronto tiles?
    python sandbox/find_change_points.py --from-year 2010 --to-year 2020 \
        --tile-ids R022C038 R022C039 R022C040 R023C038 R023C039 R023C040 \
        --out change_points.csv

    # then
    python extract_points.py --points sandbox/change_points.csv --out change.parquet
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from CONFIG import REFERENCE_RASTER, TARGET_CRS, TARGET_RESOLUTION_M
from utils.grid import get_master_grid, tile_window
from verify_label_codes import CLASS_NAMES, lut_for  # the REAL pipeline table

BASE_DIR = os.path.dirname(REFERENCE_RASTER[TARGET_RESOLUTION_M])
AAFC_VINTAGES = (2000, 2005, 2010, 2015, 2020)


def raster_for(year: int) -> str:
    return os.path.join(BASE_DIR, f"aafc_lulc_{year}.tif")


def classes_for_tile(year: int, tile_id: str, lut: np.ndarray) -> np.ndarray:
    """The 8-class map for one tile in one AAFC vintage."""
    path = raster_for(year)
    if not os.path.exists(path):
        raise SystemExit(f"AAFC {year} not found at {path}")
    win = tile_window(tile_id, TARGET_RESOLUTION_M)
    with rasterio.open(path) as src:
        raw = src.read(1, window=win)
        nodata = src.nodata

    valid = np.ones(raw.shape, dtype=bool)
    if nodata is not None:
        valid &= raw != nodata
    valid &= raw != -9999

    cls = lut[np.clip(raw, 0, 255).astype(np.uint8)].astype(np.int16)
    cls[~valid] = -1
    return cls


def pure_mask(cls: np.ndarray) -> np.ndarray:
    """True where a pixel and all 8 neighbours share its class.

    Cheap 3x3 uniformity test by shifting. Mixed pixels along boundaries are
    the main source of uninterpretable trajectories, and a boundary is exactly
    where change tends to be detected, so filtering them matters more here than
    it would elsewhere.
    """
    same = np.ones(cls.shape, dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            shifted = np.roll(np.roll(cls, dr, axis=0), dc, axis=1)
            same &= shifted == cls
    same[0, :] = same[-1, :] = same[:, 0] = same[:, -1] = False
    return same


def main(from_year, to_year, tile_ids, per_transition, out, pure, seed, drop_other):
    lut, _ = lut_for("aafc")
    g = get_master_grid(TARGET_RESOLUTION_M)
    rng = np.random.default_rng(seed)

    print(f"AAFC {from_year} -> {to_year}, {len(tile_ids)} tiles, "
          f"{'pure pixels only' if pure else 'all pixels'}\n")

    found: dict = {}
    for tid in tile_ids:
        a = classes_for_tile(from_year, tid, lut)
        b = classes_for_tile(to_year, tid, lut)

        ok = (a >= 0) & (b >= 0) & (a != b)
        if drop_other:
            ok &= (a != 8) & (b != 8)
        if pure:
            ok &= pure_mask(a) & pure_mask(b)
        if not ok.any():
            print(f"  {tid}: no qualifying changed pixels")
            continue

        win = tile_window(tid, TARGET_RESOLUTION_M)
        rr, cc = np.nonzero(ok)
        n_changed = len(rr)
        for r, c in zip(rr, cc):
            key = (int(a[r, c]), int(b[r, c]))
            found.setdefault(key, []).append(
                (tid, int(win.row_off) + int(r), int(win.col_off) + int(c))
            )
        print(f"  {tid}: {n_changed:,} qualifying changed pixels")

    if not found:
        raise SystemExit(
            "No changed pixels found. Try --no-pure, a wider year gap, or more tiles."
        )

    print(f"\n{'transition':<46}{'available':>11}{'sampled':>9}")
    rows = []
    for (ca, cb), cands in sorted(found.items(), key=lambda kv: -len(kv[1])):
        name = f"{CLASS_NAMES.get(ca, ca)} -> {CLASS_NAMES.get(cb, cb)}"
        take = min(per_transition, len(cands))
        idx = rng.choice(len(cands), size=take, replace=False)
        print(f"{name:<46}{len(cands):>11,}{take:>9}")
        for k, i in enumerate(idx):
            tid, gr, gc = cands[i]
            rows.append({
                "point_id": f"{CLASS_NAMES.get(ca,ca)[:4]}2{CLASS_NAMES.get(cb,cb)[:4]}_{k:02d}",
                "x": g.xmin + (gc + 0.5) * g.res,
                "y": g.ymax - (gr + 0.5) * g.res,
                "label": name,
                f"class_{from_year}": CLASS_NAMES.get(ca, ca),
                f"class_{to_year}": CLASS_NAMES.get(cb, cb),
                "tile_id": tid,
                "grid_row": gr,
                "grid_col": gc,
            })

    df = pd.DataFrame(rows)

    from pyproj import Transformer
    tf = Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)
    df["lon"], df["lat"] = tf.transform(df.x.to_numpy(), df.y.to_numpy())
    df = df.drop(columns=["x", "y"])
    df = df[["point_id", "lon", "lat", "label",
             f"class_{from_year}", f"class_{to_year}",
             "tile_id", "grid_row", "grid_col"]]

    df.to_csv(out, index=False)
    print(f"\nWrote {len(df):,} points to {out}")
    print("\nNext:")
    print(f"  python extract_points.py --points {out} --out change.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Find pixels that changed class between AAFC vintages")
    ap.add_argument("--from-year", type=int, default=2010, choices=AAFC_VINTAGES)
    ap.add_argument("--to-year", type=int, default=2020, choices=AAFC_VINTAGES)
    ap.add_argument("--tile-ids", nargs="+", required=True)
    ap.add_argument("--per-transition", type=int, default=15,
                    help="How many points to sample per transition type")
    ap.add_argument("--out", default="change_points.csv")
    ap.add_argument("--pure", dest="pure", action="store_true", default=True,
                    help="Require a uniform 3x3 neighbourhood in BOTH years (default)")
    ap.add_argument("--no-pure", dest="pure", action="store_false")
    ap.add_argument("--keep-other", dest="drop_other", action="store_false", default=True,
                    help="Include transitions into or out of the 'Other' class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.from_year >= args.to_year:
        ap.error("--from-year must be earlier than --to-year")

    main(args.from_year, args.to_year, args.tile_ids, args.per_transition,
         args.out, args.pure, args.seed, args.drop_other)
