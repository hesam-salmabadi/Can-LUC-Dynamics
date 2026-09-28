"""Where exactly do two composites of the same tile-year disagree?

Written because the windowed-read optimisation in 02_process_tile_composite.py
changed the output when it should not have, and "max diff 1281" says nothing
about the cause. The location of a difference identifies it:

  * concentrated on strip boundaries  -> the read window is too tight, and the
    resampling kernel is starving at the seam
  * N_OBS differs                     -> whole granules were wrongly skipped,
    so pixels lost observations and their percentiles moved
  * spread evenly everywhere          -> not a window problem; something about
    warping a sub-array differs from warping the whole array (GDAL's
    approximate transformer is extent-dependent)
  * only at the tile edge             -> clipping at the file boundary

Usage:
    python sandbox/diff_composites.py /tmp/before_30m.tif <new_30m.tif> --res 30
"""
import argparse
import os
import sys

import numpy as np
import rasterio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from CONFIG import NODATA, OBS_COUNT_NAME, OUTPUT_SCALE


def main(path_a: str, path_b: str, n_blocks: int):
    with rasterio.open(path_a) as sa, rasterio.open(path_b) as sb:
        a, b = sa.read(), sb.read()
        names = list(sa.descriptions)
        if list(sb.descriptions) != names:
            print("[warn] band descriptions differ between the two files")

    if a.shape != b.shape:
        raise SystemExit(f"shapes differ: {a.shape} vs {b.shape}")

    nlayers, rows, cols = a.shape
    print(f"{os.path.basename(path_a)}  vs  {os.path.basename(path_b)}")
    print(f"shape {a.shape}\n")

    # ---- per layer -------------------------------------------------------
    print(f"{'layer':<12}{'differing px':>14}{'share':>9}{'max diff':>10}"
          f"{'a nodata':>10}{'b nodata':>10}")
    obs_idx = None
    for i, name in enumerate(names):
        if name == OBS_COUNT_NAME:
            obs_idx = i
        d = a[i].astype(np.int32) - b[i].astype(np.int32)
        ne = d != 0
        print(f"{name:<12}{ne.sum():>14,}{ne.mean():>8.3%}"
              f"{np.abs(d).max():>10,}"
              f"{(a[i] == NODATA).sum():>10,}{(b[i] == NODATA).sum():>10,}")

    # ---- the decisive question: did any pixel lose observations? ---------
    if obs_idx is not None:
        oa, ob = a[obs_idx].astype(np.int32), b[obs_idx].astype(np.int32)
        d = oa - ob
        print(f"\n=== {OBS_COUNT_NAME} (the decisive check) ===")
        if not d.any():
            print("  identical -> no granule was wrongly skipped.")
            print("  The difference is in HOW values are resampled, not in WHICH")
            print("  observations were used.")
        else:
            lost = (d > 0).sum()
            gained = (d < 0).sum()
            print(f"  pixels that LOST observations : {lost:,}  (max {d.max()})")
            print(f"  pixels that GAINED            : {gained:,}  (max {-d.min()})")
            print("  -> observations were dropped. The read window is missing")
            print("     granules or parts of them. This is a correctness bug.")

    # ---- where, by row ---------------------------------------------------
    any_diff = (a.astype(np.int32) != b.astype(np.int32)).any(axis=0)
    per_row = any_diff.sum(axis=1)
    per_col = any_diff.sum(axis=0)
    total = int(any_diff.sum())
    print(f"\n=== location ===")
    print(f"  pixels differing in at least one layer: {total:,} "
          f"({total / (rows * cols):.3%})")
    if total == 0:
        return

    block_h = int(np.ceil(rows / n_blocks))
    seams = [b * block_h for b in range(1, n_blocks)]
    print(f"  strip height {block_h}, seams at rows {seams}")

    near = np.zeros(rows, dtype=bool)
    for s in seams:
        near[max(0, s - 3):min(rows, s + 3)] = True
    on_seam = int(per_row[near].sum())
    print(f"  differing pixels within 3 rows of a seam: {on_seam:,} "
          f"({on_seam / total:.1%} of all differences)")

    edge = np.zeros(rows, dtype=bool)
    edge[:3] = edge[-3:] = True
    print(f"  differing pixels in the top/bottom 3 rows: "
          f"{int(per_row[edge].sum()):,}")
    print(f"  differing pixels in the left/right 3 cols: "
          f"{int(per_col[:3].sum() + per_col[-3:].sum()):,}")

    worst = np.argsort(per_row)[::-1][:12]
    print("\n  worst 12 rows (row: differing pixels):")
    for r in sorted(worst.tolist()):
        tag = "  <-- SEAM" if near[r] else ""
        print(f"    row {r:>5}: {per_row[r]:>6,}{tag}")

    print("\n  differing pixels per strip:")
    for bi in range(n_blocks):
        r0, r1 = bi * block_h, min(rows, (bi + 1) * block_h)
        print(f"    strip {bi} (rows {r0}-{r1 - 1}): {int(per_row[r0:r1].sum()):>8,}")

    # ---- magnitude distribution -----------------------------------------
    d_all = np.abs(a.astype(np.int32) - b.astype(np.int32))
    nz = d_all[d_all != 0]
    if nz.size:
        print(f"\n=== magnitude of differences (scaled int16, /{OUTPUT_SCALE}) ===")
        for q in (50, 90, 99, 99.9, 100):
            print(f"  p{q:<5} = {np.percentile(nz, q):>8.0f}"
                  f"   ({np.percentile(nz, q) / OUTPUT_SCALE:.4f} reflectance)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Localise differences between two composites")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n-blocks", type=int, default=4,
                    help="Row blocks the run used, to locate strip seams")
    args = ap.parse_args()
    main(args.a, args.b, args.n_blocks)
