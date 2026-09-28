"""Look at what Step 2 produced.

Prints per-layer statistics and writes a quicklook PNG with four panels:

  1. True-colour  (RED/GREEN/BLUE P50)   -- does it look like Earth?
  2. False-colour (NIR/RED/GREEN P50)    -- vegetation should be bright red
  3. N_OBS                               -- how many clear looks per pixel
  4. NIR amplitude (P75-P25)             -- seasonal change; fields should
                                            stand out against forest and water

What to check:
  * True colour looks like a normal summer scene, not washed out or blotchy.
    Blotchy usually means cloud got through the mask.
  * Vegetated land in false colour is red. If it is grey, something is wrong
    with the NIR band mapping (L30 uses B05, S30 uses B8A).
  * N_OBS is smooth-ish, not full of stripes. Hard straight edges in N_OBS are
    MGRS tile seams -- expected, but if they are severe you need the granule
    cap applied per MGRS tile.
  * Reflectance medians land roughly: BLUE 0.02-0.10, RED 0.03-0.15,
    NIR 0.15-0.40 over vegetation. If everything is ~1000x too big, the
    scale factor was not applied.

Usage:
    python sandbox/inspect_composite.py --tile-id R012C034 --year 2020
    python sandbox/inspect_composite.py --path /path/to/R012C034_2020.tif
"""
import argparse
import os
import sys

import numpy as np
import rasterio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from CONFIG import (
    MIN_VALID_OBS,
    NODATA,
    OBS_COUNT_NAME,
    OUTPUT_SCALE,
    TILE_COMPOSITE_DIR,
)


def load(path: str) -> dict:
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        data = src.read()
        meta = {"crs": src.crs, "transform": src.transform,
                "shape": (src.height, src.width), "tags": src.tags()}
    layers = {}
    for i, name in enumerate(names):
        arr = data[i].astype(np.float32)
        arr[data[i] == NODATA] = np.nan
        layers[name] = arr if name == OBS_COUNT_NAME else arr / OUTPUT_SCALE
    return layers, meta


def stretch(arr, lo=2, hi=98):
    """Percentile stretch to 0-1 for display."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr)
    a, b = np.percentile(finite, [lo, hi])
    if b <= a:
        return np.zeros_like(arr)
    return np.clip((arr - a) / (b - a), 0, 1)


def report(layers: dict, meta: dict):
    print(f"grid: {meta['shape'][1]} x {meta['shape'][0]} px, "
          f"origin ({meta['transform'].c:.1f}, {meta['transform'].f:.1f}), "
          f"pixel {abs(meta['transform'].a):.0f}m")
    print(f"tags: {meta['tags']}\n")

    obs = layers[OBS_COUNT_NAME]
    total = obs.size
    valid = np.isfinite(obs) & (obs > 0)
    print(f"N_OBS: {valid.sum() / total:.1%} of pixels have any observation")
    if valid.any():
        v = obs[valid]
        print(f"       min {v.min():.0f}  p25 {np.percentile(v, 25):.0f}  "
              f"median {np.median(v):.0f}  p75 {np.percentile(v, 75):.0f}  max {v.max():.0f}")
        thin = (v < MIN_VALID_OBS + 3).mean()
        print(f"       {thin:.1%} of observed pixels have fewer than "
              f"{MIN_VALID_OBS + 3} looks (these will be noisy)")

    print(f"\n{'layer':<12}{'valid':>8}{'p25':>9}{'median':>9}{'p75':>9}")
    for name, arr in layers.items():
        if name == OBS_COUNT_NAME:
            continue
        f = arr[np.isfinite(arr)]
        if f.size == 0:
            print(f"{name:<12}{'0%':>8}{'--':>9}{'--':>9}{'--':>9}")
            continue
        print(f"{name:<12}{f.size / arr.size:>7.0%}"
              f"{np.percentile(f, 25):>9.3f}{np.median(f):>9.3f}{np.percentile(f, 75):>9.3f}")

    # Sanity flags
    print()
    red = layers.get("RED_P50")
    nir = layers.get("NIR_P50")
    if red is not None and np.nanmedian(red) > 2:
        print("  [WARN] reflectance medians are >2 -- the scale factor looks unapplied")
    if red is not None and nir is not None:
        ndvi = (nir - red) / (nir + red)
        good = np.isfinite(ndvi)
        if good.any():
            print(f"  NDVI (from P50): median {np.nanmedian(ndvi):.2f}, "
                  f"{(ndvi[good] > 0.3).mean():.0%} of pixels above 0.3")
            if np.nanmedian(ndvi) < 0.1:
                print("  [WARN] median NDVI is very low for a Canadian summer -- "
                      "check the NIR band mapping and the cloud mask")


def quicklook(layers: dict, out_png: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed -- skipping the PNG. pip install matplotlib)")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 13))

    rgb = np.dstack([stretch(layers["RED_P50"]), stretch(layers["GREEN_P50"]),
                     stretch(layers["BLUE_P50"])])
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("True colour (R/G/B median)")

    fcc = np.dstack([stretch(layers["NIR_P50"]), stretch(layers["RED_P50"]),
                     stretch(layers["GREEN_P50"])])
    axes[0, 1].imshow(fcc)
    axes[0, 1].set_title("False colour (NIR/R/G) -- vegetation = red")

    im = axes[1, 0].imshow(layers[OBS_COUNT_NAME], cmap="viridis")
    axes[1, 0].set_title("N_OBS (clear looks per pixel)")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046)

    im = axes[1, 1].imshow(layers["NIR_AMP"], cmap="magma",
                           vmin=0, vmax=np.nanpercentile(layers["NIR_AMP"], 98))
    axes[1, 1].set_title("NIR amplitude (P75-P25) -- seasonal change")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Inspect one tile composite")
    ap.add_argument("--tile-id")
    ap.add_argument("--year", type=int)
    ap.add_argument("--path", help="Explicit path, instead of --tile-id/--year")
    ap.add_argument("--out", default=None, help="Quicklook PNG path")
    args = ap.parse_args()

    path = args.path or os.path.join(TILE_COMPOSITE_DIR, f"{args.tile_id}_{args.year}.tif")
    if not os.path.exists(path):
        raise SystemExit(f"Not found: {path}")

    print(f"=== {os.path.basename(path)} ===")
    layers, meta = load(path)
    report(layers, meta)
    quicklook(layers, args.out or os.path.splitext(path)[0] + "_quicklook.png")
