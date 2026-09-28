"""See the reprojection happen, on real data, for one pixel.

This is the "show me it actually works" script. It takes a handful of real
granules for one square and walks through the whole argument:

  [1] THE TARGET     one fixed grid for this square, defined before any data
                     is touched
  [2] WHAT ARRIVED   the raw granules -- different UTM zones, different corner
                     coordinates, different shapes, different footprints
  [3] THE PROBLEM    pixel (r, c) in each raw granule is a DIFFERENT place on
                     Earth. Printed as latitude/longitude so you can see them
                     disagree.
  [4] THE FIX        reproject each granule onto the one fixed grid
  [5] THE PROOF      pixel (r, c) is now the SAME place on Earth in every
                     granule, to the millimetre
  [6] THE PILE       the values that pixel actually recorded through the summer
  [7] THE ANSWER     percentiles computed from that pile, by hand, so you can
                     check them against what the pipeline writes

It also draws a figure: the raw granule footprints laid over the target square
(so you can see the rotation and overlap), and the time series for the chosen
pixel with the percentile lines marked.

This downloads real data and needs Earthdata credentials. Keep --n-granules
small: 4 granules is about 300 MB and takes a few minutes.

Usage:
    python sandbox/demo_reprojection.py --tile-id R014C019 --year 2020
    python sandbox/demo_reprojection.py --tile-id R014C019 --year 2020 \
        --n-granules 8 --row 1700 --col 1700
"""
import argparse
import importlib.util
import os
import re
import sys
from math import cos, radians

import numpy as np
import rasterio
from rasterio.transform import from_origin, xy
from rasterio.warp import transform as warp_points

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from CONFIG import (
    HLS_SCALE_FACTOR,
    NATIVE_RESOLUTION_M,
    PERCENTILES,
    TARGET_CRS,
)
from utils.fmask import decode_fmask
from utils.grid import tile_bounds, tile_shape

MGRS_RE = re.compile(r"\.T(\d{2}[A-Z]{3})\.")

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_step2():
    spec = importlib.util.spec_from_file_location(
        "step2_demo", os.path.join(HERE, "02_process_tile_composite.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


step2 = _load_step2()


def to_lonlat(x, y, src_crs):
    lon, lat = warp_points(src_crs, "EPSG:4326", [x], [y])
    return lon[0], lat[0]


def footprint_albers(path, n=25):
    """Granule outline, densified and reprojected to Albers, for plotting."""
    with rasterio.open(path) as src:
        b, crs = src.bounds, src.crs
    xs, ys = [], []
    for i in range(n):                       # bottom, right, top, left
        t = i / (n - 1)
        xs += [b.left + t * (b.right - b.left), b.right,
               b.right - t * (b.right - b.left), b.left]
        ys += [b.bottom, b.bottom + t * (b.top - b.bottom),
               b.top, b.top - t * (b.top - b.bottom)]
    ax, ay = warp_points(crs, TARGET_CRS, xs, ys)
    return np.array(ax), np.array(ay)


def main(args):
    from utils.earthdata_auth import get_download_session, login

    tid, year = args.tile_id, args.year

    # ---------------------------------------------------------------- [1]
    rows, cols = tile_shape(tid, NATIVE_RESOLUTION_M)
    xmin, ymin, xmax, ymax = tile_bounds(tid, NATIVE_RESOLUTION_M)
    target = from_origin(xmin, ymax, NATIVE_RESOLUTION_M, NATIVE_RESOLUTION_M)

    print("=" * 78)
    print(f"[1] THE TARGET GRID for {tid}  (fixed before any data is touched)")
    print("=" * 78)
    print(f"  CRS        : Albers Equal Area (your master grid)")
    print(f"  top-left   : ({xmin:,.4f}, {ymax:,.4f})  metres")
    print(f"  pixel size : {NATIVE_RESOLUTION_M} m")
    print(f"  shape      : {rows} rows x {cols} cols")
    print("  This never changes. Every granule below gets forced onto it.")

    r = args.row if args.row is not None else rows // 2
    c = args.col if args.col is not None else cols // 2
    tx, ty = xy(target, r, c)
    tlon, tlat = to_lonlat(tx, ty, TARGET_CRS)
    print(f"\n  We will follow pixel (row={r}, col={c}) throughout.")
    print(f"  On the target grid that pixel centre is:")
    print(f"     Albers ({tx:,.1f}, {ty:,.1f})   =   lon {tlon:.6f}, lat {tlat:.6f}")

    # ---------------------------------------------------------------- [2]
    manifest = step2.load_manifest(tid, year)
    granules = step2.subsample_granules(manifest["granules"], args.n_granules)
    print("\n" + "=" * 78)
    print(f"[2] WHAT ARRIVED: {len(granules)} granules (of "
          f"{len(manifest['granules'])} available)")
    print("=" * 78)

    session = get_download_session(login())
    cache = args.cache_dir or os.path.join(os.path.expanduser("~"), ".hls_demo_cache")
    granules = step2.download_granules(granules, cache, session, workers=6)

    info = []
    for g in granules:
        p = g["assets"]["RED"] if "RED" in g["assets"] else next(iter(g["assets"].values()))
        with rasterio.open(p) as src:
            info.append({
                "g": g,
                "path": p,
                "fmask": g["assets"]["FMASK"],
                "crs": src.crs,
                "transform": src.transform,
                "shape": (src.height, src.width),
                "bounds": src.bounds,
            })

    print(f"\n{'date':<12}{'MGRS':<8}{'sensor':<8}{'native CRS':<14}"
          f"{'shape':<14}{'top-left easting':>18}")
    for d in info:
        mg = MGRS_RE.search(d["g"]["granule_id"])
        print(f"{d['g']['datetime'][:10]:<12}"
              f"{mg.group(1) if mg else '?':<8}"
              f"{'L30' if 'L30' in d['g']['collection'] else 'S30':<8}"
              f"{str(d['crs']):<14}"
              f"{str(d['shape']):<14}"
              f"{d['transform'].c:>18,.1f}")

    zones = {str(d["crs"]) for d in info}
    print(f"\n  -> {len(zones)} different native CRS: {sorted(zones)}")
    print("     Different origins, different footprints. These arrays are NOT")
    print("     comparable to each other as they stand.")

    # ---------------------------------------------------------------- [3]
    print("\n" + "=" * 78)
    print(f"[3] THE PROBLEM: pixel (row={r}, col={c}) in each RAW granule")
    print("=" * 78)
    print(f"\n{'date':<12}{'MGRS':<8}{'longitude':>13}{'latitude':>12}"
          f"{'  km from target':>18}")
    for d in info:
        if r >= d["shape"][0] or c >= d["shape"][1]:
            print(f"{d['g']['datetime'][:10]:<12}{'':<8}{'(outside this granule)':>25}")
            continue
        gx, gy = xy(d["transform"], r, c)
        lon, lat = to_lonlat(gx, gy, d["crs"])
        dlat = (lat - tlat) * 111.32
        dlon = (lon - tlon) * 111.32 * cos(radians(tlat))
        dist = (dlat ** 2 + dlon ** 2) ** 0.5
        mg = MGRS_RE.search(d["g"]["granule_id"])
        print(f"{d['g']['datetime'][:10]:<12}{mg.group(1) if mg else '?':<8}"
              f"{lon:>13.6f}{lat:>12.6f}{dist:>15.1f} km")

    print("\n  -> Every one of those is a DIFFERENT patch of ground, tens or")
    print("     hundreds of km apart. Taking a median across raw arrays would")
    print("     be averaging unrelated places. This is the bug the whole")
    print("     reprojection step exists to prevent.")

    # ---------------------------------------------------------------- [4][5]
    print("\n" + "=" * 78)
    print("[4] THE FIX: reproject each granule onto the one target grid")
    print("=" * 78)

    series = []
    for d in info:
        valid, _ = step2.read_valid_mask(d["fmask"])
        arr, src_t, src_crs = step2.read_masked_reflectance(d["path"], valid)
        warped = step2.warp_to_block(arr, src_t, src_crs, target, (rows, cols))

        with rasterio.open(d["fmask"]) as fs:
            raw_fmask = fs.read(1)
        flags = decode_fmask(raw_fmask)

        d["warped"] = warped
        d["value"] = warped[r, c]
        d["coverage"] = float(np.isfinite(warped).mean())
        d["reason"] = ""
        if not np.isfinite(d["value"]):
            # Distinguish "this granule does not reach here" from "it does
            # reach here but the pixel was cloudy" -- they mean different things.
            d["reason"] = ("no overlap with this pixel" if d["coverage"] == 0
                           else "covered, but masked (cloud/shadow/cirrus)")
        series.append(d)

    print(f"\n{'date':<12}{'shape after':<16}{'top-left easting':>20}"
          f"{'tile covered':>14}")
    for d in series:
        print(f"{d['g']['datetime'][:10]:<12}{str(d['warped'].shape):<16}"
              f"{xmin:>20,.4f}{d['coverage']:>13.0%}")

    shapes = {d["warped"].shape for d in series}
    assert len(shapes) == 1, f"reprojection produced inconsistent shapes: {shapes}"
    print(f"\n  -> all {len(series)} granules now have shape {shapes.pop()} and the")
    print(f"     same top-left corner, because reproject() was HANDED the target")
    print(f"     transform rather than being asked to pick its own.")

    print("\n" + "=" * 78)
    print(f"[5] THE PROOF: pixel (row={r}, col={c}) AFTER reprojection")
    print("=" * 78)
    print(f"\n  Sharing one transform means pixel ({r}, {c}) is")
    print(f"  lon {tlon:.6f}, lat {tlat:.6f} in ALL of them. Same hectare, every time.")

    # That much is true by construction. Here is an EMPIRICAL check that does
    # not rely on trusting the construction: two views of the same landscape,
    # correctly registered, must correlate strongly. Misregistration destroys
    # the correlation, because you end up comparing a field to its neighbour.
    print("\n  Empirical check -- correlation between pairs of warped granules")
    print("  over pixels both of them saw. Same ground on different days should")
    print("  correlate strongly; a misregistered pair would not.\n")
    pairs = 0
    for i in range(len(series)):
        for j in range(i + 1, len(series)):
            a, b = series[i]["warped"], series[j]["warped"]
            both = np.isfinite(a) & np.isfinite(b)
            n = int(both.sum())
            if n < 5000:
                continue
            rho = float(np.corrcoef(a[both], b[both])[0, 1])
            verdict = "ok" if rho > 0.5 else "SUSPICIOUS"
            print(f"    {series[i]['g']['datetime'][:10]} vs "
                  f"{series[j]['g']['datetime'][:10]}: "
                  f"r = {rho:+.3f} over {n:,} shared pixels   {verdict}")
            pairs += 1
    if pairs == 0:
        print("    (no pair shared enough valid pixels to compare)")

    # ---------------------------------------------------------------- [6]
    print("\n" + "=" * 78)
    print(f"[6] THE PILE: what that one pixel recorded through summer {year}")
    print("=" * 78)
    print(f"\n{'date':<12}{'RED reflectance':>18}{'  note':<28}")
    values = []
    for d in sorted(series, key=lambda d: d["g"]["datetime"]):
        v = d["value"]
        if np.isfinite(v):
            values.append(float(v))
            print(f"{d['g']['datetime'][:10]:<12}{v:>18.4f}")
        else:
            print(f"{d['g']['datetime'][:10]:<12}{'--':>18}  {d['reason']}")

    print(f"\n  {len(values)} valid observations out of {len(series)} granules")
    print("  (the missing ones are cloud, shadow, or a granule that does not")
    print("   cover this particular pixel)")

    # ---------------------------------------------------------------- [7]
    print("\n" + "=" * 78)
    print("[7] THE ANSWER: percentiles of that pile")
    print("=" * 78)
    if len(values) >= 2:
        vals = np.array(sorted(values))
        p = np.percentile(vals, PERCENTILES)
        print(f"\n  sorted: {np.round(vals, 4).tolist()}")
        for pct, val in zip(PERCENTILES, p):
            print(f"  P{pct:<3d} = {val:.4f}")
        print(f"  AMP  = P75 - P25 = {p[2] - p[0]:.4f}")
        print(f"\n  Those are exactly the numbers the pipeline writes into")
        print(f"  RED_P25 / RED_P50 / RED_P75 / RED_AMP at pixel ({r}, {c}).")
        print(f"  N_OBS at that pixel = {len(values)}")
    else:
        print("\n  Too few valid observations at this pixel to form percentiles.")
        print("  Try --row/--col nearer the tile centre, or raise --n-granules.")

    if args.plot:
        make_figure(info, series, values, tid, year, r, c,
                    (xmin, ymin, xmax, ymax), args.out)


def make_figure(info, series, values, tid, year, r, c, tb, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed -- skipping the figure)")
        return

    xmin, ymin, xmax, ymax = tb
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

    for d in info:
        fx, fy = footprint_albers(d["path"])
        ax1.plot(fx / 1000, fy / 1000, lw=1, alpha=0.8,
                 label=d["g"]["datetime"][:10])
    ax1.plot([xmin / 1000, xmax / 1000, xmax / 1000, xmin / 1000, xmin / 1000],
             [ymin / 1000, ymin / 1000, ymax / 1000, ymax / 1000, ymin / 1000],
             "k-", lw=3, label=f"target square {tid}")
    ax1.set_title("Granule footprints in Albers\n(tilted and offset; the black "
                  "square is what we want)")
    ax1.set_xlabel("Albers easting (km)"); ax1.set_ylabel("Albers northing (km)")
    ax1.legend(fontsize=7, loc="best"); ax1.set_aspect("equal")

    dates = [d["g"]["datetime"][:10] for d in sorted(series, key=lambda d: d["g"]["datetime"])]
    vals = [d["value"] for d in sorted(series, key=lambda d: d["g"]["datetime"])]
    ax2.plot(range(len(vals)), vals, "o-", ms=7)
    if len(values) >= 2:
        p = np.percentile(values, PERCENTILES)
        for pct, val, style in zip(PERCENTILES, p, ["--", "-", "--"]):
            ax2.axhline(val, ls=style, lw=1.5, alpha=0.8, label=f"P{pct} = {val:.3f}")
        ax2.fill_between([0, len(vals) - 1], p[0], p[2], alpha=0.12,
                         label=f"AMP = {p[2] - p[0]:.3f}")
    ax2.set_xticks(range(len(dates)))
    ax2.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax2.set_title(f"Pixel (row={r}, col={c}) through summer {year}\n"
                  "gaps = cloud, shadow, or no coverage")
    ax2.set_ylabel("RED surface reflectance"); ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Watch the reprojection work, on one pixel")
    ap.add_argument("--tile-id", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--n-granules", type=int, default=4,
                    help="How many granules to pull (each ~75 MB). Keep small.")
    ap.add_argument("--row", type=int, default=None, help="Pixel row (default: tile centre)")
    ap.add_argument("--col", type=int, default=None, help="Pixel col (default: tile centre)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--plot", action="store_true", default=True)
    ap.add_argument("--no-plot", dest="plot", action="store_false")
    ap.add_argument("--out", default="demo_reprojection.png")
    main(ap.parse_args())
