"""Pull the feature values for a list of ground points out of the Zarr cube.

WHAT THIS IS FOR
----------------
You have in-situ points -- lat/lon locations with a known land use. You want,
for each one, the 25 HLS features for each year, as a table you can train on.

WHY IT IS NOT A ONE-LINER
-------------------------
The obvious approach is to loop over points and ask the cube for each one:

    for lon, lat in points:
        value = cube.sel(x=..., y=...)          # DON'T

That is catastrophically slow, and the reason is how the cube is stored. Data
is kept in compressed blocks ("chunks") of one tile x one year x one layer --
1020 x 1020 pixels, about 2 MB each. To read ONE pixel, the whole 2 MB block
must be decompressed. For one point across 13 years and 25 layers that is 325
blocks, ~676 MB decompressed, to obtain 325 numbers.

This script inverts the loop. It groups the points by tile first, then reads
each tile once and looks up every point inside it from memory. A tile that
contains 500 points costs the same as a tile containing 1. In practice this is
the difference between minutes and days.

    per point   :  10,000 points x 676 MB  = hopeless
    per tile    :  200 tiles x 676 MB      = ~10 minutes

WHAT COMES OUT
--------------
One row per point per year:

    point_id  lon  lat  tile_id  row  col  year  BLUE_P25 ... N_OBS  label

Reflectance columns are real reflectance (0-1), already unscaled. Pixels the
cube never observed come out as NaN rather than as the -9999 sentinel.

Written to Parquet if pyarrow is available, otherwise CSV.

USAGE
-----
    # make a small example input to try it on
    python extract_points.py --make-example points_example.csv

    # extract
    python extract_points.py --points points_example.csv --out training.parquet

    # only some years, and drop poorly-observed pixels
    python extract_points.py --points sites.csv --out training.parquet \
        --years 2018 2019 2020 --min-obs 5

INPUT CSV
---------
Needs a longitude and a latitude column; names are auto-detected from
lon/long/longitude/x and lat/latitude/y. Any other columns (id, label, site
name, ...) are carried through to the output untouched.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from CONFIG import (
    NODATA,
    OBS_COUNT_NAME,
    OUTPUT_LAYERS,
    OUTPUT_SCALE,
    TARGET_CRS,
    TARGET_RESOLUTION_M,
    ZARR_PATH,
)
from utils.grid import get_master_grid, parse_tile_id, tile_id, tile_window

LON_NAMES = ("lon", "long", "longitude", "x_lon", "dd_long")
LAT_NAMES = ("lat", "latitude", "y_lat", "dd_lat")


def find_col(df: pd.DataFrame, candidates) -> str:
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    raise SystemExit(
        f"Could not find a column among {candidates} in {list(df.columns)}.\n"
        "Rename your coordinate columns, or pass --lon-col / --lat-col."
    )


def locate(df: pd.DataFrame, lon_col: str, lat_col: str) -> pd.DataFrame:
    """lon/lat -> master-grid row/col -> tile_id, for every point.

    Everything downstream keys off the row/col computed here, so this is the
    step where a mistake would silently mislabel every sample. It uses the SAME
    grid constants the cube was built from (CONFIG.MASTER_GRID via
    utils.grid), not a re-derivation, so the two cannot drift apart.
    """
    from pyproj import Transformer

    g = get_master_grid(TARGET_RESOLUTION_M)
    tf = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    x, y = tf.transform(df[lon_col].to_numpy(), df[lat_col].to_numpy())

    col = np.floor((x - g.xmin) / g.res).astype(np.int64)
    row = np.floor((g.ymax - y) / g.res).astype(np.int64)

    # If the input already carries grid indices -- find_change_points.py writes
    # them -- use them as a free round-trip test before discarding them. That
    # tool went grid -> lon/lat; this one goes lon/lat -> grid. Agreement means
    # the coordinate handling is consistent in both directions; disagreement
    # would mean points are being sampled from the wrong pixel.
    if "grid_row" in df.columns and "grid_col" in df.columns:
        dr = np.abs(df["grid_row"].to_numpy() - row)
        dc = np.abs(df["grid_col"].to_numpy() - col)
        n_bad = int(((dr > 0) | (dc > 0)).sum())
        if n_bad:
            print(f"[WARN] {n_bad} of {len(df)} points do not round-trip: the grid "
                  f"indices in the input disagree with the ones computed from "
                  f"lon/lat (max off-by row {dr.max()}, col {dc.max()}). "
                  f"Using the lon/lat-derived indices.")
        else:
            print(f"[ok] all {len(df)} points round-trip exactly: "
                  f"grid -> lon/lat -> grid returns the same pixel")

    # Drop any input columns this function is about to create, so the output
    # cannot end up with duplicate names.
    collide = [c for c in ("tile_id", "grid_row", "grid_col", "_x", "_y", "_row", "_col")
               if c in df.columns]
    if collide:
        df = df.drop(columns=collide)

    out = df.copy()
    out["_x"], out["_y"] = x, y
    out["_row"], out["_col"] = row, col

    inside = (row >= 0) & (row < g.height) & (col >= 0) & (col < g.width)
    if not inside.all():
        print(f"[warn] {(~inside).sum()} of {len(out)} points fall outside the "
              f"master grid and are dropped")
        out = out[inside].copy()

    from CONFIG import TILE_SIZE_PX_100M as TS
    out["tile_id"] = [tile_id(int(r) // TS, int(c) // TS)
                      for r, c in zip(out["_row"], out["_col"])]
    return out


def extract(points: pd.DataFrame, years: list, min_obs: int) -> pd.DataFrame:
    import xarray as xr

    if not os.path.exists(ZARR_PATH):
        raise SystemExit(f"Cube not found: {ZARR_PATH}\nRun 03_compile_zarr.py --init first.")

    ds = xr.open_zarr(ZARR_PATH, consolidated=True, mask_and_scale=False)
    store_years = [int(v) for v in ds.time.values]
    years = sorted(set(years or store_years) & set(store_years))
    if not years:
        raise SystemExit(f"None of the requested years are in the cube "
                         f"(which has {store_years})")
    t_idx = [store_years.index(y) for y in years]

    tiles = sorted(points["tile_id"].unique())
    print(f"{len(points):,} points in {len(tiles)} tiles, years {years[0]}-{years[-1]}")
    print(f"reading tile by tile -- each tile is decompressed ONCE, no matter "
          f"how many points it holds\n")

    frames = []
    for i, tid in enumerate(tiles, 1):
        sub = points[points["tile_id"] == tid]
        win = tile_window(tid, TARGET_RESOLUTION_M)
        r0, c0 = int(win.row_off), int(win.col_off)

        # Local row/col of each point WITHIN this tile's window.
        lr = sub["_row"].to_numpy() - r0
        lc = sub["_col"].to_numpy() - c0

        block = ds.isel(
            time=t_idx,
            y=slice(r0, r0 + int(win.height)),
            x=slice(c0, c0 + int(win.width)),
        )

        cols = {}
        for layer in OUTPUT_LAYERS:
            # (years, rows, cols) for this tile, then fancy-index the points.
            arr = block[layer].values
            vals = arr[:, lr, lc].astype(np.float32)      # (years, n_points)
            vals[vals == NODATA] = np.nan
            if layer != OBS_COUNT_NAME:
                vals /= OUTPUT_SCALE
            cols[layer] = vals

        for j, year in enumerate(years):
            f = sub.drop(columns=["_x", "_y"]).copy()
            f["year"] = year
            for layer in OUTPUT_LAYERS:
                f[layer] = cols[layer][j]
            frames.append(f)

        print(f"  [{i}/{len(tiles)}] {tid}: {len(sub):>6,} points x {len(years)} years")

    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={"_row": "grid_row", "_col": "grid_col"})

    n_before = len(out)
    out = out[out[OBS_COUNT_NAME].notna()]
    if min_obs:
        out = out[out[OBS_COUNT_NAME] >= min_obs]
    print(f"\n{n_before:,} rows extracted, {len(out):,} kept "
          f"(dropped unobserved pixels{f' and N_OBS < {min_obs}' if min_obs else ''})")
    return out


def write(df: pd.DataFrame, path: str):
    dupes = df.columns[df.columns.duplicated()].tolist()
    if dupes:
        raise SystemExit(
            f"Refusing to write duplicate columns: {sorted(set(dupes))}. "
            f"An input column collides with one this script generates."
        )
    if path.endswith(".parquet"):
        try:
            df.to_parquet(path, index=False)
        except ImportError:
            path = path.replace(".parquet", ".csv")
            print("[note] pyarrow not installed; writing CSV instead")
            df.to_csv(path, index=False)
    else:
        df.to_csv(path, index=False)
    mb = os.path.getsize(path) / 1e6
    print(f"\nWrote {path}  ({len(df):,} rows, {mb:.1f} MB)")


def make_example(path: str):
    """A handful of real Canadian locations, so the script can be tried end to end."""
    pd.DataFrame([
        ("site_001", -79.3832, 43.6532, "Urban", "Toronto downtown"),
        ("site_002", -79.9500, 43.9000, "Cropland", "farmland N of Toronto"),
        ("site_003", -80.1000, 43.5500, "Cropland", "Guelph area cropland"),
        ("site_004", -79.4000, 44.2000, "Forest", "Simcoe County woodlot"),
        ("site_005", -79.6000, 43.3000, "Water", "Lake Ontario"),
        ("site_006", -106.6700, 52.1300, "Urban", "Saskatoon"),
        ("site_007", -106.4000, 52.0000, "Cropland", "SK cropland"),
        ("site_008", -105.9000, 52.3000, "Unmanaged grassland", "SK grassland"),
    ], columns=["point_id", "lon", "lat", "label", "note"]).to_csv(path, index=False)
    print(f"Wrote example input: {path}\n")
    print("Now run:")
    print(f"  python extract_points.py --points {path} --out training.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Extract cube features for a list of ground points")
    ap.add_argument("--points", help="Input CSV with lon/lat columns")
    ap.add_argument("--out", default="training.parquet")
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="Default: every year in the cube")
    ap.add_argument("--min-obs", type=int, default=0,
                    help=f"Drop rows whose {OBS_COUNT_NAME} is below this. A pixel "
                         f"composited from 2 observations is not comparable to one "
                         f"composited from 40.")
    ap.add_argument("--lon-col", default=None)
    ap.add_argument("--lat-col", default=None)
    ap.add_argument("--make-example", metavar="PATH",
                    help="Write a small example input CSV and exit")
    args = ap.parse_args()

    if args.make_example:
        make_example(args.make_example)
        raise SystemExit(0)
    if not args.points:
        ap.error("--points is required (or use --make-example to see the format)")

    df = pd.read_csv(args.points)
    lon_c = args.lon_col or find_col(df, LON_NAMES)
    lat_c = args.lat_col or find_col(df, LAT_NAMES)
    print(f"coordinate columns: lon='{lon_c}'  lat='{lat_c}'\n")

    located = locate(df, lon_c, lat_c)
    write(extract(located, args.years, args.min_obs), args.out)
