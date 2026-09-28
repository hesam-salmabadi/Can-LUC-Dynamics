"""
Step 0: Generate the outer-loop tiling grid.

Tiles are exact integer pixel blocks of the repo's master grid (see
utils/grid.py), 1020 x 1020 pixels at 100m = 102 km = 3400 x 3400 pixels at
30m. Defining them in pixel space rather than in metres is what guarantees:

  * a tile boundary never falls mid-pixel at either resolution;
  * a 30m tile nests exactly inside its 100m counterpart;
  * Step 3 can write one tile straight into one Zarr chunk with no
    read-modify-write and no resampling.

Tile occupancy filter
---------------------
The previous version "clipped to Canada" by intersecting the tiles with the
same bounding box they had just been generated from -- which by construction
dropped nothing, leaving ~2,867 tiles including open ocean, the high Arctic
and a slice of the northern USA. Since 40,000 tile-years of HLS downloads is
the dominant cost of this whole project, that mattered.

We now filter on where LABEL DATA ACTUALLY EXISTS, by decimated-reading the
reference label raster and keeping only tiles containing at least
`--min-valid-frac` valid label pixels. That is both cheaper than fetching an
external coastline and more useful: a tile with no labels cannot contribute
to weak-supervision training anyway.

Pass `--clip-to land-file --land-file <vector>` to filter on a polygon layer
instead (e.g. a provincial boundary), or `--clip-to none` to keep every tile.

Usage:
    python 00_generate_tile_grid.py
    python 00_generate_tile_grid.py --clip-to land-file --land-file provinces.gpkg
    python 00_generate_tile_grid.py --clip-to none
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from CONFIG import (
    REFERENCE_RASTER,
    TARGET_CRS,
    TARGET_RESOLUTION_M,
    TILE_GRID_PATH,
    TILE_SIZE_M,
)
from utils.grid import (
    all_tile_ids,
    check_grid_consistency,
    get_master_grid,
    tile_bounds,
    tile_grid_shape,
    parse_tile_id,
)


def _valid_label_mask(res: int, decimate_to_m: float):
    """Read the reference label raster at coarse resolution as a boolean
    'has valid label data here' mask, plus the transform of that coarse grid.

    Uses rasterio's decimated read (out_shape), which pulls from the file's
    overviews when present -- so this is cheap even on a national 30m raster.
    """
    import rasterio

    path = REFERENCE_RASTER[res]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Reference label raster not found at {path}. Connect the data drive, "
            "or use --clip-to none / --clip-to land-file."
        )

    with rasterio.open(path) as src:
        factor = max(1, int(round(decimate_to_m / abs(src.transform.a))))
        out_h = max(1, src.height // factor)
        out_w = max(1, src.width // factor)
        arr = src.read(1, out_shape=(out_h, out_w), masked=True)
        nodata = src.nodata

    valid = ~np.ma.getmaskarray(arr)
    data = np.ma.getdata(arr)
    if nodata is not None:
        valid &= data != nodata
    # -9999 is the repo-wide nodata convention for the reclassified layers and
    # is not always declared in the GeoTIFF header.
    valid &= data != -9999

    g = get_master_grid(res)
    coarse_res_x = g.width * g.res / out_w
    coarse_res_y = g.height * g.res / out_h
    return valid, (g.xmin, g.ymax, coarse_res_x, coarse_res_y)


def occupancy_by_label_raster(tile_ids, res: int, decimate_to_m: float) -> dict:
    """Fraction of each tile covered by valid label pixels."""
    valid, (x0, y0, rx, ry) = _valid_label_mask(res, decimate_to_m)
    h, w = valid.shape

    frac = {}
    for tid in tile_ids:
        xmin, ymin, xmax, ymax = tile_bounds(tid, TARGET_RESOLUTION_M)
        c0 = int(np.floor((xmin - x0) / rx))
        c1 = int(np.ceil((xmax - x0) / rx))
        r0 = int(np.floor((y0 - ymax) / ry))
        r1 = int(np.ceil((y0 - ymin) / ry))
        c0, c1 = max(0, c0), min(w, c1)
        r0, r1 = max(0, r0), min(h, r1)
        if c1 <= c0 or r1 <= r0:
            frac[tid] = 0.0
            continue
        block = valid[r0:r1, c0:c1]
        frac[tid] = float(block.mean()) if block.size else 0.0
    return frac


def occupancy_by_vector(tile_ids, land_file: str) -> dict:
    """Fraction of each tile's area covered by polygons in `land_file`."""
    import geopandas as gpd
    from shapely.geometry import box

    land = gpd.read_file(land_file).to_crs(TARGET_CRS)
    union = land.geometry.union_all() if hasattr(land.geometry, "union_all") else land.geometry.unary_union

    frac = {}
    for tid in tile_ids:
        geom = box(*tile_bounds(tid, TARGET_RESOLUTION_M))
        inter = geom.intersection(union)
        frac[tid] = float(inter.area / geom.area) if geom.area else 0.0
    return frac


def build_grid(clip_to: str, land_file, min_valid_frac: float, decimate_to_m: float):
    import geopandas as gpd
    from shapely.geometry import box

    tile_ids = all_tile_ids()
    n_rows, n_cols = tile_grid_shape()
    print(f"Lattice: {n_rows} rows x {n_cols} cols = {len(tile_ids)} tiles "
          f"of {TILE_SIZE_M / 1000:g} km")

    if clip_to == "reference":
        frac = occupancy_by_label_raster(tile_ids, TARGET_RESOLUTION_M, decimate_to_m)
    elif clip_to == "land-file":
        frac = occupancy_by_vector(tile_ids, land_file)
    else:
        frac = {t: 1.0 for t in tile_ids}

    records = []
    for tid in tile_ids:
        f = frac[tid]
        if f < min_valid_frac:
            continue
        row, col = parse_tile_id(tid)
        b = tile_bounds(tid, TARGET_RESOLUTION_M)
        records.append({
            "tile_id": tid,
            "row": row,
            "col": col,
            "valid_frac": round(f, 4),
            "geometry": box(*b),
        })

    gdf = gpd.GeoDataFrame(records, crs=TARGET_CRS)
    dropped = len(tile_ids) - len(gdf)
    print(f"Kept {len(gdf)} tiles, dropped {dropped} "
          f"({dropped / max(1, len(tile_ids)):.0%}) below valid_frac={min_valid_frac}")
    return gdf


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate the master-grid-aligned tile lattice")
    ap.add_argument("--clip-to", choices=["reference", "land-file", "none"], default="reference",
                    help="How to decide which tiles are worth processing (default: reference label raster)")
    ap.add_argument("--land-file", default=None, help="Vector file, required if --clip-to land-file")
    ap.add_argument("--min-valid-frac", type=float, default=0.001,
                    help="Drop tiles with less than this fraction of valid coverage")
    ap.add_argument("--decimate-to", type=float, default=1000.0,
                    help="Resolution (m) at which to decimated-read the reference raster")
    ap.add_argument("--out", default=TILE_GRID_PATH)
    args = ap.parse_args()

    if args.clip_to == "land-file" and not args.land_file:
        ap.error("--land-file is required when --clip-to land-file")

    check_grid_consistency(verbose=True)

    grid = build_grid(args.clip_to, args.land_file, args.min_valid_frac, args.decimate_to)
    if grid.empty:
        raise SystemExit("No tiles survived the occupancy filter -- check --min-valid-frac")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    grid.to_file(args.out, driver="GeoJSON")
    print(f"Wrote {len(grid)} tiles to {args.out}")
