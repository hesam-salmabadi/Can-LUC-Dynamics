"""
Step 3: Assemble tile composites into the national Zarr feature cube.

What changed and why
--------------------
The previous version called rasterio.merge on every tile for a year with
`bounds=` set to the whole country. rasterio.merge allocates the ENTIRE
destination as one in-memory NumPy array. At 100m over the master grid that
is ~59,925 x 26,478 pixels x 25 layers x 4 bytes = well over 100 GB. It could
never have run, regardless of machine.

There is no need to mosaic at all. Tiles were defined in Step 0 as exact
integer pixel blocks of the master grid, and CONFIG.ZARR_CHUNKS sets the y/x
chunk size equal to the tile size. So each tile-year IS exactly one Zarr
chunk. We therefore:

  1. Create the store once, with full national dimensions and all years,
     writing metadata only (no data) via `compute=False`.
  2. Write each tile-year straight into its region.

Peak memory is one tile: 1020 x 1020 x 25 x 2 bytes = ~52 MB. The job is
resumable (re-writing a region is idempotent, unlike the old append-to-time
which silently duplicated a year on re-run) and can be parallelised, because
no two tiles share a chunk.

Usage:
    python 03_compile_zarr.py --init                 # create the empty store
    python 03_compile_zarr.py                        # write every tile-year found
    python 03_compile_zarr.py --years 2020 2021
    python 03_compile_zarr.py --verify               # report coverage, write nothing
"""
from __future__ import annotations

import argparse
import glob
import inspect
import os
import re

import numpy as np
import rasterio
import rioxarray  # noqa: F401  (registers the .rio accessor used by write_crs)
import xarray as xr
import zarr

from CONFIG import (
    NODATA,
    OUTPUT_LAYERS,
    TARGET_CRS,
    TARGET_RESOLUTION_M,
    TILE_COMPOSITE_DIR,
    YEARS,
    ZARR_CHUNKS,
    ZARR_PATH,
)
from utils.grid import get_master_grid, verify_against_label_zarr, tile_window

TILE_RE = re.compile(r"(R\d{3}C\d{3})_(\d{4})\.tif$")

# We pin the store to Zarr format 2. It is the format the rest of the repo's
# cubes already use (etl_jobs/2_zarr_compilation writes zarr_format=2), and the
# `compressor` encoding key below is v2 syntax. Zarr-python 3.x can still read
# and write v2, but older xarray builds do not accept the `zarr_format` kwarg
# at all -- hence the capability probe rather than a hard call.
ZARR_MAJOR = int(zarr.__version__.split(".")[0])
_SUPPORTS_ZARR_FORMAT_KWARG = "zarr_format" in inspect.signature(
    xr.Dataset.to_zarr
).parameters


def _store_kwargs() -> dict:
    return {"zarr_format": 2} if _SUPPORTS_ZARR_FORMAT_KWARG else {}


def _var_encoding(chunks: tuple) -> dict:
    import numcodecs

    return {
        "dtype": "int16",
        "chunks": chunks,
        "compressor": numcodecs.Blosc(cname="zstd", clevel=5, shuffle=2),
        "_FillValue": NODATA,
    }


def _consolidate() -> None:
    """Refresh consolidated metadata after region writes.

    Region writes deliberately do not pass consolidated=True: some xarray
    versions reject the combination, and re-consolidating on every tile would
    be thousands of redundant rewrites. We do it once at the end instead.
    """
    try:
        zarr.consolidate_metadata(ZARR_PATH)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not consolidate metadata: {type(exc).__name__}: {exc}")


def national_coords():
    g = get_master_grid(TARGET_RESOLUTION_M)
    y = g.ymax - g.res * (np.arange(g.height) + 0.5)
    x = g.xmin + g.res * (np.arange(g.width) + 0.5)
    return y.astype("float64"), x.astype("float64")


def init_store(years: list, overwrite: bool = False) -> None:
    """Create the Zarr store with full dimensions but no data written.

    `compute=False` writes only the metadata and the coordinate arrays; the
    data chunks are materialised lazily as regions are written. This is what
    lets a 100+ GB logical cube be created in a second on a laptop.
    """
    import dask.array as da

    if os.path.exists(ZARR_PATH) and not overwrite:
        print(f"[init] {ZARR_PATH} already exists (use --overwrite to recreate)")
        return

    g = get_master_grid(TARGET_RESOLUTION_M)

    # Creating the store is a one-time event and commits every tile that
    # follows to this geometry, so it is the right place to confirm that
    # CONFIG.MASTER_GRID still matches the label cube. Raises on mismatch.
    verify_against_label_zarr(TARGET_RESOLUTION_M, g)

    y, x = national_coords()
    shape = (len(years), g.height, g.width)
    chunks = (ZARR_CHUNKS["time"], ZARR_CHUNKS["y"], ZARR_CHUNKS["x"])

    lazy = da.full(shape, NODATA, dtype="int16", chunks=chunks)
    ds = xr.Dataset(
        {name: (("time", "y", "x"), lazy) for name in OUTPUT_LAYERS},
        coords={"time": np.asarray(years, dtype="int32"), "y": y, "x": x},
    )
    ds = ds.rio.write_crs(TARGET_CRS)

    encoding = {name: _var_encoding(chunks) for name in OUTPUT_LAYERS}

    mode = "w" if overwrite else "w-"
    ds.to_zarr(ZARR_PATH, mode=mode, encoding=encoding, compute=False,
               consolidated=True, **_store_kwargs())
    gb = np.prod(shape) * len(OUTPUT_LAYERS) * 2 / 1e9
    print(f"[init] created {ZARR_PATH}")
    print(f"[init] {len(OUTPUT_LAYERS)} layers x {shape} int16 "
          f"= {gb:.1f} GB logical (far less on disk: nodata compresses to almost nothing)")


def read_tile(path: str) -> tuple:
    """Read one tile GeoTIFF, returning layers keyed by BAND DESCRIPTION.

    Matching on the embedded band descriptions rather than on position means a
    tile written by an older or differently-configured run cannot silently
    scramble the cube -- it fails loudly instead.
    """
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        if any(n is None for n in names):
            raise ValueError(
                f"{path} has unnamed bands. It was written by an older version of "
                "Step 2; re-run that tile with --overwrite."
            )
        missing = set(OUTPUT_LAYERS) - set(names)
        if missing:
            raise ValueError(f"{path} is missing expected layers: {sorted(missing)}")
        data = src.read()
        transform = src.transform
    return {n: data[i] for i, n in enumerate(names)}, transform


def write_tile(store_years: list, tile_id: str, year: int, path: str) -> None:
    layers, transform = read_tile(path)
    win = tile_window(tile_id, TARGET_RESOLUTION_M)

    g = get_master_grid(TARGET_RESOLUTION_M)
    expected_x = g.xmin + win.col_off * g.res
    expected_y = g.ymax - win.row_off * g.res
    if abs(transform.c - expected_x) > 1e-6 or abs(transform.f - expected_y) > 1e-6:
        raise ValueError(
            f"{path} origin ({transform.c}, {transform.f}) does not match its "
            f"master-grid position ({expected_x}, {expected_y}). Refusing to "
            "write a misregistered tile."
        )

    t_idx = store_years.index(year)
    r0, r1 = int(win.row_off), int(win.row_off + win.height)
    c0, c1 = int(win.col_off), int(win.col_off + win.width)

    # No coordinate variables. The store already holds time/y/x, and xarray
    # rejects (or needlessly rewrites) index coordinates supplied alongside a
    # `region`. Passing data variables only is the documented pattern.
    ds = xr.Dataset(
        {name: (("time", "y", "x"), layers[name][np.newaxis, :, :].astype("int16"))
         for name in OUTPUT_LAYERS}
    )
    ds.to_zarr(
        ZARR_PATH,
        region={"time": slice(t_idx, t_idx + 1),
                "y": slice(r0, r1), "x": slice(c0, c1)},
    )


def discover(years: list) -> list:
    jobs = []
    for path in sorted(glob.glob(os.path.join(TILE_COMPOSITE_DIR, "*.tif"))):
        m = TILE_RE.search(os.path.basename(path))
        if not m:
            continue
        tile_id, year = m.group(1), int(m.group(2))
        if year in years:
            jobs.append((tile_id, year, path))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write tile composites into the national Zarr cube")
    ap.add_argument("--years", type=int, nargs="+", default=YEARS)
    ap.add_argument("--init", action="store_true", help="Create the empty store and exit")
    ap.add_argument("--overwrite", action="store_true", help="Recreate the store from scratch")
    ap.add_argument("--verify", action="store_true", help="Report coverage without writing")
    args = ap.parse_args()

    years = sorted(args.years)

    if args.init or args.overwrite or not os.path.exists(ZARR_PATH):
        init_store(years, overwrite=args.overwrite)
        if args.init:
            raise SystemExit(0)

    store_years = [int(v) for v in xr.open_zarr(ZARR_PATH, consolidated=True).time.values]
    unknown = sorted(set(years) - set(store_years))
    if unknown:
        raise SystemExit(
            f"Years {unknown} are not in the existing store (which covers {store_years}).\n"
            "Zarr regions cannot extend a dimension. Recreate the store with "
            "--overwrite --years covering the full range you want."
        )

    jobs = discover(years)
    print(f"Found {len(jobs)} tile composites for years {years}")

    if args.verify:
        by_year: dict = {}
        for tile_id, year, _ in jobs:
            by_year.setdefault(year, set()).add(tile_id)
        import geopandas as gpd
        from CONFIG import TILE_GRID_PATH

        expected = set(gpd.read_file(TILE_GRID_PATH)["tile_id"])
        for year in years:
            have = by_year.get(year, set())
            missing = expected - have
            print(f"  {year}: {len(have)}/{len(expected)} tiles"
                  + (f"  missing {len(missing)}" if missing else "  complete"))
        raise SystemExit(0)

    failures = []
    for i, (tile_id, year, path) in enumerate(jobs, 1):
        try:
            write_tile(store_years, tile_id, year, path)
        except Exception as exc:  # noqa: BLE001
            failures.append((tile_id, year, f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {tile_id} {year}: {exc}")
        if i % 100 == 0:
            print(f"  ... {i}/{len(jobs)}")

    _consolidate()
    print(f"\nWrote {len(jobs) - len(failures)}/{len(jobs)} tile-years to {ZARR_PATH}")
    if failures:
        print(f"{len(failures)} failures:")
        for f in failures[:20]:
            print("  ", f)
