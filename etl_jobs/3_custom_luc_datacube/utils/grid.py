"""
Master grid definition and tiling arithmetic.

The grid comes from CONFIG.MASTER_GRID -- explicit constants, not a file read.
Those constants were measured once from the aligned label rasters and confirmed
against the label zarrs; they are NOT derived from MASTER_EXTENT, because that
extent is not a whole number of pixels (59925.44 at 100m) and gdalwarp rounded
it. Pixel size is exact; only the pixel count moved. See README.md.

Nothing here touches the disk, so tiling arithmetic works without the data
drive mounted. The file-reading functions below exist only to CHECK the
constants:

    python verify_alignment.py                  # compare against tif + zarr
    python utils/grid.py --refresh              # re-measure and report drift

Usage:
    from utils.grid import get_master_grid, tile_window, tile_bounds

    g100 = get_master_grid(100)
    win  = tile_window("R012C034", 30)   # rasterio Window into the 30m grid
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, asdict

# Running this file directly (`python utils/grid.py --refresh`) puts utils/ on
# sys.path rather than the package root, so a bare `from CONFIG import ...`
# fails. Adding the parent directory makes the module work both as an import
# (`from utils.grid import ...`) and as a script.
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from CONFIG import (  # noqa: E402
    LABEL_ZARR,
    MASTER_EXTENT,
    MASTER_GRID,
    REFERENCE_RASTER,
    RESOLUTIONS,
    TARGET_RESOLUTION_M,
    TILE_SIZE_M,
    TILE_SIZE_PX_100M,
)

# Sub-millimetre tolerance when checking that a map coordinate lands on an
# exact pixel boundary. Anything looser hides real misalignment.
_SNAP_TOL_M = 1e-4


@dataclass(frozen=True)
class MasterGrid:
    """The geometry of one resolution of the master grid (CONFIG.MASTER_GRID)."""

    res: float
    xmin: float          # left edge of column 0
    ymax: float          # top edge of row 0
    width: int           # columns
    height: int          # rows

    @property
    def xmax(self) -> float:
        return self.xmin + self.width * self.res

    @property
    def ymin(self) -> float:
        return self.ymax - self.height * self.res

    @property
    def bounds(self) -> tuple:
        return (self.xmin, self.ymin, self.xmax, self.ymax)

    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.xmin, self.ymax, self.res, self.res)


_CACHE: dict[int, MasterGrid] = {}


def _measure_from_raster(path: str) -> MasterGrid:
    import rasterio

    with rasterio.open(path) as src:
        t = src.transform
        if abs(t.b) > 1e-9 or abs(t.d) > 1e-9:
            raise ValueError(f"{path} is a rotated/sheared raster; not a north-up grid")
        res_x, res_y = abs(t.a), abs(t.e)
        if abs(res_x - res_y) > 1e-9:
            raise ValueError(f"{path} has non-square pixels ({res_x} x {res_y})")
        return MasterGrid(
            res=res_x, xmin=t.c, ymax=t.f, width=src.width, height=src.height
        )


def _grid_from_label_zarr(res: int) -> MasterGrid:
    """Reconstruct the grid from the LABEL CUBE's x/y coordinate arrays.

    Independent of the GeoTIFF path: this derives resolution from the
    coordinate spacing and the origin by stepping back half a pixel from the
    first centre. If the tif and the zarr ever disagreed, this is what would
    reveal it.
    """
    import numpy as np
    import xarray as xr

    ds = xr.open_zarr(LABEL_ZARR[res], consolidated=True, mask_and_scale=False)
    x = np.asarray(ds.x.values, dtype="float64")
    y = np.asarray(ds.y.values, dtype="float64")
    dx, dy = np.diff(x), np.diff(y)
    if not np.allclose(dx, dx[0], atol=1e-6) or not np.allclose(dy, dy[0], atol=1e-6):
        raise ValueError(f"{LABEL_ZARR[res]} has irregular pixel spacing")
    if dy[0] > 0:
        raise ValueError(f"{LABEL_ZARR[res]} y coordinates ascend; expected north-up")
    r = float(abs(dx[0]))
    return MasterGrid(res=r, xmin=float(x[0] - r / 2), ymax=float(y[0] + r / 2),
                      width=int(x.size), height=int(y.size))


def verify_against_label_zarr(res: int, grid: MasterGrid) -> None:
    """Raise if CONFIG.MASTER_GRID disagrees with the label cube at `res`."""
    path = LABEL_ZARR.get(res)
    if not path or not os.path.exists(path):
        return

    z = _grid_from_label_zarr(res)
    dx, dy = abs(z.xmin - grid.xmin), abs(z.ymax - grid.ymax)
    if (dx > _SNAP_TOL_M or dy > _SNAP_TOL_M or abs(z.res - grid.res) > 1e-9
            or (z.width, z.height) != (grid.width, grid.height)):
        raise ValueError(
            f"\n{'=' * 70}\n"
            f"GRID MISMATCH at {res}m\n"
            f"{'=' * 70}\n"
            f"  CONFIG.MASTER_GRID[{res}]\n"
            f"    origin ({grid.xmin:.6f}, {grid.ymax:.6f})  res {grid.res}  "
            f"{grid.width} x {grid.height}\n"
            f"  Zarr  {path}\n"
            f"    origin ({z.xmin:.6f}, {z.ymax:.6f})  res {z.res}  "
            f"{z.width} x {z.height}\n\n"
            f"  offset: ({dx:.6f}, {dy:.6f}) m = "
            f"({dx / grid.res:.4f}, {dy / grid.res:.4f}) pixels\n\n"
            f"  Either the label cubes were rebuilt on a different grid, or\n"
            f"  CONFIG.MASTER_GRID is wrong. Fix CONFIG deliberately -- do not\n"
            f"  let it change silently, since tiles already written assume it.\n"
            f"{'=' * 70}"
        )


def get_master_grid(res: int, refresh: bool = False) -> MasterGrid:
    """Return the master grid at `res` metres, from CONFIG.MASTER_GRID.

    Pure constants: no file access, no drive required. `refresh` is accepted
    for backwards compatibility and ignored -- to re-measure, run
    `python utils/grid.py --refresh`, which reports drift rather than silently
    changing the grid under you.
    """
    if res in _CACHE:
        return _CACHE[res]

    spec = MASTER_GRID.get(res)
    if spec is None:
        raise KeyError(
            f"No master grid defined for {res}m. "
            f"CONFIG.MASTER_GRID has {sorted(MASTER_GRID)}."
        )
    grid = MasterGrid(**spec)
    _CACHE[res] = grid
    return grid


def measure_from_disk(res: int) -> dict:
    """Re-measure the grid from the files and report any drift from CONFIG.

    Does NOT modify anything. If this ever reports drift, the label cubes were
    rebuilt on a different grid and CONFIG.MASTER_GRID must be updated by hand
    -- deliberately, so the change shows up in a git diff rather than silently
    invalidating every tile already written.
    """
    declared = get_master_grid(res)
    out = {"res": res, "declared": declared, "measured": {}, "drift": {}}

    ref = REFERENCE_RASTER.get(res)
    if ref and os.path.exists(ref):
        m = _measure_from_raster(ref)
        out["measured"]["tif"] = m
        out["drift"]["tif"] = (abs(m.xmin - declared.xmin),
                               abs(m.ymax - declared.ymax),
                               (m.width, m.height) != (declared.width, declared.height))

    zp = LABEL_ZARR.get(res)
    if zp and os.path.exists(zp):
        try:
            z = _grid_from_label_zarr(res)
            out["measured"]["zarr"] = z
            out["drift"]["zarr"] = (abs(z.xmin - declared.xmin),
                                    abs(z.ymax - declared.ymax),
                                    (z.width, z.height) != (declared.width, declared.height))
        except Exception as exc:  # noqa: BLE001
            out["measured"]["zarr"] = f"error: {exc}"

    return out


def check_grid_consistency(verbose: bool = True) -> list:
    """Verify the measured grids are mutually consistent and tileable.

    Returns a list of human-readable problems (empty list == all good). These
    are warnings, not exceptions: a real-world grid may fail one of these and
    still be usable, but you should know about it before compositing 20,000
    tile-years onto it.
    """
    problems = []
    grids = {}
    for res in RESOLUTIONS:
        try:
            grids[res] = get_master_grid(res)
        except FileNotFoundError as exc:
            problems.append(str(exc))

    if len(grids) < 2:
        return problems

    g30, g100 = grids[30], grids[100]

    # 1. Do the two resolutions share an origin? Note that 100/30 = 3.33, so
    #    individual pixels never nest -- that is expected and handled by
    #    area-weighted averaging. What must hold is a common anchor point, so
    #    that tile boundaries (multiples of lcm(30,100) = 300m) land on exact
    #    pixel edges at both resolutions.
    dx, dy = g100.xmin - g30.xmin, g100.ymax - g30.ymax
    if abs(dx) > _SNAP_TOL_M or abs(dy) > _SNAP_TOL_M:
        problems.append(
            f"30m and 100m master grids have different origins "
            f"(dx={dx:.6f}m, dy={dy:.6f}m). They are not anchored to the same "
            "point, so no tiling can align both; features and labels will "
            "disagree between resolutions."
        )

    # 2. Does the nominal MASTER_EXTENT match what is actually on disk?
    nx0, ny0, nx1, ny1 = MASTER_EXTENT
    for name, g in (("30m", g30), ("100m", g100)):
        d = max(
            abs(g.xmin - nx0), abs(g.ymax - ny1),
            abs(g.xmax - nx1), abs(g.ymin - ny0),
        )
        if d > g.res:
            problems.append(
                f"{name} grid on disk differs from the nominal MASTER_EXTENT by "
                f"up to {d:.2f}m (more than one pixel). Using the measured grid."
            )

    # 3. Is the tile size an exact number of pixels at both resolutions?
    for name, g in (("30m", g30), ("100m", g100)):
        if abs(TILE_SIZE_M / g.res - round(TILE_SIZE_M / g.res)) > 1e-9:
            problems.append(
                f"TILE_SIZE_M={TILE_SIZE_M} is not a whole number of {name} pixels."
            )

    if verbose:
        for res, g in grids.items():
            print(f"[grid] {res:>3}m  origin=({g.xmin:.4f}, {g.ymax:.4f})  "
                  f"size={g.width} x {g.height}  bounds={tuple(round(b, 2) for b in g.bounds)}")
        n_r, n_c = tile_grid_shape()
        print(f"[grid] tiling: {n_r} rows x {n_c} cols = {n_r * n_c} tiles "
              f"of {TILE_SIZE_M / 1000:g} km")
        for p in problems:
            print(f"[grid][WARN] {p}")
        if not problems:
            print("[grid] all consistency checks passed")

    return problems


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------
def tile_grid_shape() -> tuple:
    """(n_rows, n_cols) of the tile lattice over the 100m master grid."""
    g = get_master_grid(TARGET_RESOLUTION_M)
    n_cols = math.ceil(g.width / TILE_SIZE_PX_100M)
    n_rows = math.ceil(g.height / TILE_SIZE_PX_100M)
    return n_rows, n_cols


def tile_id(row: int, col: int) -> str:
    return f"R{row:03d}C{col:03d}"


def parse_tile_id(tid: str) -> tuple:
    if len(tid) != 8 or tid[0] != "R" or tid[4] != "C":
        raise ValueError(f"Malformed tile_id {tid!r}; expected e.g. 'R012C034'")
    return int(tid[1:4]), int(tid[5:8])


def tile_window(tid: str, res: int):
    """rasterio Window of tile `tid` into the master grid at `res` metres.

    Tiles are defined as integer pixel blocks of the 100m grid starting at
    pixel (0, 0), so at 100m every window is chunk-aligned by construction.
    Edge tiles are clipped to the grid, so the last row/column is smaller.
    """
    from rasterio.windows import Window

    row, col = parse_tile_id(tid)
    g = get_master_grid(res)
    factor = int(round(TARGET_RESOLUTION_M / res))   # 100m -> 1, 30m -> 3.33
    px = TILE_SIZE_M / res
    if abs(px - round(px)) > 1e-9:
        raise ValueError(f"Tile size does not divide evenly at {res}m")
    px = int(round(px))

    col_off = col * px
    row_off = row * px
    width = min(px, g.width - col_off)
    height = min(px, g.height - row_off)
    if width <= 0 or height <= 0:
        raise ValueError(f"Tile {tid} falls outside the {res}m master grid")
    del factor
    return Window(col_off, row_off, width, height)


def tile_bounds(tid: str, res: int = TARGET_RESOLUTION_M) -> tuple:
    """(xmin, ymin, xmax, ymax) of tile `tid`, snapped to the master grid."""
    g = get_master_grid(res)
    w = tile_window(tid, res)
    xmin = g.xmin + w.col_off * g.res
    ymax = g.ymax - w.row_off * g.res
    return (xmin, ymax - w.height * g.res, xmin + w.width * g.res, ymax)


def tile_transform(tid: str, res: int):
    from rasterio.transform import from_origin

    xmin, _, _, ymax = tile_bounds(tid, res)
    return from_origin(xmin, ymax, res, res)


def tile_shape(tid: str, res: int) -> tuple:
    w = tile_window(tid, res)
    return int(w.height), int(w.width)


def all_tile_ids() -> list:
    n_rows, n_cols = tile_grid_shape()
    return [tile_id(r, c) for r in range(n_rows) for c in range(n_cols)]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Show CONFIG.MASTER_GRID and check it against the files on disk")
    ap.add_argument("--refresh", action="store_true",
                    help="Re-measure from the tif and label zarr and report any drift")
    args = ap.parse_args()

    for res in RESOLUTIONS:
        g = get_master_grid(res)
        print(f"[grid] {res:>3}m  origin=({g.xmin:.4f}, {g.ymax:.4f})  "
              f"size={g.width} x {g.height}  "
              f"bounds={tuple(round(b, 2) for b in g.bounds)}")

    n_r, n_c = tile_grid_shape()
    print(f"[grid] tiling: {n_r} rows x {n_c} cols = {n_r * n_c} tiles "
          f"of {TILE_SIZE_M / 1000:g} km")

    problems = check_grid_consistency(verbose=False)
    for _p in problems:
        print(f'[grid][WARN] {_p}')
    if not problems:
        print('[grid] internal consistency checks passed')

    if args.refresh:
        print("\n[grid] re-measuring from disk...")
        drifted = False
        for res in RESOLUTIONS:
            rep = measure_from_disk(res)
            for src, m in rep["measured"].items():
                if isinstance(m, str):
                    print(f"  {res:>3}m {src:<5}: {m}")
                    continue
                dx, dy, shape_bad = rep["drift"][src]
                ok = dx <= _SNAP_TOL_M and dy <= _SNAP_TOL_M and not shape_bad
                print(f"  {res:>3}m {src:<5}: origin=({m.xmin:.4f}, {m.ymax:.4f}) "
                      f"size={m.width}x{m.height}  "
                      f"drift=({dx:.6f}, {dy:.6f}) m  "
                      f"{'matches CONFIG' if ok else 'DRIFT'}")
                drifted |= not ok
            if not rep["measured"]:
                print(f"  {res:>3}m: no files available to measure "
                      "(data drive not mounted?)")
        if drifted:
            print("\n[grid][ERROR] Files on disk disagree with CONFIG.MASTER_GRID.")
            print("Update CONFIG.MASTER_GRID by hand, deliberately -- tiles already")
            print("written assume the current values.")
            raise SystemExit(1)
        print("\n[grid] CONFIG.MASTER_GRID matches every file measured.")

    raise SystemExit(1 if problems else 0)
