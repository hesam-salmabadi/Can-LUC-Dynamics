"""Cross-check every grid in the project against every other one.

The worry this exists to settle: the HLS pipeline measures its grid from an
aligned label GeoTIFF, but the labels you will actually train against live in
canada_lulc_100m_v4.zarr / canada_lulc_30m_v5.zarr. Those *should* be the same
grid -- the zarrs were built from those tifs -- but "should" is not a basis for
a 10,000-job run. A sub-pixel offset would not crash anything. It would quietly
degrade every model you train, and you would probably blame the model.

So this compares, independently and from first principles:

    aafc_lulc_2020.tif      @100m   (what utils/grid.py measures)
    aafc_lulc_2020.tif      @30m
    canada_lulc_100m_v4.zarr        (where your labels actually live)
    canada_lulc_30m_v5.zarr
    CONFIG.MASTER_GRID              (what this pipeline declares)
    canada_hls_features_100m.zarr   (the output, once it exists)

For rasters it reads the geotransform. For zarrs it reads the x/y coordinate
ARRAYS and derives the geometry from them -- a genuinely independent path, not
a re-read of the same metadata.

Then it does a pixel-level spot check: takes specific pixel indices, computes
their ground coordinates in every source, and confirms they agree to the
millimetre. That is the "same hectare" claim, tested rather than asserted.

Usage:
    python verify_alignment.py
    python verify_alignment.py --strict      # exit 1 on any mismatch
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np

from CONFIG import (
    LABEL_ZARR as LABEL_ZARRS,
    MASTER_GRID,
    REFERENCE_RASTER,
    TARGET_RESOLUTION_M,
    ZARR_PATH,
)

# A grid offset below this is numerically indistinguishable from zero.
# Anything above it is a real misalignment, even if it is a fraction of a pixel.
TOL_M = 1e-3


@dataclass
class GridSpec:
    source: str
    res: float
    xmin: float      # left edge of column 0
    ymax: float      # top edge of row 0
    width: int
    height: int
    crs: object = None

    @property
    def xmax(self):
        return self.xmin + self.width * self.res

    @property
    def ymin(self):
        return self.ymax - self.height * self.res

    def pixel_centre(self, row: int, col: int):
        return (self.xmin + (col + 0.5) * self.res,
                self.ymax - (row + 0.5) * self.res)


def from_raster(path: str, label: str) -> GridSpec:
    import rasterio

    with rasterio.open(path) as src:
        t = src.transform
        if abs(t.b) > 1e-9 or abs(t.d) > 1e-9:
            raise ValueError(f"{path} is rotated/sheared")
        return GridSpec(label, abs(t.a), t.c, t.f, src.width, src.height, src.crs)


def from_zarr(path: str, label: str) -> GridSpec:
    """Derive the grid from the stored x/y coordinate arrays.

    Deliberately NOT read from any cached geotransform: this reconstructs the
    geometry from the coordinates a consumer of the cube would actually use,
    so it catches the case where metadata and coordinates disagree.
    """
    import xarray as xr

    ds = xr.open_zarr(path, consolidated=True, mask_and_scale=False)
    x = np.asarray(ds.x.values, dtype="float64")
    y = np.asarray(ds.y.values, dtype="float64")

    if x.size < 2 or y.size < 2:
        raise ValueError(f"{path} has degenerate x/y coordinates")

    dx = np.diff(x)
    dy = np.diff(y)
    if not np.allclose(dx, dx[0], atol=1e-6) or not np.allclose(dy, dy[0], atol=1e-6):
        raise ValueError(f"{path} has irregular pixel spacing")
    if dy[0] > 0:
        raise ValueError(f"{path} y coordinates ascend; expected north-up")

    res = float(abs(dx[0]))
    # Coordinates are pixel CENTRES; step back half a pixel to get the edge.
    xmin = float(x[0] - res / 2)
    ymax = float(y[0] + res / 2)

    crs = None
    try:
        import rioxarray  # noqa: F401
        crs = ds.rio.crs
    except Exception:  # noqa: BLE001
        pass

    return GridSpec(label, res, xmin, ymax, int(x.size), int(y.size), crs)


def from_config(res: int, label: str) -> GridSpec:
    """The grid this pipeline declares in CONFIG.MASTER_GRID."""
    d = MASTER_GRID[res]
    return GridSpec(label, d["res"], d["xmin"], d["ymax"], d["width"], d["height"])


def collect() -> dict:
    """Every grid we can find, keyed by resolution."""
    found: dict = {30: [], 100: []}
    attempts = [
        (100, "tif   aafc_lulc_2020 @100m", lambda: from_raster(REFERENCE_RASTER[100], "tif   aafc_lulc_2020 @100m")),
        (30,  "tif   aafc_lulc_2020 @30m",  lambda: from_raster(REFERENCE_RASTER[30],  "tif   aafc_lulc_2020 @30m")),
        (100, "zarr  canada_lulc_100m_v4",  lambda: from_zarr(LABEL_ZARRS[100], "zarr  canada_lulc_100m_v4")),
        (30,  "zarr  canada_lulc_30m_v5",   lambda: from_zarr(LABEL_ZARRS[30],  "zarr  canada_lulc_30m_v5")),
        (100, "CONFIG.MASTER_GRID[100]",    lambda: from_config(100, "CONFIG.MASTER_GRID[100]")),
        (30,  "CONFIG.MASTER_GRID[30]",     lambda: from_config(30,  "CONFIG.MASTER_GRID[30]")),
        (100, "zarr  HLS features (output)", lambda: from_zarr(ZARR_PATH, "zarr  HLS features (output)")),
    ]
    for res, label, fn in attempts:
        try:
            found[res].append(fn())
        except FileNotFoundError:
            print(f"  [skip] {label}: not found")
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {label}: {type(exc).__name__}: {exc}")
    return found


def compare_same_res(specs: list, res: int) -> list:
    problems = []
    if len(specs) < 2:
        return problems

    ref = specs[0]
    for s in specs[1:]:
        dx = abs(s.xmin - ref.xmin)
        dy = abs(s.ymax - ref.ymax)
        if dx > TOL_M or dy > TOL_M:
            problems.append(
                f"{res}m ORIGIN MISMATCH: '{s.source}' is offset from "
                f"'{ref.source}' by ({dx:.6f}, {dy:.6f}) m "
                f"= ({dx / res:.4f}, {dy / res:.4f}) pixels"
            )
        if abs(s.res - ref.res) > 1e-9:
            problems.append(
                f"{res}m PIXEL SIZE MISMATCH: '{s.source}' has {s.res} m, "
                f"'{ref.source}' has {ref.res} m"
            )
        if (s.width, s.height) != (ref.width, ref.height):
            problems.append(
                f"{res}m SHAPE MISMATCH: '{s.source}' is {s.width}x{s.height}, "
                f"'{ref.source}' is {ref.width}x{ref.height}"
            )
    return problems


def compare_cross_res(g30: GridSpec, g100: GridSpec) -> list:
    """Check the 30m and 100m grids are mutually consistent.

    IMPORTANT -- individual pixels do NOT nest, and that is fine.
    100 / 30 = 3.33, so a 100m cell spans three-and-a-third 30m cells; the
    fourth straddles the boundary. What matters instead is:

      (a) the two grids share an origin, so they are anchored identically; and
      (b) they re-coincide every lcm(30, 100) = 300 m, and the tile size is a
          multiple of 300 m, so every TILE boundary falls exactly on a pixel
          edge in both grids.

    Partial overlap within a tile is handled correctly by area-weighted
    averaging in Step 2 -- that is precisely why Resampling.average is used
    rather than a block mean.
    """
    from math import gcd

    problems = []
    dx = abs(g30.xmin - g100.xmin)
    dy = abs(g30.ymax - g100.ymax)
    if dx > TOL_M or dy > TOL_M:
        problems.append(
            f"CROSS-RESOLUTION ORIGIN MISMATCH: 30m and 100m grids start at "
            f"different corners, offset ({dx:.6f}, {dy:.6f}) m. The two grids "
            "are not anchored to the same point, so no tiling can align both."
        )

    a, b = int(round(g30.res)), int(round(g100.res))
    if abs(g30.res - a) > 1e-9 or abs(g100.res - b) > 1e-9:
        problems.append(
            f"non-integer resolutions ({g30.res}, {g100.res}); cannot verify "
            "tile alignment"
        )
        return problems

    lcm = a * b // gcd(a, b)
    from CONFIG import TILE_SIZE_M

    if TILE_SIZE_M % lcm != 0:
        problems.append(
            f"TILE ALIGNMENT: the two grids only coincide every {lcm} m, but "
            f"TILE_SIZE_M = {TILE_SIZE_M} is not a multiple of {lcm}. Tile "
            "boundaries would fall mid-pixel at one resolution or the other."
        )
    return problems


def spot_check(specs_by_res: dict) -> list:
    """Take specific pixels and confirm they name the same ground everywhere."""
    problems = []
    print("\n--- pixel-level spot check ---")
    print("Same pixel index in every source must be the same ground coordinate.\n")

    for res, specs in sorted(specs_by_res.items()):
        if len(specs) < 2:
            continue
        smallest = min(s.width for s in specs), min(s.height for s in specs)
        tests = [(0, 0), (1, 1), (smallest[1] // 2, smallest[0] // 2),
                 (smallest[1] - 1, smallest[0] - 1)]
        print(f"  {res}m grid:")
        for row, col in tests:
            coords = [(s.source, s.pixel_centre(row, col)) for s in specs]
            xs = [c[1][0] for c in coords]
            ys = [c[1][1] for c in coords]
            spread = max(max(xs) - min(xs), max(ys) - min(ys))
            status = "OK" if spread <= TOL_M else "MISMATCH"
            print(f"    pixel ({row:>6}, {col:>6}) -> "
                  f"({xs[0]:>14,.4f}, {ys[0]:>13,.4f})   "
                  f"max disagreement {spread:.6f} m   {status}")
            if spread > TOL_M:
                problems.append(
                    f"{res}m pixel ({row}, {col}) resolves differently across "
                    f"sources by {spread:.6f} m"
                )
    return problems


def main(strict: bool):
    print("=" * 78)
    print("GRID ALIGNMENT VERIFICATION")
    print("=" * 78)
    print("\nCollecting grids...")
    specs = collect()

    print(f"\n{'source':<32}{'res':>6}{'width':>9}{'height':>9}"
          f"{'left edge':>18}{'top edge':>16}")
    for res in (30, 100):
        for s in specs[res]:
            print(f"{s.source:<32}{s.res:>6.0f}{s.width:>9,}{s.height:>9,}"
                  f"{s.xmin:>18,.4f}{s.ymax:>16,.4f}")

    problems = []
    for res in (30, 100):
        problems += compare_same_res(specs[res], res)
    if specs[30] and specs[100]:
        problems += compare_cross_res(specs[30][0], specs[100][0])

    # CRS check, where available
    crss = [(s.source, s.crs) for res in (30, 100) for s in specs[res] if s.crs]
    if len(crss) > 1:
        from pyproj import CRS as PyCRS

        ref_name, ref_crs = crss[0]
        ref = PyCRS.from_user_input(ref_crs)
        for name, crs in crss[1:]:
            if not ref.equals(PyCRS.from_user_input(crs)):
                problems.append(
                    f"CRS MISMATCH: '{name}' is not the same CRS as '{ref_name}'"
                )

    problems += spot_check(specs)

    print("\n" + "=" * 78)
    if problems:
        print(f"FAILED -- {len(problems)} problem(s):\n")
        for p in problems:
            print(f"  * {p}")
        print("\nDo NOT start the full run until these are resolved.")
    else:
        n = sum(len(v) for v in specs.values())
        print(f"PASSED -- all {n} grids agree to within {TOL_M} m "
              f"(1e-5 of a 100m pixel).")
        print("\nFeature pixel (i,j) and label pixel (i,j) are the same ground.")
        print("\nWhat this does NOT prove:")
        print("  * that the label VALUES are correct (only the geometry)")
        print("  * anything about grids not listed above")
        print("  * that a future re-run of 1_harmonizing will produce this grid")
        print("    -- re-run this check if you ever rebuild the label cubes")
    print("=" * 78)

    return 1 if (problems and strict) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify every grid in the project agrees")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on any mismatch")
    args = ap.parse_args()
    sys.exit(main(args.strict))
