"""Which tile covers this place?

Turns a latitude/longitude into a tile_id, so you can pick a test square over
somewhere you actually recognise instead of a random R012C034.

Usage:
    python sandbox/find_tiles.py --presets
    python sandbox/find_tiles.py --lat 52.13 --lon -106.67       # Saskatoon
    python sandbox/find_tiles.py --lat 52.13 --lon -106.67 --neighbours
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pyproj import Transformer

from CONFIG import TARGET_CRS, TARGET_RESOLUTION_M, TILE_SIZE_PX_100M
from utils.grid import get_master_grid, tile_bounds, tile_grid_shape, tile_id

# Places that make good first test squares: dense, varied, well-labelled.
PRESETS = {
    "saskatoon":  (52.13, -106.67, "Prairie cropland, big fields, clear skies"),
    "regina":     (50.45, -104.62, "Prairie cropland + grassland mix"),
    "lethbridge": (49.69, -112.84, "Irrigated + dryland cropland, semi-arid"),
    "winnipeg":   (49.90,  -97.14, "Red River valley cropland + urban edge"),
    "guelph":     (43.54,  -80.25, "Mixed farm/forest/urban, small fields, cloudier"),
    "fredericton":(45.96,  -66.64, "Forest-dominated, small clearings, very cloudy"),
}


def locate(lat: float, lon: float):
    g = get_master_grid(TARGET_RESOLUTION_M)
    tx = Transformer.from_crs(4326, TARGET_CRS, always_xy=True)
    x, y = tx.transform(lon, lat)

    col_px = (x - g.xmin) / g.res
    row_px = (g.ymax - y) / g.res
    if not (0 <= col_px < g.width and 0 <= row_px < g.height):
        raise SystemExit(
            f"({lat}, {lon}) falls outside the master grid.\n"
            f"  projected to ({x:.0f}, {y:.0f}); grid covers "
            f"x {g.xmin:.0f}..{g.xmax:.0f}, y {g.ymin:.0f}..{g.ymax:.0f}\n"
            "Remember the master grid stops around 66 degrees North."
        )

    col = int(col_px // TILE_SIZE_PX_100M)
    row = int(row_px // TILE_SIZE_PX_100M)
    return tile_id(row, col), row, col, x, y


def describe(tid: str):
    xmin, ymin, xmax, ymax = tile_bounds(tid, TARGET_RESOLUTION_M)
    inv = Transformer.from_crs(TARGET_CRS, 4326, always_xy=True)
    w, s = inv.transform(xmin, ymin)
    e, n = inv.transform(xmax, ymax)
    from utils.grid import tile_shape

    r100 = tile_shape(tid, 100)
    r30 = tile_shape(tid, 30)
    print(f"  {tid}: {r100[1]}x{r100[0]} px @100m, {r30[1]}x{r30[0]} px @30m")
    print(f"          approx lon {w:.2f}..{e:.2f}, lat {s:.2f}..{n:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Find the tile_id covering a lat/lon")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--presets", action="store_true", help="Show suggested test locations")
    ap.add_argument("--neighbours", action="store_true", help="Also list the 8 surrounding tiles")
    args = ap.parse_args()

    n_rows, n_cols = tile_grid_shape()
    print(f"Master grid tiling: {n_rows} rows x {n_cols} cols\n")

    if args.presets or (args.lat is None or args.lon is None):
        print("Suggested test locations:\n")
        for name, (lat, lon, why) in PRESETS.items():
            try:
                tid, *_ = locate(lat, lon)
                print(f"  {name:12s} {tid}   {why}")
            except SystemExit as exc:
                print(f"  {name:12s} (outside grid) {exc}")
        print("\nThen:  python sandbox/find_tiles.py --lat <LAT> --lon <LON>")
        raise SystemExit(0)

    tid, row, col, x, y = locate(args.lat, args.lon)
    print(f"({args.lat}, {args.lon}) -> Albers ({x:.0f}, {y:.0f}) -> tile {tid}\n")
    describe(tid)

    if args.neighbours:
        print("\nNeighbours (useful if you want two adjacent squares to check the seam):")
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                r, c = row + dr, col + dc
                if 0 <= r < n_rows and 0 <= c < n_cols:
                    print(f"  {tile_id(r, c)}  ({'N' if dr < 0 else 'S' if dr else ''}"
                          f"{'W' if dc < 0 else 'E' if dc else ''})")
