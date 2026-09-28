"""Map of the tiling scheme, at three scales, plus a grid-provenance table.

Four panels, each answering a different question:

  A  NATIONAL     Where are the tiles? Which ones did we keep, which did we
                  throw away, and what does the label coverage look like?

  B  REGIONAL     What does one tile look like against real geography?
                  ~600 km across, tiles outlined and named.

  C  PIXEL        What does a tile CORNER look like up close? 900 m across,
                  with the 100m and 30m pixel edges drawn. This is the panel
                  that shows tile boundaries landing exactly on pixel edges at
                  BOTH resolutions -- the property the whole design depends on.

  D  PROVENANCE   A table of every grid source and how far apart they are, in
                  metres. Numbers, because superimposed lines on a map cannot
                  distinguish "identical" from "off by 44 m".

Outputs land next to this script, in sandbox/.

Usage:
    python sandbox/map_tiles.py
    python sandbox/map_tiles.py --annotate-every 5 --zoom-tile R014C019
"""
import argparse
import os
import sys

import numpy as np

SANDBOX = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(SANDBOX, "..")))

from CONFIG import (
    LABEL_ZARR,
    MASTER_GRID,
    NATIVE_RESOLUTION_M,
    REFERENCE_RASTER,
    RESOLUTIONS,
    TARGET_RESOLUTION_M,
    TILE_GRID_PATH,
    TILE_SIZE_M,
)
from utils.grid import (
    _grid_from_label_zarr,
    _measure_from_raster,
    all_tile_ids,
    get_master_grid,
    parse_tile_id,
    tile_bounds,
    tile_grid_shape,
    tile_id as make_tile_id,
)

HIGHLIGHT = {
    "R014C019": "Saskatoon",
    "R016C020": "Regina",
    "R016C014": "Lethbridge",
    "R017C025": "Winnipeg",
    "R023C039": "Guelph",
    "R017C048": "Fredericton",
}


# ---------------------------------------------------------------------------
# Grid sources
# ---------------------------------------------------------------------------
def collect_grids() -> dict:
    """Every independently-derived grid we can lay hands on."""
    grids = {}
    for res in RESOLUTIONS:
        d = MASTER_GRID[res]
        grids[f"CONFIG {res}m"] = _Spec(d["res"], d["xmin"], d["ymax"],
                                        d["width"], d["height"])
        try:
            g = _measure_from_raster(REFERENCE_RASTER[res])
            grids[f"tif {res}m"] = _Spec(g.res, g.xmin, g.ymax, g.width, g.height)
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] tif {res}m: {type(exc).__name__}: {exc}")
        try:
            if os.path.exists(LABEL_ZARR[res]):
                z = _grid_from_label_zarr(res)
                grids[f"zarr {res}m"] = _Spec(z.res, z.xmin, z.ymax, z.width, z.height)
            else:
                print(f"  [skip] zarr {res}m: not found")
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] zarr {res}m: {type(exc).__name__}: {exc}")
    return grids


class _Spec:
    __slots__ = ("res", "xmin", "ymax", "width", "height")

    def __init__(self, res, xmin, ymax, width, height):
        self.res, self.xmin, self.ymax = res, xmin, ymax
        self.width, self.height = width, height


def provenance_rows(grids: dict) -> list:
    """For each resolution, how far every source sits from the CONFIG value."""
    rows = []
    for res in RESOLUTIONS:
        ref_name = f"CONFIG {res}m"
        ref = grids.get(ref_name)
        if ref is None:
            continue
        for name, g in grids.items():
            if not name.endswith(f"{res}m"):
                continue
            dx = abs(g.xmin - ref.xmin)
            dy = abs(g.ymax - ref.ymax)
            same_shape = (g.width, g.height) == (ref.width, ref.height)
            rows.append((name, g, dx, dy, same_shape))
    return rows


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_kept() -> set:
    if not os.path.exists(TILE_GRID_PATH):
        raise SystemExit(
            f"No tile grid at {TILE_GRID_PATH}.\nRun: python 00_generate_tile_grid.py"
        )
    import geopandas as gpd

    return set(gpd.read_file(TILE_GRID_PATH)["tile_id"])


def load_background(decimate_to_m: float = 2000.0):
    import rasterio

    path = REFERENCE_RASTER[TARGET_RESOLUTION_M]
    with rasterio.open(path) as src:
        factor = max(1, int(round(decimate_to_m / abs(src.transform.a))))
        arr = src.read(1, out_shape=(src.height // factor, src.width // factor),
                       masked=True)
        nodata = src.nodata

    valid = ~np.ma.getmaskarray(arr)
    data = np.ma.getdata(arr)
    if nodata is not None:
        valid &= data != nodata
    valid &= data != -9999

    g = get_master_grid(TARGET_RESOLUTION_M)
    return valid, (g.xmin / 1000, g.xmax / 1000, g.ymin / 1000, g.ymax / 1000)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_national(ax, kept, all_ids, bg, annotate_every, zoom_tile):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Patch, Rectangle

    g = get_master_grid(TARGET_RESOLUTION_M)

    if bg is not None:
        valid, extent = bg
        ax.imshow(np.where(valid, 1.0, np.nan), extent=extent, origin="upper",
                  cmap="Greys", vmin=0, vmax=2.6, interpolation="nearest",
                  zorder=1, rasterized=True)

    kept_p, drop_p = [], []
    for tid in all_ids:
        xmin, ymin, xmax, ymax = tile_bounds(tid, TARGET_RESOLUTION_M)
        r = Rectangle((xmin / 1000, ymin / 1000),
                      (xmax - xmin) / 1000, (ymax - ymin) / 1000)
        (kept_p if tid in kept else drop_p).append(r)

    ax.add_collection(PatchCollection(drop_p, facecolor="none", edgecolor="#cccccc",
                                      linewidth=0.35, zorder=2))
    ax.add_collection(PatchCollection(kept_p, facecolor="#2e8b57", alpha=0.30,
                                      edgecolor="#1d5c39", linewidth=0.5, zorder=3))

    for tid, name in HIGHLIGHT.items():
        if tid not in kept:
            continue
        xmin, ymin, xmax, ymax = tile_bounds(tid, TARGET_RESOLUTION_M)
        ax.add_patch(Rectangle((xmin / 1000, ymin / 1000),
                               (xmax - xmin) / 1000, (ymax - ymin) / 1000,
                               facecolor="#d95f02", alpha=0.85, edgecolor="k",
                               linewidth=1.0, zorder=5))
        ax.annotate(f"{name}\n{tid}", xy=((xmin + xmax) / 2000, (ymin + ymax) / 2000),
                    xytext=(0, -30), textcoords="offset points", ha="center",
                    va="top", fontsize=7, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white",
                              ec="#d95f02", lw=0.6, alpha=0.92))

    if annotate_every:
        for tid in all_ids:
            row, col = parse_tile_id(tid)
            if row % annotate_every or col % annotate_every or tid not in kept:
                continue
            xmin, ymin, xmax, ymax = tile_bounds(tid, TARGET_RESOLUTION_M)
            ax.text((xmin + xmax) / 2000, (ymin + ymax) / 2000, tid, ha="center",
                    va="center", fontsize=4.0, color="#14402a", zorder=4)

    # Where panel B is looking
    zb = tile_bounds(zoom_tile, TARGET_RESOLUTION_M)
    cx, cy = (zb[0] + zb[2]) / 2, (zb[1] + zb[3]) / 2
    half = 300_000
    ax.add_patch(Rectangle(((cx - half) / 1000, (cy - half) / 1000),
                           2 * half / 1000, 2 * half / 1000,
                           facecolor="none", edgecolor="#7570b3", lw=1.8,
                           ls="--", zorder=7))
    ax.annotate("panel B", xy=((cx - half) / 1000, (cy + half) / 1000),
                xytext=(3, 6), textcoords="offset points", fontsize=8,
                color="#7570b3", weight="bold", zorder=7)

    pad = 60
    ax.set_xlim(g.xmin / 1000 - pad, g.xmax / 1000 + pad)
    ax.set_ylim(g.ymin / 1000 - pad, g.ymax / 1000 + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("Albers easting (km)", fontsize=9)
    ax.set_ylabel("Albers northing (km)", fontsize=9)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    dropped = len(all_ids) - len(kept)
    handles = [
        Patch(facecolor="#bdbdbd", edgecolor="none", label="AAFC label coverage"),
        Patch(facecolor="#2e8b57", alpha=0.30, edgecolor="#1d5c39",
              label=f"tile kept ({len(kept):,})"),
        Patch(facecolor="none", edgecolor="#cccccc",
              label=f"tile dropped, no labels ({dropped:,})"),
        Patch(facecolor="#d95f02", alpha=0.85, edgecolor="k", label="sandbox test tile"),
    ]
    if bg is None:
        handles.pop(0)
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.94)

    x0, y0 = g.xmin / 1000 + 250, g.ymin / 1000 + 120
    ax.plot([x0, x0 + 500], [y0, y0], "k-", lw=2.4, zorder=8, solid_capstyle="butt")
    ax.text(x0 + 250, y0 + 42, "500 km", ha="center", fontsize=8, zorder=8)

    ax.set_title("A — National: the 102 km tile lattice", fontsize=11, pad=8,
                 loc="left", weight="bold")


def panel_regional(ax, kept, bg, zoom_tile, half_m=300_000):
    from matplotlib.patches import Rectangle

    zb = tile_bounds(zoom_tile, TARGET_RESOLUTION_M)
    cx, cy = (zb[0] + zb[2]) / 2, (zb[1] + zb[3]) / 2

    if bg is not None:
        valid, extent = bg
        ax.imshow(np.where(valid, 1.0, np.nan), extent=extent, origin="upper",
                  cmap="Greys", vmin=0, vmax=2.6, interpolation="nearest",
                  zorder=1, rasterized=True)

    row0, col0 = parse_tile_id(zoom_tile)
    n_rows, n_cols = tile_grid_shape()
    span = int(half_m // TILE_SIZE_M) + 1
    for dr in range(-span, span + 1):
        for dc in range(-span, span + 1):
            r, c = row0 + dr, col0 + dc
            if not (0 <= r < n_rows and 0 <= c < n_cols):
                continue
            tid = make_tile_id(r, c)
            xmin, ymin, xmax, ymax = tile_bounds(tid, TARGET_RESOLUTION_M)
            inside = tid in kept
            ax.add_patch(Rectangle(
                (xmin / 1000, ymin / 1000), (xmax - xmin) / 1000, (ymax - ymin) / 1000,
                facecolor="#d95f02" if tid == zoom_tile else
                          ("#2e8b57" if inside else "none"),
                alpha=0.75 if tid == zoom_tile else (0.22 if inside else 1.0),
                edgecolor="k" if tid == zoom_tile else "#1d5c39",
                linewidth=1.6 if tid == zoom_tile else 0.8, zorder=3))
            ax.text((xmin + xmax) / 2000, (ymin + ymax) / 2000, tid,
                    ha="center", va="center", fontsize=6.5, zorder=4,
                    color="k" if tid == zoom_tile else "#14402a")

    ax.set_xlim((cx - half_m) / 1000, (cx + half_m) / 1000)
    ax.set_ylim((cy - half_m) / 1000, (cy + half_m) / 1000)
    ax.set_aspect("equal")
    ax.set_xlabel("easting (km)", fontsize=8)
    ax.set_ylabel("northing (km)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(f"B — Regional: {2 * half_m / 1000:g} km around {zoom_tile}\n"
                 f"each square is one processing job",
                 fontsize=10, pad=6, loc="left", weight="bold")


def panel_pixel(ax, zoom_tile, span_m=900.0):
    """A tile CORNER at pixel scale, with both grids drawn.

    The claim being illustrated: the tile boundary coincides with a 100m pixel
    edge AND a 30m pixel edge simultaneously. That is what makes a tile an exact
    integer block of both grids, and why Step 3 can drop a tile into a Zarr
    region with no resampling.

    The tile edge is therefore drawn as a translucent BAND UNDERNEATH the pixel
    lines plus a thin dashed line on top, rather than a solid opaque line -- an
    opaque line would cover the very pixel edges it is supposed to sit on, which
    defeats the purpose of the panel.
    """
    g100 = get_master_grid(TARGET_RESOLUTION_M)
    g30 = get_master_grid(NATIVE_RESOLUTION_M)
    xmin, ymin, xmax, ymax = tile_bounds(zoom_tile, TARGET_RESOLUTION_M)

    # The tile's south-west corner sits at the origin of this panel.
    cx, cy = xmin, ymin
    x0, x1 = cx - span_m / 2, cx + span_m / 2
    y0, y1 = cy - span_m / 2, cy + span_m / 2

    def edges(origin, res, lo, hi):
        k0 = int(np.floor((lo - origin) / res))
        k1 = int(np.ceil((hi - origin) / res))
        return [origin + k * res for k in range(k0, k1 + 1)]

    # 1. Tile edge as a wide translucent highlight, BEHIND everything.
    ax.axvline(0, color="#d95f02", lw=11, alpha=0.22, zorder=1)
    ax.axhline(0, color="#d95f02", lw=11, alpha=0.22, zorder=1)

    # 2. Pixel grids on top of it, fully visible.
    for x in edges(g30.xmin, 30.0, x0, x1):
        ax.axvline(x - cx, color="#1b9e77", lw=0.8, alpha=0.85, zorder=3)
    for y in edges(g30.ymax, 30.0, y0, y1):
        ax.axhline(y - cy, color="#1b9e77", lw=0.8, alpha=0.85, zorder=3)
    for x in edges(g100.xmin, 100.0, x0, x1):
        ax.axvline(x - cx, color="#3288bd", lw=1.6, alpha=0.9, zorder=4)
    for y in edges(g100.ymax, 100.0, y0, y1):
        ax.axhline(y - cy, color="#3288bd", lw=1.6, alpha=0.9, zorder=4)

    # 3. Tile edge again, thin and dashed, so it reads as a boundary without
    #    hiding the pixel lines it sits on. The gaps in the dashes are where
    #    you can see blue and green passing straight underneath.
    ax.axvline(0, color="k", lw=1.3, ls=(0, (6, 5)), zorder=6)
    ax.axhline(0, color="k", lw=1.3, ls=(0, (6, 5)), zorder=6)

    # 4. Mark the 300 m alignment period -- where 30m and 100m edges coincide.
    for k in range(int(-span_m // 600) - 1, int(span_m // 300) + 2):
        d = k * 300.0
        if abs(d) <= span_m / 2:
            ax.plot([d], [-span_m / 2], marker="^", ms=5, color="#7570b3",
                    clip_on=False, zorder=7)
            ax.plot([-span_m / 2], [d], marker=">", ms=5, color="#7570b3",
                    clip_on=False, zorder=7)

    ax.plot(0, 0, "o", ms=10, mfc="#d95f02", mec="k", mew=1.3, zorder=8)
    ax.annotate("tile corner\n(all three coincide)", xy=(0, 0),
                xytext=(span_m * 0.13, span_m * 0.16), fontsize=7,
                ha="left", zorder=9,
                arrowprops=dict(arrowstyle="->", lw=1.0, color="k"),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888", lw=0.6))

    ax.set_xlim(-span_m / 2, span_m / 2)
    ax.set_ylim(-span_m / 2, span_m / 2)
    ax.set_aspect("equal")
    ax.set_xlabel("metres from tile corner", fontsize=8)
    ax.set_ylabel("metres from tile corner", fontsize=8)
    ax.set_xticks(np.arange(-span_m / 2, span_m / 2 + 1, 150))
    ax.set_yticks(np.arange(-span_m / 2, span_m / 2 + 1, 150))
    ax.tick_params(labelsize=7)

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0], [0], color="#3288bd", lw=1.6, label="100 m pixel edges"),
        Line2D([0], [0], color="#1b9e77", lw=0.8, label="30 m pixel edges"),
        Line2D([0], [0], color="k", lw=1.3, ls=(0, (6, 5)),
               label=f"tile edge ({zoom_tile})"),
        Line2D([0], [0], color="#7570b3", marker="^", ls="none", ms=5,
               label="300 m: both grids coincide"),
    ], fontsize=6.8, loc="upper right", framealpha=0.95)

    ax.set_title(f"C — Pixel scale: SW corner of {zoom_tile}, {span_m:g} m across\n"
                 "the tile edge lies on a 100 m AND a 30 m pixel edge",
                 fontsize=10, pad=6, loc="left", weight="bold")


def panel_provenance(ax, grids, kept, all_ids):
    ax.axis("off")
    rows = provenance_rows(grids)

    lines = ["D — Grid provenance", ""]
    lines.append(f"{'source':<18}{'origin x':>17}{'width':>9}{'Δ from CONFIG':>16}")
    lines.append("-" * 62)
    worst = 0.0
    for name, g, dx, dy, same_shape in rows:
        d = max(dx, dy)
        worst = max(worst, d if same_shape else 1e9)
        verdict = "identical" if (d < 1e-3 and same_shape) else (
            "SHAPE DIFFERS" if not same_shape else f"{d:.4f} m")
        lines.append(f"{name:<18}{g.xmin:>17.4f}{g.width:>9,}{verdict:>16}")
    lines.append("")

    if worst < 1e-3:
        lines.append("All sources agree exactly. Feature pixel (i,j) and")
        lines.append("label pixel (i,j) are the same ground.")
    else:
        lines.append("*** SOURCES DISAGREE — run verify_alignment.py ***")

    lines += ["", "-" * 62, ""]
    dropped = len(all_ids) - len(kept)
    lines.append(f"tiles total      {len(all_ids):>8,}")
    lines.append(f"  kept           {len(kept):>8,}  ({len(kept) / len(all_ids):.0%})")
    lines.append(f"  dropped        {dropped:>8,}")
    lines.append(f"jobs (13 years)  {len(kept) * 13:>8,}")
    lines += ["", "Note: 100 / 30 = 3.33, so individual pixels do NOT",
              "nest. The grids re-coincide every 300 m, and the",
              "102,000 m tile size is 340 × 300 m — which is why",
              "panel C shows tile edges on pixel edges at both scales."]

    ax.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=7.6,
            family="monospace", transform=ax.transAxes)


# ---------------------------------------------------------------------------
def main(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("Collecting grids...")
    grids = collect_grids()
    for name, g, dx, dy, same in provenance_rows(grids):
        flag = "identical" if (max(dx, dy) < 1e-3 and same) else f"{max(dx, dy):.4f} m"
        print(f"  {name:<18} vs CONFIG: dx={dx:.6f} dy={dy:.6f}  {flag}")

    kept = load_kept()
    all_ids = all_tile_ids()
    if args.zoom_tile not in kept:
        print(f"[warn] --zoom-tile {args.zoom_tile} is not a retained tile; "
              "panels B and C will still draw it")

    bg = load_background(args.decimate_to) if args.background else None

    fig = plt.figure(figsize=(17, 15))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1.0],
                          hspace=0.20, wspace=0.26)

    panel_national(fig.add_subplot(gs[0, :]), kept, all_ids, bg,
                   args.annotate_every, args.zoom_tile)
    panel_regional(fig.add_subplot(gs[1, 0]), kept, bg, args.zoom_tile)
    panel_pixel(fig.add_subplot(gs[1, 1]), args.zoom_tile, args.pixel_span_m)
    panel_provenance(fig.add_subplot(gs[1, 2]), grids, kept, all_ids)

    fig.suptitle(
        "HLS feature cube — tiling scheme on the AAFC/NRCan master grid "
        "(Albers Equal Area)",
        fontsize=14, y=0.995)

    out = args.out if os.path.isabs(args.out) else os.path.join(SANDBOX, args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for ext, dpi in (("png", 200), ("pdf", 300)):
        fig.savefig(f"{out}.{ext}", dpi=dpi, bbox_inches="tight")
        print(f"\nWrote {out}.{ext}")

    dropped = len(all_ids) - len(kept)
    print(f"\n{len(all_ids):,} tiles total, {len(kept):,} kept, {dropped:,} dropped")
    print(f"{len(kept):,} tiles x 13 years = {len(kept) * 13:,} processing jobs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Map the tiling scheme at three scales")
    ap.add_argument("--out", default="tiling_scheme",
                    help="Output path without extension (relative paths land in sandbox/)")
    ap.add_argument("--annotate-every", type=int, default=0,
                    help="Label every Nth tile on the national panel (try 5)")
    ap.add_argument("--zoom-tile", default="R014C019",
                    help="Tile to feature in panels B and C")
    ap.add_argument("--pixel-span-m", type=float, default=900.0,
                    help="Width of panel C in metres (900 = 3 x the 300 m alignment period)")
    ap.add_argument("--decimate-to", type=float, default=2000.0)
    ap.add_argument("--background", action="store_true", default=True)
    ap.add_argument("--no-background", dest="background", action="store_false")
    main(ap.parse_args())
