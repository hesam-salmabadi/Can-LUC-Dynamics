"""Time and cost estimate built from the REAL manifests, not from one tile.

The first version of the estimate assumed a flat 199 granules per tile-year,
measured from a single tile (R014C019) in a single year (2020). The manifests
show that assumption is wrong in two ways that matter:

  1. Granule count rises steeply with year. Sentinel-2A launched mid-2015 and
     2B in 2017, so 2013-2015 have a fraction of the coverage of 2022-2025.
     A "tile-year" is not a unit of constant cost.

  2. Some tiles return zero granules in every year -- open water, mostly
     Hudson Bay, where there are no land MGRS tiles to image. They cost
     nothing and should not be counted in the total.

Runs against whatever manifests exist, so it is usable while step 01 is still
going; it reports how much of the grid it has seen.

Usage:
    python sandbox/estimate_from_manifests.py
    python sandbox/estimate_from_manifests.py --mbps 400 --gb-per-granule 0.075
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from CONFIG import MANIFEST_DIR, YEARS

NAME_RE = re.compile(r"(R\d+C\d+)_(\d{4})\.json$")

# --- MEASURED on R014C019/2020, 282 granules, Mac mini 16 GB ----------------
# Per-granule compute cost, after the overlap-skip change. Read+mask dominates
# and scales with granule count; percentiles scale with the tile, not the
# granule count, so they are carried as a fixed per-tile-year term.
SEC_PER_GRANULE = (3160.5 * (1 - 1416 / 6768) + 323.2 * (1 - 1416 / 6768)) / 282
SEC_FIXED_PER_TILEYEAR = 247.6 + 53.7 + 50.9      # percentiles + fmask + other
GB_PER_GRANULE = 21.1 / 282                        # all 7 assets


def load():
    rows = []
    for path in glob.glob(os.path.join(MANIFEST_DIR, "*.json")):
        m = NAME_RE.search(os.path.basename(path))
        if not m:
            continue
        try:
            n = len(json.load(open(path))["granules"])
        except Exception:  # noqa: BLE001 - a half-written manifest mid-run
            continue
        rows.append((m.group(1), int(m.group(2)), n))
    return rows


def subset(rows, tiles, years):
    """Cost a specific list of tiles, e.g. a pilot region.

    Reported separately from the national estimate because a pilot's whole
    point is that its numbers are its own -- the Toronto block is roughly
    double the national average granule density, so scaling the national
    per-tile figure would understate it by 2x.
    """
    tiles = set(tiles)
    sel = [(t, y, n) for t, y, n in rows if t in tiles and (not years or y in years)]
    if not sel:
        raise SystemExit(f"No manifests for tiles {sorted(tiles)}")

    by_year = defaultdict(int)
    for _, y, n in sel:
        by_year[y] += n
    gran = sum(n for _, _, n in sel)
    ty = len(sel)

    print(f"\n{'=' * 72}\nPILOT: {len(tiles)} tiles x {len(by_year)} years "
          f"= {ty} tile-years\n{'=' * 72}")
    print(f"  tiles: {', '.join(sorted(tiles))}")
    print(f"\n{'year':>6}{'granules':>11}{'per tile':>10}")
    for y in sorted(by_year):
        print(f"{y:>6}{by_year[y]:>11,}{by_year[y] / len(tiles):>10.0f}")

    gb = gran * GB_PER_GRANULE
    compute_h = (gran * SEC_PER_GRANULE + ty * SEC_FIXED_PER_TILEYEAR) / 3600
    print(f"\n  total granules      {gran:>10,}")
    print(f"  download            {gb:>10,.0f} GB")
    print(f"  compute             {compute_h:>10.1f} h")
    for mbps in (188, 400):
        dl = gb * 8 / (mbps / 1000) / 3600
        print(f"  LOCAL at {mbps:>3} Mbps  {compute_h + dl:>10.1f} h "
              f"= {(compute_h + dl) / 24:.1f} days   (download {dl:.1f} h)")
    ih = compute_h / 8
    print(f"  AWS 1 instance      {ih:>10.1f} h = {ih / 24:.1f} days   "
          f"spot ${ih * 1.15:,.0f}   on-demand ${ih * 2.856:,.0f}")


def main(mbps: float, gb_per_granule: float, tiles_total: int,
         tiles=None, years=None):
    rows = load()
    if not rows:
        raise SystemExit(f"No manifests found in {MANIFEST_DIR}")

    if tiles:
        subset(rows, tiles, years)
        return

    by_year = defaultdict(list)
    by_tile = defaultdict(int)
    for tile, year, n in rows:
        by_year[year].append(n)
        by_tile[tile] += n

    tiles_seen = len(by_tile)
    dead = [t for t, tot in by_tile.items() if tot == 0]
    live = tiles_seen - len(dead)

    print(f"manifests read : {len(rows):,}")
    print(f"tiles seen     : {tiles_seen:,} of {tiles_total:,} "
          f"({tiles_seen / tiles_total:.0%} of the grid)")
    print(f"tiles with ZERO granules in every year: {len(dead):,} "
          f"({len(dead) / max(1, tiles_seen):.1%}) -- open water, no cost")
    print(f"tiles that will actually be processed : {live:,}\n")

    print("granules per tile-year, by year (live tiles only):")
    print(f"{'year':>6}{'tiles':>8}{'mean':>8}{'median':>8}{'p90':>7}{'max':>7}")
    year_mean = {}
    for y in sorted(by_year):
        v = sorted(x for x in by_year[y] if x > 0)
        if not v:
            continue
        year_mean[y] = sum(v) / len(v)
        print(f"{y:>6}{len(v):>8}{year_mean[y]:>8.0f}"
              f"{v[len(v) // 2]:>8}{v[int(.9 * len(v))]:>7}{v[-1]:>7}")

    if len(year_mean) > 3:
        early = [year_mean[y] for y in sorted(year_mean)[:3]]
        late = [year_mean[y] for y in sorted(year_mean)[-3:]]
        print(f"\n  earliest 3 years average {sum(early)/3:>5.0f} granules/tile-year")
        print(f"  latest   3 years average {sum(late)/3:>5.0f} granules/tile-year"
              f"   ({sum(late)/sum(early):.1f}x more)")
        print("  -> a tile-year is NOT a constant unit of cost, and an early-year")
        print("     composite is built from far fewer observations. See the note")
        print("     at the end.")

    # ---- scenarios, costed with the real per-year means -------------------
    scen = {
        "A annual 2015-2025": list(range(2015, 2026)),
        "B every 2nd 2015-2025": list(range(2015, 2026, 2)),
        "C 2015 / 2020 / 2025": [2015, 2020, 2025],
        "D 2018-2025 annual": list(range(2018, 2026)),
        "E FULL 2013-2025": list(range(2013, 2026)),
    }
    scale = live / max(1, tiles_seen)   # 1.0; kept explicit if grid is partial
    fill = tiles_total / max(1, tiles_seen)

    print(f"\nprojected to the full grid (x{fill:.2f} for unseen tiles)")
    print(f"{'scenario':<24}{'granules':>12}{'TB':>8}{'Mac days':>10}"
          f"{'AWS $ spot':>12}{'AWS $ od':>10}")
    MBPS, CONC, OD, SPOT = mbps, 8, 2.856, 1.15
    for name, yrs in scen.items():
        known = [y for y in yrs if y in year_mean]
        if not known:
            continue
        gran = sum(year_mean[y] for y in known) * live * fill
        gran *= len(yrs) / len(known)          # extrapolate any missing year
        ty = live * fill * len(yrs)
        tb = gran * gb_per_granule / 1000
        compute_h = (gran * SEC_PER_GRANULE + ty * SEC_FIXED_PER_TILEYEAR) / 3600
        dl_h = tb * 1e12 * 8 / (MBPS * 1e6) / 3600
        inst_h = compute_h / CONC
        print(f"{name:<24}{gran:>12,.0f}{tb:>8.1f}"
              f"{(compute_h + dl_h) / 24:>10.0f}"
              f"{'$' + format(inst_h * SPOT, ',.0f'):>12}"
              f"{'$' + format(inst_h * OD, ',.0f'):>10}")

    print(f"\n  Mac days assume one tile-year at a time and {MBPS:.0f} Mbps.")
    print(f"  AWS assumes {CONC} concurrent tile-years on one c7i.16xlarge, no")
    print(f"  download cost (HLS is already in us-west-2). Both are wall time.")

    print("\n" + "=" * 72)
    print("THE NON-COST PROBLEM WITH SCENARIO C")
    print("=" * 72)
    for y in (2015, 2020, 2025):
        if y in year_mean:
            print(f"  {y}: {year_mean[y]:>5.0f} granules per tile-year on average")
    print("""
  If 2015 is composited from a small fraction of the observations that 2025
  gets, its percentiles are noisier -- P25 and P75 especially, since the tails
  of a distribution need the most samples. Any change detected between those
  years is then partly real land-use change and partly a change in how well
  the ground was observed.

  N_OBS records this per pixel, so it can be weighted or thresholded rather
  than ignored, but it is a confound to design around, not a rounding error.
  A window that starts in 2018 (both Sentinel-2 satellites operational) buys
  much more even sampling for a modest increase in cost -- scenario D above.""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Estimate cost/time from real manifests")
    ap.add_argument("--mbps", type=float, default=188.0,
                    help="Sustained download rate. 188 was measured; link is 400.")
    ap.add_argument("--gb-per-granule", type=float, default=GB_PER_GRANULE)
    ap.add_argument("--tiles-total", type=int, default=776)
    ap.add_argument("--tiles", nargs="+", default=None,
                    help="Cost only these tiles, e.g. a pilot region. "
                         "Toronto / Golden Horseshoe 3x2 block: "
                         "R022C038 R022C039 R022C040 R023C038 R023C039 R023C040")
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="Restrict to these years (default: all in the manifests)")
    args = ap.parse_args()
    main(args.mbps, args.gb_per_granule, args.tiles_total, args.tiles, args.years)
