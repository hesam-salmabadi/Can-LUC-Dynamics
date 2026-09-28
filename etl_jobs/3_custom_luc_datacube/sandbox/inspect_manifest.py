"""What did Step 1 actually find for this square?

Run this straight after 01_search_stac_catalog.py. It answers the questions
you cannot answer by staring at the code:

  * how many granules is this square-year really going to download?
  * how many different MGRS tiles does the square straddle?
  * how are those granules spread across the summer?
  * how much of it is Landsat vs Sentinel?
  * roughly how many GB is this going to cost?

The MGRS breakdown is the important one: it is what tells you whether a
per-tile granule cap would be even-handed, and what N to set it to.

Usage:
    python sandbox/inspect_manifest.py --tile-id R012C034 --year 2020
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from CONFIG import MANIFEST_DIR, SEASON_END_MD, SEASON_START_MD

# HLS granule IDs look like: HLS.S30.T13UDQ.2020182T175909.v2.0
MGRS_RE = re.compile(r"\.T(\d{2}[A-Z]{3})\.")

# Rough compressed size of one granule's 7 assets (6 bands + Fmask), 3660x3660.
GRANULE_MB = 75


def main(tile_id: str, year: int):
    path = os.path.join(MANIFEST_DIR, f"{tile_id}_{year}.json")
    if not os.path.exists(path):
        raise SystemExit(f"No manifest at {path}\n"
                         f"Run: python 01_search_stac_catalog.py --tile-id {tile_id} --year {year}")

    with open(path) as f:
        m = json.load(f)
    granules = m["granules"]

    print(f"=== {tile_id} / {year} ===")
    print(f"{len(granules)} granules, ~{len(granules) * GRANULE_MB / 1000:.1f} GB to download\n")
    if not granules:
        return

    # --- which MGRS tiles does this square straddle? ---
    by_mgrs = defaultdict(list)
    for g in granules:
        match = MGRS_RE.search(g["granule_id"])
        by_mgrs[match.group(1) if match else "?"].append(g)

    print(f"Straddles {len(by_mgrs)} MGRS tile(s):")
    for mgrs, gs in sorted(by_mgrs.items(), key=lambda kv: -len(kv[1])):
        sensors = Counter("L30" if "L30" in g["collection"] else "S30" for g in gs)
        clouds = [g["cloud_cover"] for g in gs if g["cloud_cover"] is not None]
        mean_cloud = sum(clouds) / len(clouds) if clouds else float("nan")
        print(f"  {mgrs}: {len(gs):4d} granules  "
              f"(L30 {sensors['L30']:3d}, S30 {sensors['S30']:3d})  "
              f"mean cloud {mean_cloud:5.1f}%")

    counts = [len(v) for v in by_mgrs.values()]
    print(f"\n  -> per-MGRS-tile counts range {min(counts)}-{max(counts)}.")
    print("     A cap applied per MGRS tile keeps every corner of the square")
    print("     evenly observed; a cap applied to the square as a whole would not.")

    # --- temporal spread ---
    start = dt.date(year, *SEASON_START_MD)
    end = dt.date(year, *SEASON_END_MD)
    by_month = Counter()
    for g in granules:
        if g.get("datetime"):
            by_month[g["datetime"][:7]] += 1
    print(f"\nAcquisitions by month ({start} to {end}):")
    for month in sorted(by_month):
        bar = "#" * min(60, by_month[month])
        print(f"  {month}  {by_month[month]:4d}  {bar}")

    # --- cloud distribution ---
    clouds = sorted(g["cloud_cover"] for g in granules if g["cloud_cover"] is not None)
    if clouds:
        def pct(p):
            return clouds[min(len(clouds) - 1, int(len(clouds) * p / 100))]
        print(f"\nScene cloud cover: min {clouds[0]:.0f}%  p25 {pct(25):.0f}%  "
              f"median {pct(50):.0f}%  p75 {pct(75):.0f}%  max {clouds[-1]:.0f}%")
        print(f"  {sum(c < 20 for c in clouds)} granules under 20% cloud, "
              f"{sum(c < 50 for c in clouds)} under 50%")

    # --- what a cap would do ---
    print("\nEffect of a per-MGRS-tile cap on this square-year:")
    for cap in (15, 25, 35):
        kept = sum(min(cap, len(v)) for v in by_mgrs.values())
        print(f"  cap {cap:2d}: keep {kept:4d} of {len(granules):4d} granules "
              f"({kept / len(granules):4.0%}), ~{kept * GRANULE_MB / 1000:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Summarise one tile-year manifest")
    ap.add_argument("--tile-id", required=True)
    ap.add_argument("--year", type=int, required=True)
    args = ap.parse_args()
    main(args.tile_id, args.year)
