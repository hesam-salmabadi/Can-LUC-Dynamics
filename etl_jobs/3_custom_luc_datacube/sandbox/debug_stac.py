"""Why did the STAC search return nothing?

Step 1 puts every granule through a funnel:

    raw search results
      -> drop scenes with cloud_cover >= CLOUD_COVER_MAX
      -> map collection id  ->  native band names   <-- most likely failure
      -> require an Fmask asset
      -> require at least one reflectance asset

A granule silently vanishing at any stage looks identical from outside: you
get "0 granules". This prints the count surviving each stage, plus the exact
strings the catalogue actually returned, so you can see which assumption is
wrong rather than guessing.

The usual culprit is the collection id. CONFIG.HLS_BAND_MAP is keyed on
"HLSL30.v2.0" / "HLSS30.v2.0", but CMR-STAC does not necessarily report
item.collection_id in that form -- it may use a concept id or a different
version string. If it does, every band lookup misses, `assets` comes back
empty, and every granule is dropped for having no Fmask.

Usage:
    python sandbox/debug_stac.py --tile-id R014C019 --year 2020
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import geopandas as gpd
from pystac_client import Client

from utils.hls import band_assets, sensor_of
from CONFIG import (
    CLOUD_COVER_MAX,
    CMR_STAC_URL,
    HLS_BAND_MAP,
    HLS_COLLECTIONS,
    SEASON_END_MD,
    SEASON_START_MD,
    TILE_GRID_PATH,
)


def main(tile_id: str, year: int, use_query: bool):
    import datetime as dt

    grid = gpd.read_file(TILE_GRID_PATH)
    row = grid.loc[grid["tile_id"] == tile_id]
    if row.empty:
        raise SystemExit(f"{tile_id} not in {TILE_GRID_PATH}")
    geom = row.to_crs(4326).geometry.iloc[0]

    print(f"=== {tile_id} / {year} ===")
    print(f"search polygon (EPSG:4326) bounds: "
          f"{tuple(round(v, 4) for v in geom.bounds)}")
    print(f"collections requested: {HLS_COLLECTIONS}")

    start = dt.date(year, *SEASON_START_MD)
    end = dt.date(year, *SEASON_END_MD)
    window = f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z"
    print(f"window: {window}")
    print(f"eo:cloud_cover query sent: {use_query}\n")

    catalog = Client.open(CMR_STAC_URL)
    kwargs = dict(collections=HLS_COLLECTIONS, intersects=geom.__geo_interface__,
                  datetime=window)
    if use_query:
        kwargs["query"] = {"eo:cloud_cover": {"lt": CLOUD_COVER_MAX}}

    items = list(catalog.search(**kwargs).items())
    print(f"[stage 0] raw search returned          : {len(items)} items")
    if not items:
        print("\nNothing came back at all. The problem is the search itself:")
        print("  - collection ids may be wrong (see /collections on the endpoint)")
        print("  - or the `query` extension may be breaking the request; retry")
        print("    with --no-query to find out")
        return

    # --- what the catalogue actually calls things ---------------------------
    coll_ids = Counter(i.collection_id for i in items)
    print("\n[what the catalogue actually returns]")
    print("  item.collection_id values seen:")
    for cid, n in coll_ids.most_common():
        example = next(i.id for i in items if i.collection_id == cid)
        s_ = sensor_of(example, cid)
        print(f"    {cid!r}  x{n}   -> sensor {s_ or 'UNKNOWN'}")

    first = items[0]
    print(f"\n  example granule_id: {first.id}")
    print(f"  its asset keys    : {sorted(first.assets)[:20]}")

    # --- funnel -------------------------------------------------------------
    n_cloud, n_nomap, n_nofmask, n_noband, n_ok = 0, 0, 0, 0, 0
    for item in items:
        cloud = item.properties.get("eo:cloud_cover")
        if cloud is not None and cloud >= CLOUD_COVER_MAX:
            n_cloud += 1
            continue

        sensor = sensor_of(item.id, item.collection_id)
        if sensor is None:
            n_nomap += 1
            continue
        assets = band_assets(item.assets, HLS_BAND_MAP, sensor)
        if "FMASK" not in assets:
            n_nofmask += 1
            continue
        if not any(b in assets for b in HLS_BAND_MAP if b != "FMASK"):
            n_noband += 1
            continue
        n_ok += 1

    print("\n[funnel]")
    print(f"  raw items                              {len(items):>6}")
    print(f"  - dropped: cloud >= {CLOUD_COVER_MAX}%                {n_cloud:>6}")
    print(f"  - dropped: sensor not identifiable     {n_nomap:>6}")
    print(f"  - dropped: no Fmask asset              {n_nofmask:>6}")
    print(f"  - dropped: no reflectance asset        {n_noband:>6}")
    print(f"  = kept                                 {n_ok:>6}")

    if n_nomap:
        print("\nDIAGNOSIS: utils/hls.sensor_of() could not read L30/S30 from the")
        print("granule id or the collection id. Both are printed above.")
    elif n_nofmask:
        print("\nDIAGNOSIS: the Fmask asset is not called what we expect.")
        print(f"Available asset keys: {sorted(first.assets)}")
    elif n_ok == 0 and n_cloud == len(items):
        print("\nDIAGNOSIS: everything really was too cloudy. Try another year,")
        print("or raise CLOUD_COVER_MAX.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Diagnose an empty STAC manifest")
    ap.add_argument("--tile-id", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--query", dest="use_query", action="store_true", default=True)
    ap.add_argument("--no-query", dest="use_query", action="store_false",
                    help="Omit the eo:cloud_cover query, in case it breaks the request")
    args = ap.parse_args()
    main(args.tile_id, args.year, args.use_query)
