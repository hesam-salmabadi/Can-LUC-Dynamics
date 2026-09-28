"""
Step 1: Search the HLS STAC catalog for one tile x one year.

Queries NASA's CMR-STAC endpoint for HLSL30.v2.0 / HLSS30.v2.0 granules that
intersect one tile from 00_generate_tile_grid.py and fall inside that year's
summer window. Needs no Earthdata credentials (only asset downloads in Step 2
do), so it is safe to run in bulk before auth is configured.

Two things worth knowing:

  * CMR-STAC's support for the STAC `query` extension is inconsistent, and a
    server-side cloud filter that is silently ignored looks identical to one
    that worked. We send the query anyway (it saves bandwidth when honoured)
    but ALWAYS re-apply the threshold client-side.

  * Network calls are retried with backoff. At ~1,500 tiles x 14 years this
    step makes tens of thousands of requests, and a single transient 503
    should not poison a manifest.

Output: one JSON manifest per tile x year at {MANIFEST_DIR}/{tile_id}_{year}.json

Usage:
    python 01_search_stac_catalog.py --tile-id R012C034 --year 2020
    python 01_search_stac_catalog.py --all
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import geopandas as gpd
from pystac_client import Client

from CONFIG import (
    CMR_STAC_URL,
    HLS_COLLECTIONS,
    HLS_BAND_MAP,
    CLOUD_COVER_MAX,
    SEASON_START_MD,
    SEASON_END_MD,
    YEARS,
    TILE_GRID_PATH,
    MANIFEST_DIR,
)
from utils.hls import band_assets, sensor_of

MAX_RETRIES = 4
BACKOFF_BASE_S = 2.0


def season_datetime_range(year: int) -> str:
    start = dt.date(year, *SEASON_START_MD)
    end = dt.date(year, *SEASON_END_MD)
    return f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z"


def search_tile_year(catalog: Client, tile_geom_4326, year: int) -> list:
    """Return granule manifests for one tile x one year, with retries."""
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            search = catalog.search(
                collections=HLS_COLLECTIONS,
                intersects=tile_geom_4326.__geo_interface__,
                datetime=season_datetime_range(year),
                query={"eo:cloud_cover": {"lt": CLOUD_COVER_MAX}},
            )
            items = list(search.items())
            break
        except Exception as exc:  # noqa: BLE001 - transient network/server errors
            last_exc = exc
            if attempt == MAX_RETRIES - 1:
                raise
            wait = BACKOFF_BASE_S * (2 ** attempt)
            print(f"    [retry {attempt + 1}/{MAX_RETRIES - 1}] {type(exc).__name__}: {exc} "
                  f"-- sleeping {wait:.0f}s")
            time.sleep(wait)
    else:  # pragma: no cover
        raise last_exc

    granules = []
    n_cloud, n_nosensor, n_nofmask, n_noband = 0, 0, 0, 0
    for item in items:
        cloud = item.properties.get("eo:cloud_cover")

        # Belt and braces: CMR-STAC honours the eo:cloud_cover query but a few
        # scenes still come back above the threshold, so re-apply it here.
        if cloud is not None and cloud >= CLOUD_COVER_MAX:
            n_cloud += 1
            continue

        sensor = sensor_of(item.id, item.collection_id)
        if sensor is None:
            n_nosensor += 1
            continue

        assets = band_assets(item.assets, HLS_BAND_MAP, sensor)

        # Fmask is not optional: without it we cannot screen cloud, and an
        # unscreened granule would contaminate the whole composite.
        if "FMASK" not in assets:
            n_nofmask += 1
            continue
        if not any(b in assets for b in HLS_BAND_MAP if b != "FMASK"):
            n_noband += 1
            continue

        granules.append({
            "granule_id": item.id,
            "collection": item.collection_id,
            "sensor": sensor,
            "datetime": item.properties.get("datetime"),
            "cloud_cover": cloud,
            "assets": assets,
        })

    # A granule dropped for any reason other than cloud means an assumption
    # about the catalogue is wrong. Say so loudly rather than reporting zero.
    if n_nosensor or n_nofmask or n_noband:
        print(f"    [WARN] dropped granules for non-cloud reasons: "
              f"sensor unknown={n_nosensor}, no Fmask={n_nofmask}, "
              f"no reflectance={n_noband}. Run sandbox/debug_stac.py.")
    return granules


def run_one(catalog, grid, tile_id: str, year: int, overwrite: bool = False):
    out_path = os.path.join(MANIFEST_DIR, f"{tile_id}_{year}.json")
    if os.path.exists(out_path) and not overwrite:
        return

    tile_row = grid.loc[grid["tile_id"] == tile_id]
    if tile_row.empty:
        raise ValueError(f"tile_id '{tile_id}' not found in {TILE_GRID_PATH}")

    tile_geom_4326 = tile_row.to_crs(4326).geometry.iloc[0]
    granules = search_tile_year(catalog, tile_geom_4326, year)

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({
            "tile_id": tile_id,
            "year": year,
            "searched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "cloud_cover_max": CLOUD_COVER_MAX,
            "granules": granules,
        }, f, indent=2)
    # Atomic rename: a manifest either exists complete or not at all, so an
    # interrupted bulk run can be resumed without half-written JSON.
    os.replace(tmp_path, out_path)

    print(f"[ok] {tile_id} {year}: {len(granules)} granules")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Search HLS STAC catalog for one tile x year (or all)")
    ap.add_argument("--tile-id", default=None)
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="Every tile x every year in CONFIG.YEARS")
    ap.add_argument("--years", type=int, nargs="+", default=None, help="Restrict --all to these years")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not args.all and (args.tile_id is None or args.year is None):
        ap.error("Provide --tile-id and --year, or use --all")

    grid = gpd.read_file(TILE_GRID_PATH)
    catalog = Client.open(CMR_STAC_URL)

    if args.all:
        years = args.years or YEARS
        jobs = [(t, y) for t in grid["tile_id"] for y in years]
        print(f"Searching {len(grid)} tiles x {len(years)} years = {len(jobs)} manifests")
        for i, (tile_id, year) in enumerate(jobs, 1):
            try:
                run_one(catalog, grid, tile_id, year, overwrite=args.overwrite)
            except Exception as exc:  # noqa: BLE001 - keep going, log the failure
                print(f"[FAIL] {tile_id} {year}: {type(exc).__name__}: {exc}")
            if i % 250 == 0:
                print(f"  ... {i}/{len(jobs)}")
    else:
        run_one(catalog, grid, args.tile_id, args.year, overwrite=args.overwrite)
