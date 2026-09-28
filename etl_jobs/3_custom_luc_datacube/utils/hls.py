"""Identify which HLS sensor a granule came from.

Why this is not a dictionary lookup on the collection id
--------------------------------------------------------
CMR-STAC accepts "HLSL30.v2.0" / "HLSS30.v2.0" as SEARCH terms but reports
`item.collection_id` back as "HLSL30_2.0" / "HLSS30_2.0" -- underscore, no "v".
An earlier version of this pipeline keyed the band map on the search strings,
so every band lookup missed, every granule came out with no Fmask asset, and
every one was silently discarded. A whole summer over Saskatoon produced
"0 granules" with no error. See sandbox/debug_stac.py.

The lesson is that the collection id is presentation, not identity. The granule
id is identity:

    HLS.S30.T13UDU.2020153T180921.v2.0
        ^^^

That "S30"/"L30" segment is part of the HLS product naming convention, appears
in the filename of every asset, and is what actually determines the band
numbering. So we read it from there, and fall back to the collection id only if
the granule id is unrecognisable.
"""
from __future__ import annotations

import re

SENSORS = ("L30", "S30")

# HLS.<sensor>.<mgrs>.<datetime>.<version>
_GRANULE_RE = re.compile(r"(?:^|\.)(L30|S30)(?:\.|$)", re.IGNORECASE)


def sensor_of(granule_id: str | None = None, collection_id: str | None = None) -> str | None:
    """Return 'L30' or 'S30', or None if neither can be determined.

    Tries the granule id first (stable, part of the product naming convention),
    then falls back to substring matching on the collection id, which tolerates
    'HLSS30.v2.0', 'HLSS30_2.0', 'HLSS30' and anything else containing S30.
    """
    if granule_id:
        m = _GRANULE_RE.search(granule_id)
        if m:
            return m.group(1).upper()

    if collection_id:
        upper = collection_id.upper()
        # Check both so an id mentioning neither (or both) returns None rather
        # than silently picking one.
        hits = [s for s in SENSORS if s in upper]
        if len(hits) == 1:
            return hits[0]

    return None


def band_assets(item_assets, band_map: dict, sensor: str) -> dict:
    """Map canonical band names to asset hrefs for one granule.

    `item_assets` is the STAC item's asset dict; `band_map` is
    CONFIG.HLS_BAND_MAP, keyed canonical -> {sensor: native band}.
    """
    out = {}
    for canonical, per_sensor in band_map.items():
        native = per_sensor.get(sensor)
        if native and native in item_assets:
            asset = item_assets[native]
            out[canonical] = asset.href if hasattr(asset, "href") else asset["href"]
    return out
