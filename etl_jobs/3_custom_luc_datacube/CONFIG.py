"""
Configuration for the HLS multi-sensor feature cube (etl_jobs/3_custom_luc_datacube).

DESIGN NOTE -- target grid
--------------------------
This cube is built on the SAME master grid as the rest of the repo
(etl_jobs/1_harmonizing/align_categorical.py -> etl_jobs/2_zarr_compilation),
i.e. the custom Albers Equal Area CRS, not EPSG:3978.

The reason is weak supervision: the labels for the downstream classifier are
the AAFC / NRCan / ACI layers already aligned to that master grid at 30m and
100m (canada_lulc_30m_v5.zarr, canada_lulc_100m_v4.zarr). If the HLS features
lived on a different grid, every training sample would need an on-the-fly
reprojection, and at 30m that resampling smears label boundaries -- precisely
where weak labels are least trustworthy. Building on the master grid makes
feature pixel (i, j) literally the same ground as label pixel (i, j).

The authoritative grid geometry is NOT hardcoded here. `MASTER_EXTENT` below
is only the nominal -te passed to gdalwarp; because it is not a whole number
of pixels at either resolution, gdalwarp rounded it. utils/grid.py reads the
real transform/width/height from an existing aligned raster and caches it.
"""
import os

# Master CRS is inherited from the repo-level config so the two can never drift.
try:
    import sys

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from CONFIG import TARGET_CRS  # etl_jobs/CONFIG.py
except Exception:  # pragma: no cover - fallback keeps this module importable standalone
    from pyproj import CRS

    TARGET_CRS = CRS.from_string(
        "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
    )

# ---------------------------------------------------------------------------
# Master grid discovery
# ---------------------------------------------------------------------------
# Nominal extent passed to gdalwarp -te in 1_harmonizing/align_categorical.py.
# This is the grid that was REQUESTED. It is not the grid that exists -- see
# MASTER_GRID below. Kept only so the two can be compared.
MASTER_EXTENT = (
    -2_723_315.2711883797,
    258_817.9488159753,
    3_269_229.0034364914,
    2_906_631.245786707,
)

# ---------------------------------------------------------------------------
# THE MASTER GRID  (authoritative)
# ---------------------------------------------------------------------------
# These are the grids that ACTUALLY EXIST on disk, measured once from the
# aligned label rasters and confirmed against canada_lulc_30m_v5.zarr and
# canada_lulc_100m_v4.zarr. Everything in this pipeline snaps to them.
#
# Why these are not derived from MASTER_EXTENT above:
#   (3269229.0034364914 - -2723315.2711883797) / 100 = 59925.44 pixels
# gdalwarp cannot lay 0.44 of a pixel, so it rounded to 59925 and the right
# edge landed 44.27 m short of the requested extent. Pixel SIZE is exact
# (-tr 100 100); only the pixel COUNT was rounded. Recomputing the grid from
# MASTER_EXTENT means guessing gdalwarp's rounding rule, and guessing wrong
# by one column silently misaligns every comparison against the labels.
#
# So: measured once, written down, and checked rather than recomputed.
#   Verify with:  python verify_alignment.py
#   Re-measure with:  python utils/grid.py --refresh --update-config
#
# IF YOU EVER REBUILD THE LABEL CUBES (re-run 1_harmonizing), re-verify these.
MASTER_GRID = {
    100: {
        "res": 100.0,
        "xmin": -2_723_315.2711883797,   # left edge of column 0
        "ymax": 2_906_631.2457867070,    # top edge of row 0
        "width": 59_925,
        "height": 26_478,
    },
    30: {
        "res": 30.0,
        "xmin": -2_723_315.2711883797,   # identical origin: this is what makes
        "ymax": 2_906_631.2457867070,    # tile boundaries align at both scales
        "width": 199_751,
        "height": 88_260,
    },
}

# Existing aligned label rasters, used to read the TRUE master grid geometry.
REFERENCE_RASTER = {
    100: "/Volumes/Expansion/AGR_data/data/proc/inputs/categorical/aafc_lulc_2020.tif",
    30: "/Volumes/Expansion/AGR_data/data/proc/inputs/categorical_30m/aafc_lulc_2020.tif",
}

# The label cubes the classifier will actually be trained against. The grid
# measured from REFERENCE_RASTER above is verified against these before it is
# cached -- see utils/grid.py. If they ever disagree, the pipeline refuses to
# run rather than silently producing a misaligned cube.
LABEL_ZARR = {
    100: "/Volumes/Expansion/AGR_data/data/proc/canada_lulc_100m_v4.zarr",
    30: "/Volumes/Expansion/AGR_data/data/proc/canada_lulc_30m_v5.zarr",
}

RESOLUTIONS = (30, 100)
NATIVE_RESOLUTION_M = 30    # working resolution (matches HLS native ~30m)
TARGET_RESOLUTION_M = 100   # resolution of the national Zarr cube

# ---------------------------------------------------------------------------
# Tiling (outer geographic loop)
# ---------------------------------------------------------------------------
# Tile size is expressed in MASTER 100m PIXELS, not metres, so that tiles are
# exact integer pixel blocks of the master grid -- this is what lets Step 3
# write each tile straight into a Zarr region with no resampling and no
# chunk-boundary misalignment.
#
# 1020 * 100m = 102 km, which is also exactly 3400 * 30m. Any tile size must
# be a multiple of 10 at 100m so that it divides evenly at 30m too
# (lcm(30, 100) = 300m => tile size must be a multiple of 300m).
TILE_SIZE_PX_100M = 1020
TILE_SIZE_M = TILE_SIZE_PX_100M * TARGET_RESOLUTION_M          # 102_000
TILE_SIZE_PX_30M = TILE_SIZE_M // NATIVE_RESOLUTION_M          # 3400

assert TILE_SIZE_M % NATIVE_RESOLUTION_M == 0, "tile size must divide evenly at 30m"
assert TILE_SIZE_M % TARGET_RESOLUTION_M == 0, "tile size must divide evenly at 100m"

# ---------------------------------------------------------------------------
# Temporal window
# ---------------------------------------------------------------------------
START_YEAR = 2013
# 2026 is excluded: the Jun 1 - Sep 30 window does not close until Sep 30 2026,
# so a 2026 composite built before then covers a partial season and is not
# comparable to the other years. Add it once the season completes -- the Zarr
# store must be re-created with --overwrite to extend the time dimension.
END_YEAR = 2025
SEASON_START_MD = (6, 1)   # June 1
SEASON_END_MD = (9, 30)    # September 30

YEARS = list(range(START_YEAR, END_YEAR + 1))

# ---------------------------------------------------------------------------
# HLS data source (NASA LP DAAC via AWS us-west-2)
# ---------------------------------------------------------------------------
CMR_STAC_URL = "https://cmr.earthdata.nasa.gov/stac/LPCLOUD"
HLS_COLLECTIONS = ["HLSL30.v2.0", "HLSS30.v2.0"]
HLS_S3_REGION = "us-west-2"
EARTHDATA_HOST = "urs.earthdata.nasa.gov"

# Scene-level cloud pre-filter (%), applied at STAC search time and re-applied
# client-side (CMR-STAC honours the query but a few scenes still slip through).
#
# Set to 50 rather than 80 on the evidence from R014C019/2020:
#     cloud < 80%  ->  282 granules   21.1 GB per square-year
#     cloud < 50%  ->  199 granules   14.9 GB     (-29%)
#     cloud < 20%  ->  144 granules   10.8 GB
#
# The 83 granules between 50% and 80% cloud are mostly cloud. Each costs a full
# ~75 MB download and contributes a sliver of usable pixels, so dropping them
# is close to free in information terms -- unlike an arbitrary count cap, which
# would discard perfectly clear scenes.
#
# Per-pixel screening still happens later via Fmask; this is only about not
# paying to move scenes that are mostly weather.
CLOUD_COVER_MAX = 50

# Canonical band name -> native band ID, keyed by SENSOR ("L30" / "S30").
#
# Deliberately NOT keyed on the STAC collection id. CMR-STAC accepts
# "HLSS30.v2.0" as a search term but reports item.collection_id back as
# "HLSS30_2.0". Keying on the search string meant every lookup missed and every
# granule was silently discarded -- 286 real granules over Saskatoon became
# "0 granules" with no error. utils/hls.sensor_of() reads the sensor from the
# granule id instead, which is part of the product naming convention and does
# not drift with catalogue formatting.
HLS_BAND_MAP = {
    "BLUE":  {"L30": "B02", "S30": "B02"},
    "GREEN": {"L30": "B03", "S30": "B03"},
    "RED":   {"L30": "B04", "S30": "B04"},
    "NIR":   {"L30": "B05", "S30": "B8A"},
    "SWIR1": {"L30": "B06", "S30": "B11"},
    "SWIR2": {"L30": "B07", "S30": "B12"},
    "FMASK": {"L30": "Fmask", "S30": "Fmask"},
}
CANONICAL_BANDS = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]

# HLS surface reflectance is stored as int16 with this scale factor and fill.
HLS_SCALE_FACTOR = 0.0001
HLS_FILL_VALUE = -9999

# ---------------------------------------------------------------------------
# Fmask / cloud screening
# ---------------------------------------------------------------------------
FMASK_MASK_CLOUD = True
FMASK_MASK_ADJACENT = True
FMASK_MASK_SHADOW = True
FMASK_MASK_CIRRUS = True     # only meaningful for HLSS30 (bit 0 unused in L30)
FMASK_MASK_SNOW = False      # summer snow over Canada is usually real (glaciers)
FMASK_MASK_WATER = False     # water is a land-cover class, not an error
FMASK_MAX_AEROSOL = "moderate"   # 'climatology' | 'low' | 'moderate' | 'high'

# ---------------------------------------------------------------------------
# Compositing statistics
# ---------------------------------------------------------------------------
# A single annual median collapses phenology, which is the main signal that
# separates cropland from grassland and deciduous from coniferous. We keep a
# per-pixel distribution instead: three percentiles plus the interpercentile
# amplitude (a robust seasonal-variability proxy).
PERCENTILES = (25, 50, 75)
STAT_NAMES = ("P25", "P50", "P75", "AMP")   # AMP = P75 - P25

# Per-pixel count of valid (cloud-free) observations. Not a feature so much as
# a confidence weight: a pixel composited from 2 observations should not carry
# the same weight in weak-supervision training as one composited from 40.
OBS_COUNT_NAME = "N_OBS"

# Full output band list, in the exact order written to GeoTIFF / Zarr.
# Band descriptions are also written into the GeoTIFF, and Step 3 matches on
# those descriptions rather than on position.
OUTPUT_LAYERS = [f"{band}_{stat}" for band in CANONICAL_BANDS for stat in STAT_NAMES]
OUTPUT_LAYERS.append(OBS_COUNT_NAME)

# Minimum valid observations for a pixel's statistics to be trusted. Pixels
# below this are written as nodata rather than as a percentile of 1-2 samples.
MIN_VALID_OBS = 3

# ---------------------------------------------------------------------------
# Output encoding
# ---------------------------------------------------------------------------
# Reflectance is persisted as int16 scaled by 10000 (i.e. 0.0-1.0 -> 0-10000),
# halving storage versus float32 with no meaningful precision loss.
OUTPUT_DTYPE = "int16"
OUTPUT_SCALE = 10_000
NODATA = -9999

# Row-block height used when computing percentiles, to keep peak RAM bounded.
PERCENTILE_BLOCK_ROWS = 512

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = "/Volumes/Expansion/AGR_data/data/proc/hls_datacube"
TILE_GRID_PATH = f"{BASE_DIR}/grid/hls_tiles_master_grid.geojson"
MASTER_GRID_CACHE = f"{BASE_DIR}/grid/master_grid.json"
MANIFEST_DIR = f"{BASE_DIR}/manifests"

# Where Step 2 caches downloaded granules. This lives on the data drive, NOT in
# the system temp dir: one tile-year at 282 granules is ~21 GB of downloads, and
# tempfile.mkdtemp() puts that on the macOS boot volume ($TMPDIR = /var/folders/...).
#
# Step 2 creates a per-tile-year subdirectory under this and removes it when the
# tile finishes, so the steady-state footprint is one tile-year, not all of them.
# Pass --keep-cache to keep it (downloads are resumable: _download_one skips any
# file already present and non-empty, so a re-run costs no bandwidth).
GRANULE_CACHE_DIR = f"{BASE_DIR}/granule_cache"
TILE_COMPOSITE_DIR = f"{BASE_DIR}/tile_composites_100m"
TILE_COMPOSITE_DIR_30M = f"{BASE_DIR}/tile_composites_30m"
LOG_DIR = f"{BASE_DIR}/logs"

ZARR_PATH = f"{BASE_DIR}/canada_hls_features_100m.zarr"

# Zarr chunking. y/x chunks are set equal to the tile size so that one tile-year
# is exactly one chunk -- Step 3 can then write each tile straight into its
# region with no read-modify-write and no cross-tile chunk contention.
ZARR_CHUNKS = {
    "time": 1,
    "y": TILE_SIZE_PX_100M,
    "x": TILE_SIZE_PX_100M,
}
