# HLS Multi-Sensor Feature Cube

Builds an annual satellite **feature** cube for Canada, 2013–2025, from NASA's
Harmonized Landsat Sentinel-2 archive (`HLSL30.v2.0` + `HLSS30.v2.0`, LP DAAC /
AWS `us-west-2`). Intended as model input for
`applications/custom_luc_product/` — this is raw reflectance statistics, not
classified land cover.

## What comes out

Per pixel, per year, for each of 6 bands (BLUE, GREEN, RED, NIR, SWIR1, SWIR2):

| Layer | Meaning |
|---|---|
| `<BAND>_P25` | 25th percentile of cloud-free Jun 1 – Sep 30 reflectance |
| `<BAND>_P50` | median |
| `<BAND>_P75` | 75th percentile |
| `<BAND>_AMP` | `P75 − P25`, a robust seasonal-variability proxy |
| `N_OBS` | count of valid observations (one layer, not per band) |

**25 layers total.** Reflectance is stored as `int16` scaled by 10,000
(0.0–1.0 → 0–10000); nodata is `-9999`.

### Reading the cube — nodata comes back as NaN, not -9999

The store declares `_FillValue = -9999`, so a default xarray read performs CF
decoding: the sentinel becomes `NaN` and the array is promoted to **float32**.
You will not see `-9999` unless you explicitly ask for a raw read.

```python
ds  = xr.open_zarr(ZARR_PATH)                          # float32, nodata = NaN
raw = xr.open_zarr(ZARR_PATH, mask_and_scale=False)    # int16,  nodata = -9999
```

Both views are correct — know which one you're holding. For training, the
float32/NaN view is usually what you want (`np.isfinite` gives you the valid
mask directly); for storage-size checks or bit-exact comparisons, use the raw
view. Note that the decoded view doubles memory per chunk, which matters when
you start pulling large windows.

To recover reflectance from the raw view: `value / 10000`. `N_OBS` is a plain
count and is **not** scaled.

Why percentiles rather than a single median: a lone annual median collapses
phenology, which is the main signal separating cropland from grassland and
deciduous from coniferous. Percentiles summarise the within-season
distribution at identical download cost.

`N_OBS` is not a feature — it is a **confidence weight**. A pixel composited
from 2 observations should not carry the same weight in weak-supervision
training as one composited from 40. Pixels below `MIN_VALID_OBS` (default 3)
are written as nodata rather than as a percentile of one or two samples.

## Grid: this cube sits on the repo master grid

This pipeline builds on the **same grid as the rest of the repo** — the custom
Albers Equal Area CRS and `MASTER_EXTENT` from
`etl_jobs/1_harmonizing/align_categorical.py` — *not* EPSG:3978.

That is deliberate. The weak-supervision labels are the AAFC / NRCan / ACI
layers already aligned to that grid at 30m and 100m
(`canada_lulc_30m_v5.zarr`, `canada_lulc_100m_v4.zarr`). Feature pixel `(i,j)`
is therefore literally the same ground as label pixel `(i,j)`, with no
resampling between features and labels at training time.

Two things to know about that grid:

- It reaches roughly **66°N** at the centre. No high Arctic. The label data
  has the same limit.
- `MASTER_EXTENT` is **not a whole number of pixels** (59925.44 × 26478.13 at
  100m), so `gdalwarp -te -tr` rounded it. See below.

### Why the grid is measured, not computed

Two numbers, only one of which was rounded:

| | value | rounded? |
|---|---|---|
| pixel size | exactly 100.000 m | no — `-tr 100 100` is exact |
| number of pixels | 59,925 across | yes — 59,925.44 became 59,925 |

Every pixel is exactly the size you asked for; there are just slightly fewer of
them than the extent implies, so the grid on disk ends ~44 m short in x and
~13 m short in y of the numbers in `align_categorical.py`.

**This does not affect area estimation.** One 100m pixel is exactly 1 hectare,
and Albers Equal Area preserves area, so counting pixels × 1 ha is correct with
no fudge factor.

What it *would* affect is any code that rebuilds the grid from `MASTER_EXTENT`
rather than reading it off a file:

1. **Wrong anchor corner.** gdalwarp anchored top-left. Anchoring bottom-left
   instead shifts everything 13 m — a permanent half-pixel offset against the
   labels.
2. **Different rounding.** `ceil(59925.44)` = 59,926 columns vs the labels'
   59,925. The arrays are now different shapes and positional comparisons
   silently drift.
3. **Fitting the extent exactly.** Some tools, given a fixed rectangle and a
   pixel count, adjust the pixel *size* to fit — yielding 99.99926 m pixels.
   That one *would* corrupt area estimates.

`utils/grid.py` sidesteps all three by opening an aligned label raster and
reading its real transform, width and height — then caching them.

Tiles are exact integer pixel blocks of the master grid: 1020 × 1020 px at
100m = 102 km = 3400 × 3400 px at 30m. Tile size must be a multiple of 300m
(`lcm(30, 100)`) so it divides evenly at both resolutions. `ZARR_CHUNKS` is
set equal to the tile size, so **one tile-year is exactly one Zarr chunk**.

## 30m vs 100m

The 30m composite costs nothing extra to *download* — it is built in memory
either way. The difference is storage:

| | 25 layers × 14 years, int16 |
|---|---|
| 100m, land-only | ~0.7 TB raw → ~250–350 GB with zstd |
| 30m, land-only | ~7.5 TB raw → ~2.5–3.5 TB with zstd |

So: **the national Zarr cube is 100m only.** 30m is written as per-tile
GeoTIFFs via `--keep-30m`, off by default. Training patches read directly from
those tiles; they never need to be mosaicked, because you sample windows
inside a tile rather than querying across the whole country. Delete any region
or year you don't need.

Rule of thumb: you only need 30m *where and when you have labels*. A few
hundred agricultural tiles across 4–5 label years is ~50–100 GB.

## Pipeline

| Step | Script | Purpose | Auth |
|---|---|---|---|
| 0 | `00_generate_tile_grid.py` | Master-grid-aligned tile lattice | No |
| 1 | `01_search_stac_catalog.py` | CMR-STAC query per tile × year | No |
| 2 | `02_process_tile_composite.py` | Download, mask, composite one tile × year | **Yes** |
| 3 | `03_compile_zarr.py` | Write tiles into the national Zarr | No |

`run_pipeline.py` drives Steps 1–2 across the grid.

### Order of operations in Step 2 (the correctness-critical part)

1. Download granule assets to a local cache.
2. Read Fmask **as an integer**, in the granule's **own** grid.
3. Mask cloud / shadow / cirrus **in the source grid, before any resampling**.
4. Apply the HLS scale factor (0.0001).
5. Reproject the already-masked band onto the tile's 30m master-grid window,
   with nodata declared so masked cells are excluded from interpolation.
6. Percentiles over the time stack, in row blocks.
7. Area-average 30m → 100m, nodata declared again.
8. Write `int16` with band descriptions embedded.

Points 2 and 3 each guard a specific failure mode:

- Fmask opened with `masked=True` returns a float array with NaN. Casting NaN
  to `uint8` yields 0, which decodes as *clear sky* — cloud passes straight
  through the mask, silently. `utils/fmask.py` now rejects such input.
  (`tests/test_fmask.py::TestFloatInputRegression`)
- Masking *after* bilinear reprojection is wrong: resampling first smears
  cloud radiance into neighbours, and the separately-resampled mask no longer
  aligns with the pixels it was meant to remove.
  (`tests/test_integration.py::TestMaskBeforeResample`)

## One-time setup

```bash
pip install earthaccess pystac-client geopandas shapely rioxarray rasterio \
            xarray dask numcodecs zarr requests

python -c "import earthaccess; earthaccess.login(persist=True)"
```

Needs a free Earthdata account (https://urs.earthdata.nasa.gov/); credentials
persist to `~/.netrc`.

## How to run

**Step 0 — measure the master grid, then build the tile lattice** (once, with
the data drive connected):

```bash
python utils/grid.py --refresh     # measure + cache the true grid geometry
python 00_generate_tile_grid.py    # tiles, filtered to where labels exist
```

The occupancy filter matters: the naive lattice over the bounding box is
~2,900 tiles, much of it ocean and northern USA. Filtering on where label data
actually exists roughly halves the download bill. Use `--clip-to land-file
--land-file <vector>` to filter on a polygon layer instead, or `--clip-to none`
to keep everything.

**Step 1 — search** (no credentials needed, safe in bulk):

```bash
python 01_search_stac_catalog.py --all
```

**Step 2 — composite one tile first, and look at it**:

```bash
python 02_process_tile_composite.py --tile-id R012C034 --year 2020 --keep-30m
```

Then the full loop:

```bash
python run_pipeline.py --years 2020 2021 --workers 4 --max-ram-gb 4
python run_pipeline.py --retry-failed          # re-run only what failed
```

**Step 3 — compile the cube**:

```bash
python 03_compile_zarr.py --init      # create the empty store (all years)
python 03_compile_zarr.py             # write every tile-year found
python 03_compile_zarr.py --verify    # coverage report, writes nothing
```

Zarr regions cannot extend a dimension, so `--init` must cover the full year
range you eventually want. Re-running a tile is idempotent (it overwrites its
region); the previous append-based version silently duplicated a year on
re-run.

## Memory

Step 2's peak is the per-band time stack: `n_granules × rows × cols × 2` bytes.
`--max-ram-gb` (default 4) picks a row-block count that splits the tile into
horizontal strips, trading local disk re-reads for RAM. Granules are downloaded
to a local cache first precisely so those re-reads are free.

Step 3 holds one tile: ~52 MB. The previous version called `rasterio.merge`
with national bounds, which allocates the whole destination as one array —
well over 100 GB at 100m. It could not have run on any machine.

Scale `run_pipeline.py --workers` against `--max-ram-gb`: each worker holds a
full tile plus its granule cache.

## Tests

```bash
python -m pytest tests/ -q
```

No network, credentials or data drive required — the integration tests inject
a synthetic master grid and write fake granules in a *different* CRS to
exercise the reprojection path for real.

## Known limitations

- **No high Arctic**, inherited from the master grid (see above).
- **Single seasonal window.** Jun 1 – Sep 30 percentiles capture within-season
  spread but not the *timing* of green-up and senescence. If crop-type
  separation proves weak, splitting into early (Jun–Jul) and late (Aug–Sep)
  windows is the next lever — same downloads, double the layers.
- **No spectral indices.** NDVI/NDWI/NBR are derivable from the stored bands
  on the fly; they are not persisted, to keep the cube minimal.
- **BRDF / topographic correction** is whatever HLS v2.0 already applies. No
  additional terrain normalisation, which matters in mountainous terrain.
