# Sandbox runbook — two squares, one year, start to finish

Work through this once before touching production. Roughly **2–4 hours**,
most of it waiting on downloads. Each step tells you what to expect and what
would mean something is wrong.

Run everything from `etl_jobs/3_custom_luc_datacube/`, with the data drive
connected.

```bash
cd etl_jobs/3_custom_luc_datacube
pip install matplotlib          # only needed for the quicklook images
```

---

## Step A — prove the tests pass (2 minutes, no drive needed)

```bash
python -m pytest tests/ -q
```

Expect **`55 passed`** with zarr installed (the 4 Zarr round-trip tests are
skipped only in environments without zarr/dask/numcodecs). This tells you the
maths is sound before you spend hours on data. If anything fails, stop and
tell me.

---

## Step B — measure the master grid (1 minute)

```bash
python utils/grid.py --refresh
```

**What it does:** opens your `aafc_lulc_2020.tif`, reads its real corner and
size, caches them to JSON. Everything downstream snaps to those numbers.

**Expect:** two lines showing origin and size for 30m and 100m, a tile count,
and `all consistency checks passed`.

**Watch for:** `30m and 100m master grids have different origins`. That would
mean your two existing label cubes disagree with each other — a pre-existing
problem, not caused by this pipeline, but you'd want to know.

---

## Step B2 — verify every grid agrees ← **run before anything expensive**

```bash
python verify_alignment.py
```

Step B measures the grid from a **GeoTIFF**. But your labels actually live in
`canada_lulc_100m_v4.zarr` and `canada_lulc_30m_v5.zarr`. Those should be the
same grid — the zarrs were built from those tifs — but "should" is not a basis
for a 10,000-job run. A sub-pixel offset wouldn't crash anything; it would
quietly degrade every model you train, and you'd blame the model.

So this compares all six grids against each other: both label tifs, both label
zarrs, the cached JSON, and the HLS output cube once it exists. For rasters it
reads the geotransform; **for zarrs it reconstructs the geometry from the x/y
coordinate arrays** — an independent path, not a re-read of the same metadata.
Then it spot-checks specific pixel indices and confirms they resolve to the
same ground coordinate everywhere, to the millimetre.

**Expect:** a table of all grids, then `PASSED — all N grids agree`.

**If it FAILS**, stop. The message names which source disagrees and by how
many pixels. Do not start the full run.

Note on nesting: 100/30 = 3.33, so individual 30m and 100m pixels do *not*
nest — a 100m cell spans three-and-a-third 30m cells. That's expected and
handled by area-weighted averaging. What must hold is a shared origin, so that
tile boundaries (multiples of lcm(30,100) = 300 m) land on exact pixel edges
at both resolutions. 102,000 m = 340 × 300 m, so they do.

---

## Step C — pick two squares (1 minute)

```bash
python sandbox/find_tiles.py --presets
```

Prints suggested test locations with their tile IDs. **Saskatoon** is the best
first choice: big prairie fields, clear skies, dense AAFC labels.

Then get the neighbour so you have two adjacent squares (useful later for
checking the seam between them):

```bash
python sandbox/find_tiles.py --lat 52.13 --lon -106.67 --neighbours
```

The rest of this runbook uses **`R014C019`** (Saskatoon) and **`R014C020`**
(its eastern neighbour) as concrete examples. Substitute your own tile IDs if
you picked different ones -- but the commands below are copy-pasteable as-is.

---

## Step D — build the tile grid (2 minutes)

```bash
python 00_generate_tile_grid.py
```

**Expect:** something like `Lattice: 26 rows x 59 cols = 1534 tiles` then
`Kept 812 tiles, dropped 722 (47%)`.

**This is the number that sets your project's scale.** Kept tiles × 13 years =
total jobs. Note it down.

---

## Step E — search the catalogue for two squares (2 minutes)

```bash
python 01_search_stac_catalog.py --tile-id R014C019 --year 2020
python 01_search_stac_catalog.py --tile-id R014C020 --year 2020
```

No credentials needed. Nothing downloaded. Each writes a small JSON.

---

## Step F — read the manifest ← **the most informative step** (1 minute)

```bash
python sandbox/inspect_manifest.py --tile-id R014C019 --year 2020
```

This is where the abstract stuff becomes concrete. You'll see:

- **How many granules** and roughly how many GB — the real download cost.
- **How many MGRS tiles the square straddles** — I claimed ~4; now you'll know.
- **Granules per MGRS tile** — if one has 60 and another has 12, that's exactly
  why a granule cap has to be applied per MGRS tile rather than per square.
- **A month-by-month histogram** of acquisitions.
- **What a cap of 15/25/35 would keep** — this is the number that decides your
  AWS bill.

Run it on `R014C020` as well and compare. Bring me both outputs and we can size the cap
properly instead of guessing.

---

## Step F2 — watch the reprojection actually happen ← **do this one**

This is the step that builds intuition. It pulls 4 real granules and walks
through the whole argument on a single pixel.

```bash
python sandbox/demo_reprojection.py --tile-id R014C019 --year 2020 --n-granules 4
```

First run needs Earthdata credentials and downloads ~300 MB (cached, so
re-runs are instant).

It prints seven numbered sections:

1. **The target grid** — one fixed transform for this square, defined before
   any data is touched.
2. **What arrived** — the raw granules. Different UTM zones, different corner
   coordinates, different shapes.
3. **The problem** — pixel (1700, 1700) in each *raw* granule, printed as
   longitude/latitude and distance from where we want it. They'll be tens or
   hundreds of km apart. **This is the thing you wanted to see.** Taking a
   median across raw arrays would be averaging unrelated places.
4. **The fix** — each granule reprojected onto the one target grid. Same shape,
   same corner, every time.
5. **The proof** — two of them. First, all arrays now share one transform, so
   pixel (1700, 1700) is one specific hectare in all of them. Second, an
   *empirical* check that doesn't rely on trusting the code: the pairwise
   correlation between warped granules. Two views of the same landscape on
   different days must correlate strongly (typically r > 0.7). Misregistration
   destroys that correlation, because you'd be comparing a field to its
   neighbour. If you see `SUSPICIOUS`, tell me.
6. **The pile** — every value that one pixel recorded through the summer, with
   the gaps labelled (cloud vs no coverage).
7. **The answer** — P25/P50/P75/AMP computed from that pile by hand, so you can
   check them against what the pipeline writes.

Plus `demo_reprojection.png`: the raw granule footprints drawn over the target
square (you'll see the tilt and overlap immediately), and the pixel's time
series with the percentile lines marked.

Once this makes sense, the rest of the pipeline is just this, repeated for
3,400 × 3,400 pixels and six bands.

---

## Step G — build one composite (30 min – 3 hours)

Start small so you see the whole path end to end quickly:

```bash
time python 02_process_tile_composite.py \
    --tile-id R014C019 --year 2020 \
    --limit-granules 12 \
    --keep-30m --keep-cache --cache-dir /tmp/hls_test
```

`--limit-granules 12` is a **testing-only** flag: it evenly samples 12 granules
across the summer so you get output in minutes. The result is genuinely
under-sampled — do not treat it as real data. `--keep-cache` keeps the
downloads so a re-run is instant.

**Expect:** progress lines, then two GeoTIFFs (100m and 30m).

**Note the wall time.** Multiply by (real granules ÷ 12) to estimate a true
tile-year, and by your tile count × 13 for the whole job. That number is what
makes the AWS-vs-local decision for you.

Then re-run without the limit to see a real one:

```bash
time python 02_process_tile_composite.py --tile-id R014C019 --year 2020 \
    --overwrite --keep-30m --keep-cache --cache-dir /tmp/hls_test
```

---

## Step H — look at it (1 minute)

```bash
python sandbox/inspect_composite.py --tile-id R014C019 --year 2020
```

Prints per-layer statistics and writes a four-panel PNG next to the GeoTIFF.

**What should be true:**

| Check | Expected | If not |
|---|---|---|
| True-colour panel | looks like a normal summer scene | blotchy → cloud got through the mask |
| False-colour panel | vegetation is bright **red** | grey → NIR band mapping is wrong |
| RED_P50 median | ~0.03–0.15 | ~1000× bigger → scale factor not applied |
| NIR_P50 median | ~0.15–0.40 over vegetation | very low → mask or band problem |
| NDVI median | > 0.3 in farmland | low → something is off |
| N_OBS | mostly smooth | hard straight edges = MGRS seams |

Those straight edges in N_OBS are the visual proof of the MGRS-straddling
problem. Worth looking at closely — it's the whole argument for per-tile capping.

---

## Step I — the real test: do features match labels? (1 minute)

```bash
python sandbox/compare_to_labels.py --tile-id R014C019 --year 2020
```

Two separate checks:

**1. Registration** — reads the same window from your AAFC raster and compares
geotransforms to the millimetre. You want `[PASS] features and labels are
pixel-identical`. This is the whole reason we moved onto your master grid; here
is where it's proven.

**2. Separability** — mean spectra per land-cover class, then pairwise *d′*
(how many standard deviations apart the class means are).

- **d′ > 2** — cleanly separable
- **d′ 1–2** — workable with a good model
- **d′ < 1** — these two classes overlap badly; no model will fix it

Look specifically at **Cropland vs Managed grassland**. If that pair is under
1.0, it's the signal that a single summer window isn't enough and we should
split into early (Jun–Jul) and late (Aug–Sep) percentiles. Same downloads,
better features. That's a decision worth making *before* processing 10,000
tiles, not after.

---

## Step J — second square, then the cube (20 min)

```bash
python 02_process_tile_composite.py --tile-id R014C020 --year 2020 --limit-granules 12
python sandbox/compare_to_labels.py --tile-id R014C020 --year 2020

python 03_compile_zarr.py --init --years 2020
python 03_compile_zarr.py --years 2020
python 03_compile_zarr.py --years 2020 --verify
```

**Expect:** the store is created in about a second (nothing is written until
tiles arrive), then two tiles written, then a coverage report showing 2 of ~800.

Then confirm the two squares are seamless neighbours:

```bash
python -c "
import xarray as xr
from CONFIG import ZARR_PATH
ds = xr.open_zarr(ZARR_PATH)
print(ds)
print(ds.RED_P50.isel(time=0).count().compute(), 'non-nodata pixels')
"
```

---

## What to bring back to me

1. `inspect_manifest.py` output for both squares → we size the granule cap.
2. Wall time from Step G → we decide local vs AWS with a real number.
3. The `compare_to_labels.py` separability table → we decide whether seasonal
   splits are needed before you commit to the full run.
4. The quicklook PNG if anything looks wrong.

Nothing here is expensive or irreversible. Delete `/tmp/hls_test` and the two
tile GeoTIFFs and you're back to zero.
