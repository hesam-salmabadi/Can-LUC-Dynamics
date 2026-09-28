# Map of this folder

Every file, what it does in one sentence, and how to run it.

---

## The big picture

You are turning satellite photos into a national map of numbers.

Canada is cut into squares. For each square and each year, you ask NASA which
photos exist, download them, throw away the cloudy pixels, and boil the rest
down to a few numbers per pixel. Those numbers go into one big national file.

```
   00  cut Canada into squares            ->  a map file (geojson)
   01  ask NASA what photos exist         ->  shopping lists (json)
   02  download + boil down to numbers    ->  one image file per square-year
   03  paste those into the national file ->  the cube (zarr)
```

`run_pipeline.py` runs 01, 02 and 03 for you in a loop. You mostly use that.

---

## The pipeline — the 6 files that do the work

### `CONFIG.py` — the settings file
Every number and file path lives here: where the data is, which years, how
cloudy is too cloudy, how big a square is. **Change settings here, not in the
other files.** Nothing to run.

### `00_generate_tile_grid.py` — cut Canada into squares
Draws a grid of 102 km squares over Canada and keeps the ones with land in
them. You get 776 squares. **You only ever run this once**, and it is already
done.

```bash
python 00_generate_tile_grid.py
```

### `01_search_stac_catalog.py` — ask NASA what photos exist
For one square and one year, asks NASA's catalogue which satellite photos cover
it during summer and are not too cloudy. Writes the answer — a list of download
links — to a small JSON file. **Downloads no photos.** Fast and free.

```bash
python 01_search_stac_catalog.py --tile-id R023C039 --year 2020
python 01_search_stac_catalog.py --all --overwrite     # every square, every year
```

Output: one file per square-year in `.../manifests/`.

### `02_process_tile_composite.py` — the actual work
Reads one shopping list, downloads those photos, removes cloudy pixels, lines
every photo up on your grid, and for each pixel works out the 25th, 50th and
75th percentile of each colour band across the summer. Writes one image file
with 25 layers.

This is the slow step: roughly 20-40 minutes per square-year.

```bash
python 02_process_tile_composite.py --tile-id R023C039 --year 2020 --max-ram-gb 8
```

Useful flags: `--keep-30m` (also save the fine-resolution version),
`--max-ram-gb 8` (**use this — the default of 4 is slower**),
`--limit-granules 12` (quick and dirty, testing only).

### `03_compile_zarr.py` — paste into the national file
Creates the big national file, then pastes finished squares into their correct
place in it. Refuses to write a square into the wrong position.

```bash
python 03_compile_zarr.py --init          # create it once, empty
python 03_compile_zarr.py                 # paste in whatever squares are ready
```

**Create it once with all the years you will ever want.** Squares can be added
any time afterwards; years cannot.

### `run_pipeline.py` — the thing you actually run
Loops 01 -> 02 -> 03 over a list of squares and years, one after another. Logs
failures so you can retry just those.

```bash
python run_pipeline.py --tile-ids R023C039 R023C040 --max-ram-gb 8 --ingest
python run_pipeline.py --retry-failed --max-ram-gb 8 --ingest
python run_pipeline.py --tile-ids R023C039 --dry-run     # just list the jobs
```

`--ingest` pastes each square into the national file the moment it is finished
and deletes the intermediate image, which roughly halves the disk you need.

---

## Two extra tools at the top level

### `extract_points.py` — build a training table from ground points
Give it a CSV of lat/lon points with labels, get back a table of the 25 feature
values at each point for each year. For training a **pixel-based** model, or
for checking values at known locations.

```bash
python extract_points.py --make-example points.csv    # see the format
python extract_points.py --points points.csv --out training.parquet
```

Not needed for a patch/CNN model — those read the cube directly.

### `verify_alignment.py` — are all the grids really the same?
Compares the grid in the settings file against the grid in your label rasters
and your label cubes. If they ever disagree, everything downstream is
misregistered. Run it whenever something feels off.

```bash
python verify_alignment.py
```

---

## `utils/` — shared helpers, nothing to run

| file | what it holds |
|---|---|
| `grid.py` | the master grid, and all square-to-pixel arithmetic |
| `fmask.py` | decodes NASA's cloud mask into keep/discard |
| `hls.py` | works out whether a photo is from Landsat or Sentinel |
| `earthdata_auth.py` | logs in to NASA |

One exception — `grid.py` can be run to print the grid and check it:

```bash
python utils/grid.py
```

---

## `sandbox/` — tools for looking, not for building

**Nothing in here is part of the pipeline.** Deleting the whole folder would
not break anything. These exist to answer "is it doing the right thing?"

### Understanding it

| file | what it answers |
|---|---|
| `RUNBOOK.md` | step-by-step walkthrough on one or two squares |
| `explain_pipeline_and_tests.ipynb` | notebook explaining the pipeline and its tests |
| `demo_step1_search.ipynb` | notebook: run the NASA search live, see one real photo |

### Finding your way around

**`find_tiles.py`** — which square is this place in?
```bash
python find_tiles.py --lat 43.65 --lon -79.38
```

**`map_tiles.py`** — draw the squares on a map of Canada.
```bash
python map_tiles.py --annotate-every 5 --zoom-tile R023C039
```

### Checking the inputs

**`inspect_manifest.py`** — summarise one shopping list: how many photos, how
cloudy, which satellites.
```bash
python inspect_manifest.py --tile-id R023C039 --year 2020
```

**`debug_stac.py`** — when a search returns nothing, this shows exactly which
filter threw everything away. This is what found the bug where 286 real photos
were being reported as zero.
```bash
python debug_stac.py --tile-id R023C039 --year 2020
```

**`estimate_from_manifests.py`** — how long and how much will it cost? Reads
your real shopping lists.
```bash
python estimate_from_manifests.py
python estimate_from_manifests.py --tiles R022C038 R022C039
```

### Checking the outputs

**`inspect_composite.py`** — look at a finished square: statistics plus a
four-panel picture (true colour, false colour, observation count, seasonal
change).
```bash
python inspect_composite.py --tile-id R023C039 --year 2020
```

**`compare_to_labels.py`** — the payoff check. Do the features line up with the
labels pixel-for-pixel, and can the classes actually be told apart?
```bash
python compare_to_labels.py --tile-id R023C039 --year 2020
```

**`diff_composites.py`** — two versions of the same square disagree; where and
by how much? Written to diagnose a change that altered 41% of pixels.
```bash
python diff_composites.py old.tif new.tif --n-blocks 4
```

**`demo_reprojection.py`** — watch one pixel go through the whole process:
photos arriving in different coordinate systems, being lined up, and the
percentiles being worked out. Downloads a few real photos.
```bash
python demo_reprojection.py --tile-id R023C039 --year 2020 --n-granules 4
```

**`verify_label_codes.py`** — are the land-use class numbers right? Lists every
code present in your label rasters and what it maps to, and can check against
the official published legend. **This found a bug where 15% of Canada was
mislabelled.**
```bash
python verify_label_codes.py --source all --whole-raster
python verify_label_codes.py --official
```

---

## `tests/` — automatic checks

Run them after changing anything. Takes about 10 seconds.

```bash
python -m pytest tests/ -q
```

| file | guards |
|---|---|
| `test_compositing.py` | percentiles, encoding, memory budgeting, grid constants |
| `test_integration.py` | end-to-end on fake data: masking order, tiling, zarr round-trip |
| `test_fmask.py` | cloud mask decoding |
| `test_hls_identification.py` | Landsat vs Sentinel, using real catalogue strings |
| `test_alignment_logic.py` | the grid-mismatch guard |
| `test_scripts_runnable.py` | every script above actually starts |

---

## Other documents here

| file | what it is |
|---|---|
| `README.md` | the technical write-up: design decisions and why |
| `COST_AND_TIME.md` | what the national run costs and how long, with real numbers |
| `MAP.md` | this file |

---

## Common jobs

**"Run some squares"**
```bash
python run_pipeline.py --tile-ids R023C039 R023C040 --max-ram-gb 8 --ingest
```

**"It crashed partway"**
```bash
python run_pipeline.py --retry-failed --max-ram-gb 8 --ingest
```

**"Did it work?"**
```bash
python sandbox/inspect_composite.py --tile-id R023C039 --year 2020
python sandbox/compare_to_labels.py --tile-id R023C039 --year 2020
```

**"A search came back empty"**
```bash
python sandbox/debug_stac.py --tile-id R023C039 --year 2020
```

**"Where is this place?"**
```bash
python sandbox/find_tiles.py --lat 43.65 --lon -79.38
```

**"I changed some code"**
```bash
python -m pytest tests/ -q
```

---

## Two files you can delete

- `00_generate_mgrs_grid.py` — replaced by `00_generate_tile_grid.py`; it is a
  stub that exits with a pointer message.
- `sandbox/__pycache__/` — compiled leftovers, regenerated automatically.

---
---

# Part 2 — the algorithms, step by step

Written from the code, so you can check the logic and the order of operations.
Where an ordering is correctness-critical it is called out, because in several
places doing the same operations in a different order silently produces wrong
answers rather than an error.

---

## 00 · `00_generate_tile_grid.py` — cut Canada into squares

```
START
  |
  +-- check the master grid is self-consistent          check_grid_consistency()
  |     origins match at 30 m and 100 m?
  |     tile size divides evenly at both?               -> if not, STOP
  |
  +-- lay a lattice over the WHOLE master grid          all_tile_ids()
  |     26 rows x 59 cols = 1534 squares
  |     each is exactly 1020 x 1020 pixels at 100 m
  |
  +-- decide which squares are worth keeping            --clip-to
  |     |
  |     +-- "reference" (default)
  |     |     read the AAFC label raster at ~1 km       _valid_label_mask()
  |     |     mark pixels that hold a real label
  |     |     for each square, what fraction is valid?  occupancy_by_label_raster()
  |     |
  |     +-- "land-file": overlap with a polygon layer   occupancy_by_vector()
  |     +-- "none": keep everything
  |
  +-- drop squares below --min-valid-frac (0.001)
  |     1534 -> 776 squares
  |
  +-- write geojson: tile_id, row, col, valid_frac, geometry
END
```

**Why occupancy is measured against the labels, not a coastline.** A square with
no label data cannot contribute to weak-supervision training, so downloading
imagery for it is pure waste. Filtering on labels is both cheaper than fetching
a coastline and more directly the thing you care about.

**Why squares are defined in pixels, not metres.** 1020 pixels at 100 m is
102 km, which is also exactly 3400 pixels at 30 m. Defining them in pixel space
guarantees a square boundary never lands mid-pixel at either resolution, and it
is what lets step 03 write one square into one Zarr chunk with no resampling.

---

## 01 · `01_search_stac_catalog.py` — ask NASA what photos exist

```
for each (square, year):
  |
  +-- skip if the manifest already exists, unless --overwrite
  |
  +-- take the square's shape, reproject 4 corners to lon/lat
  |     (still a square; NASA's catalogue wants degrees)
  |
  +-- ask the catalogue                                 search_tile_year()
  |     collections : HLSL30.v2.0, HLSS30.v2.0
  |     intersects  : the square's polygon
  |     datetime    : Jun 1 - Sep 30 of that year
  |     query       : cloud < 50%
  |     retry up to 4 times with 2/4/8 s backoff
  |
  +-- for each photo the catalogue returned:
  |     |
  |     +-- cloud >= 50% ?                       -> drop   (server filter is not trusted)
  |     +-- Landsat or Sentinel?                          sensor_of(granule_id)
  |     |     read from the GRANULE ID, not the collection id
  |     +-- can't tell which sensor ?             -> drop + WARN
  |     +-- no cloud-mask (Fmask) file ?          -> drop + WARN
  |     +-- no reflectance band at all ?          -> drop + WARN
  |     +-- otherwise KEEP: id, sensor, date, cloud %, download links
  |
  +-- write to a .tmp file, then rename into place
END
```

**The ordering that matters: cloud filter before sensor lookup.** Cloud is the
only cheap, expected reason to discard a photo. Everything after it means an
assumption about the catalogue is wrong — so those three cases print a warning
rather than quietly reducing the count.

**Why the sensor comes from the granule id.** The catalogue accepts
`HLSS30.v2.0` as a search term but reports the collection back as `HLSS30_2.0`.
Matching on the collection id meant every band lookup missed and every photo was
discarded: 286 real photos over Saskatoon became "0 granules" with no error. The
granule id (`HLS.S30.T13UDU.2020153T180921.v2.0`) is part of NASA's product
naming and does not drift.

**Why the atomic rename.** A manifest either exists complete or not at all, so an
interrupted bulk run can be resumed without half-written JSON files.

---

## 02 · `02_process_tile_composite.py` — the actual work

This is the slow step and the one with the most correctness traps.

```
START (one square, one year)
  |
  +-- read the manifest                                 load_manifest()
  +-- download every file to the cache                  download_granules()
  |     8 parallel workers, resumable (skips existing)
  |
  +-- how many horizontal strips to stay under RAM?     choose_row_blocks()
  |     accounts for: the time stack, np.sort's copy,
  |     the output accumulator, the mask cache, GDAL
  |
  +-- FOR EACH BAND (blue, green, red, nir, swir1, swir2):
  |     |
  |     +-- FOR EACH STRIP of the square:
  |     |     |
  |     |     +-- FOR EACH photo:
  |     |     |     |
  |     |     |     +-- 1. read the cloud mask AS INTEGERS               read_valid_mask()
  |     |     |     |      cached bit-packed, decoded once per photo
  |     |     |     |
  |     |     |     +-- 2. does this photo reach this strip at all?      source_window()
  |     |     |     |      no  -> fill with NaN, never open the file
  |     |     |     |
  |     |     |     +-- 3. read the band, MASK IT, then scale           read_masked_reflectance()
  |     |     |     |      cloud/shadow/cirrus -> NaN
  |     |     |     |      x 0.0001 -> real reflectance
  |     |     |     |      clip to -0.2 .. 1.6
  |     |     |     |
  |     |     |     +-- 4. reproject onto the square's grid             warp_to_block()
  |     |     |            NaN declared as nodata to GDAL
  |     |     |
  |     |     +-- now: a stack of photos, all on the same grid
  |     |     |
  |     |     +-- 5. per pixel, sort the values and read off            percentile_stats()
  |     |            P25, P50, P75   (NaN sorts to the end)
  |     |            count the valid ones -> N_OBS
  |     |            fewer than 3 valid -> NaN
  |     |
  |     +-- AMP = P75 - P25
  |
  +-- if no pixel anywhere reached 3 observations -> STOP, loudly
  |
  +-- (optional --keep-30m) write the 30 m file
  |
  +-- 6. average 30 m -> 100 m, nodata declared          downsample()
  |
  +-- encode to int16 (x 10000), write 25 named bands    write_geotiff()
  +-- delete the cache unless --keep-cache
END
```

### The five orderings that must not be swapped

**1. Read the cloud mask as integers, never as floats.** Opening it with
`masked=True` gives a float array where nodata is NaN; casting NaN to `uint8`
silently produces 0, which decodes as "clear sky". Every cloudy pixel would be
kept.

**2. Mask BEFORE reprojecting, not after.** Reprojection interpolates. Do it
first and cloud brightness is smeared into neighbouring clear pixels, and a
separately-reprojected mask no longer lines up with the pixels it was meant to
remove. Both errors are invisible in the output.

**3. Give GDAL the WHOLE photo, never a cropped piece.** This one was learned the
hard way. Cropping the read to just the strip made the step 3.2x faster and
changed 41% of output pixels — because GDAL's warper asks for a bigger source
area than a bilinear kernel implies, and clamps silently when handed less. The
margin needed is geometry-dependent (~224 pixels at 52°N, more than 512 at
45°N), so no fixed value is safe. Skipping photos with **zero** overlap is exact
and is kept; cropping is not.

**4. Declare nodata when averaging 30 m to 100 m.** Without it, one NaN inside a
100 m cell poisons the whole cell. With it, the cell is the mean of its *valid*
30 m cells.

**5. Percentiles by sorting, not `np.nanpercentile`.** Identical results,
measured 190x faster. `nanpercentile` was 98% of the runtime before this change.

### Why percentiles at all, rather than a median

A single annual median collapses phenology — the seasonal signal that separates
cropland from grassland and deciduous from coniferous. P25/P50/P75 keep a cheap
summary of the whole season's distribution at the same download cost, and
`AMP = P75 - P25` is a robust measure of how much the pixel changed over summer.

`N_OBS` is not a feature. It is a confidence weight: a pixel built from 2 clear
images should not count as much as one built from 40.

---

## 03 · `03_compile_zarr.py` — paste into the national cube

Two separate operations that are easy to confuse.

### `--init` — create the empty cube, once

```
  +-- does the store exist already? -> stop unless --overwrite
  |
  +-- CHECK the grid in CONFIG against the real label cube    verify_against_label_zarr()
  |     disagree -> RAISE. Nothing is created.
  |
  +-- build a lazy all-nodata array
  |     shape  = (years, 26478, 59925)
  |     chunks = (1, 1020, 1020)  = one year, one square
  |
  +-- write METADATA ONLY (compute=False)
        instant, near-zero disk. Chunks appear as squares are written.
```

**Why the grid check happens here.** Creating the store commits every square that
follows to this geometry. It is the one moment where a mismatch can still be
caught for free.

### default run — paste finished squares in

```
for each finished .tif found on disk:
  |
  +-- read it, keyed BY BAND NAME, not by position       read_tile()
  |     a band without a name        -> RAISE
  |     a missing expected layer     -> RAISE
  |
  +-- does the file's top-left corner match where this
  |   square belongs in the national grid, to 1e-6 m?    write_tile()
  |     no -> RAISE "refusing to write a misregistered tile"
  |
  +-- write into that exact region of the cube
  |     no coordinates passed (the store already has them)
  |
  +-- after all squares: consolidate the metadata        _consolidate()
```

**Why match on band names.** A file written by an older run could have its layers
in a different order. Matching by name means that fails loudly instead of
silently scrambling the cube.

**Why one square = one chunk.** The write touches exactly one chunk, so there is
no read-modify-write and two workers writing neighbouring squares can never
corrupt each other.

---

## `run_pipeline.py` — the driver

```
  +-- build the job list: your squares x your years
  +-- --dry-run ? print and exit
  |
  +-- --ingest ? load step 03 and check the store exists
  |     a year not already in the store -> STOP
  |     (Zarr regions cannot grow a dimension)
  |
  +-- run 01 over all jobs
  +-- run 02 over all jobs, and as each one SUCCEEDS:
  |     write it into the cube, delete the .tif
  |
  +-- log every job to pipeline_runs.jsonl
  +-- consolidate the cube metadata
  +-- report failures -> re-run with --retry-failed
```

**Threads, not processes.** Each job is a subprocess doing the real work, so the
driver is only waiting on I/O. Threads are the right primitive for that.

**Why `--ingest` deletes as it goes.** 776 squares x 13 years of GeoTIFFs is
~175 GB, and the cube holding the same content is another ~175 GB. Ingesting and
deleting keeps only the cube.

---

## `verify_alignment.py` — are all the grids really the same?

### The worry it exists to settle

Your labels live in `canada_lulc_100m_v4.zarr`. This pipeline measured its grid
from `aafc_lulc_2020.tif`. Those *should* be the same grid — the zarr was built
from that tif — but "should" is not a basis for a 10,000-job run.

A sub-pixel offset would not crash anything. It would quietly shift every
feature half a pixel away from its label, degrading every model you train, and
you would probably blame the model.

### What is compared against what

Six independent sources of "where is pixel (0,0)":

| source | what it is | how the grid is obtained |
|---|---|---|
| `aafc_lulc_2020.tif` @100m | the aligned label raster | read its geotransform |
| `aafc_lulc_2020.tif` @30m | same, fine resolution | read its geotransform |
| `canada_lulc_100m_v4.zarr` | **where your labels actually live** | rebuilt from x/y arrays |
| `canada_lulc_30m_v5.zarr` | same, fine resolution | rebuilt from x/y arrays |
| `CONFIG.MASTER_GRID` | what this pipeline *declares* | the hardcoded constants |
| `canada_hls_features_100m.zarr` | this pipeline's own output | rebuilt from x/y arrays |

**The zarr grids are deliberately NOT read from stored metadata.** The code reads
the x and y **coordinate arrays** and reconstructs the geometry from them:
spacing from `diff(x)`, then step back half a pixel from the first centre to get
the left edge. That is the path a consumer of the cube actually takes, so it
catches the case where the metadata and the coordinates disagree with each
other. Reading the cached transform would just be asking the same question
twice.

Each of the six is reduced to the same five numbers: pixel size, left edge of
column 0, top edge of row 0, width, height.

### The algorithm

```
START
  |
  +-- collect all six grids                                  collect()
  |     a missing file is SKIPPED with a note, not an error
  |     (the output cube may not exist yet)
  |
  +-- print them side by side, so you can eyeball them
  |
  +-- CHECK 1: same-resolution agreement            compare_same_res()
  |     take the first grid as reference, and for each other one:
  |       left/top edge differ by more than 1 mm ?  -> PROBLEM
  |         reported in metres AND in pixels
  |       pixel size differs ?                      -> PROBLEM
  |       width or height differs ?                 -> PROBLEM
  |
  +-- CHECK 2: cross-resolution consistency         compare_cross_res()
  |     do the 30 m and 100 m grids share an origin ?  -> else PROBLEM
  |     lcm(30, 100) = 300 m
  |     is TILE_SIZE_M a multiple of 300 ?            -> else PROBLEM
  |
  +-- CHECK 3: same coordinate system
  |     compare every CRS against the first, via pyproj equals()
  |
  +-- CHECK 4: pixel-level spot check                       spot_check()
  |     for four specific pixels -- (0,0), (1,1), the middle,
  |     and the last one -- compute the ground coordinate of
  |     that pixel's CENTRE in every source, and measure the
  |     spread. Spread above 1 mm -> PROBLEM
  |
  +-- PASSED, or FAILED with every problem listed
END
```

### Why the tolerance is 1 mm

`TOL_M = 1e-3`. That is one hundred-thousandth of a 100 m pixel — far below any
offset that could arise from a real misalignment, but comfortably above
floating-point noise. Anything above it is a genuine problem even though it is a
tiny fraction of a pixel.

### The thing about 30 m and 100 m that surprises people

**Individual pixels do not nest, and that is correct.** 100 / 30 = 3.33, so a
100 m cell covers three-and-a-third 30 m cells — the fourth straddles the
boundary. The check does not look for nesting, because nesting is impossible.

What it checks instead:

1. **Same origin.** Both grids are anchored to the same corner, so they are in
   the same coordinate frame.
2. **They re-coincide every 300 m** — the lowest common multiple of 30 and 100 —
   and `TILE_SIZE_M = 102,000` is a multiple of 300. So every *tile* boundary
   lands exactly on a pixel edge in both grids, even though individual pixels
   inside the tile do not line up.

Partial overlap within a tile is handled correctly by the area-weighted
averaging in step 02 — which is exactly why `Resampling.average` is used there
rather than a simple block mean.

### What a failure looks like

```
100m ORIGIN MISMATCH: 'zarr canada_lulc_100m_v4' is offset from
'tif aafc_lulc_2020 @100m' by (50.000000, 0.000000) m = (0.5000, 0.0000) pixels
```

Half a pixel. Nothing would crash. Every training sample would be wrong.

### What it does NOT prove

The script says this itself on success, and it matters:

- **only geometry, not values.** It proves feature pixel (i,j) and label pixel
  (i,j) are the same hectare. It says nothing about whether the label at that
  pixel is *correct* — that is what `sandbox/verify_label_codes.py` is for, and
  that check found a real bug this one could never see.
- nothing about grids not in the list above.
- nothing about the future. Rebuilding the label cubes could change the grid, so
  **re-run this after any rebuild of `1_harmonizing` or `2_zarr_compilation`.**

### When to run it

```bash
python verify_alignment.py
python verify_alignment.py --strict     # exit code 1 on mismatch, for scripts
```

- before a large run
- after rebuilding the label cubes
- whenever a result looks subtly wrong in a way you cannot explain

A related but narrower check runs automatically inside `03_compile_zarr.py
--init`: `verify_against_label_zarr()` compares CONFIG's grid against the label
cube and refuses to create the store on mismatch. That is the one guard you
cannot forget to run.

---

## `extract_points.py` — ground points to a training table

```
  +-- read the CSV, find the lon/lat columns
  +-- lon/lat -> Albers metres -> grid row/col          locate()
  |     using the SAME grid constants the cube was built from
  +-- drop points outside the grid (warn)
  +-- work out which square each point falls in
  |
  +-- GROUP BY SQUARE, then for each square:
  |     read that square's block ONCE
  |     look up every point in it from memory
  |
  +-- unscale reflectance, -9999 -> NaN
  +-- drop unobserved pixels, and N_OBS < --min-obs
  +-- write parquet
```

**The whole point is the grouping.** Reading point-by-point costs ~676 MB of
decompression per point, because a chunk is 2 MB and one point needs 325 of
them. Grouped by square, a square holding 500 points costs the same as one
holding 1. Minutes instead of days.

---

## Order of execution, end to end

```
ONCE, ever:
   00_generate_tile_grid.py            -> 776 squares      [done]
   03_compile_zarr.py --init           -> empty cube       [done]

PER SQUARE-YEAR, repeatable and resumable:
   01_search_stac_catalog.py           -> manifest
   02_process_tile_composite.py        -> .tif
   03 write_tile                       -> into the cube

   run_pipeline.py --ingest does all three in a loop

AFTERWARDS:
   sandbox/compare_to_labels.py        -> is it any good?
   extract_points.py                   -> training table
```

Every stage is idempotent: 01 skips manifests that exist, 02 skips .tif files
that exist unless `--overwrite`, and 03 overwrites a square's region with
identical content. Re-running after a crash is always safe.
