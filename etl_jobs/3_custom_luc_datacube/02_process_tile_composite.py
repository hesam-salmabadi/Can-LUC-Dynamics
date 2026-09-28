"""
Step 2: Download + composite one tile x one year into percentile features.

This is the memory-bounded worker at the heart of the pipeline. It runs once
per (tile_id, year) and never holds more than one tile's worth of data.

What it produces
----------------
For each of the 6 canonical bands: the per-pixel 25th, 50th and 75th
percentile of all cloud-free summer observations, plus AMP = P75 - P25.
Plus one N_OBS layer (count of valid observations per pixel). 25 layers total.

A single median collapses phenology, which is the main signal separating
cropland from grassland and deciduous from coniferous. Percentiles keep a
cheap summary of the within-season distribution at the same download cost,
and AMP is a robust seasonal-variability proxy that survives outliers far
better than a min/max range.

N_OBS is not a feature. It is a confidence weight: a pixel composited from 2
observations should not carry the same weight in weak-supervision training as
one composited from 40. Pixels below CONFIG.MIN_VALID_OBS are written as
nodata rather than as a percentile of 1-2 samples.

Order of operations (this ordering is the correctness-critical part)
--------------------------------------------------------------------
  1. Download each granule's assets to a local cache.
  2. Read Fmask AS AN INTEGER in the granule's OWN grid.
  3. Mask cloud/shadow/cirrus IN THE SOURCE GRID, before any resampling.
     Masking after reprojection is wrong: bilinear resampling first smears
     cloud radiance into neighbouring pixels, and the separately-resampled
     mask no longer lines up with the pixels it was meant to remove.
  4. Apply the HLS scale factor (0.0001) so the cube is real reflectance.
  5. Reproject the already-masked band onto the tile's master-grid 30m window,
     with nodata declared to GDAL so it is excluded from interpolation.
  6. Percentiles over the time stack, computed in row blocks.
  7. Area-average 30m -> 100m, again with nodata declared, so that a 100m cell
     is the mean of its VALID 30m cells rather than NaN-poisoned.
  8. Write int16 (reflectance x 10000), band descriptions embedded.

Memory
------
Peak is dominated by the per-band time stack (n_granules x block_h x cols x 4
bytes, float32 because it must carry NaN) plus the copy np.sort makes of it.
Horizontal row blocks trade extra local disk reads for a proportional
reduction in RAM; the count is chosen by choose_row_blocks() to stay under
`--max-ram-gb`. See that function for the full allocation accounting -- in
particular ~2.2 GB is held for the whole tile-year regardless of blocking, so
a budget below about 3 GB cannot be met at 3400^2 no matter how finely the
tile is split.

Disk
----
Granules are cached under CONFIG.GRANULE_CACHE_DIR, on the data drive. One
tile-year at 282 granules is roughly 21 GB. It is deliberately NOT the system
temp dir: on macOS $TMPDIR is on the boot volume.

Usage:
    python 02_process_tile_composite.py --tile-id R012C034 --year 2020
    python 02_process_tile_composite.py --tile-id R012C034 --year 2020 --keep-30m
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from CONFIG import (
    CANONICAL_BANDS,
    GRANULE_CACHE_DIR,
    FMASK_MASK_ADJACENT,
    FMASK_MASK_CIRRUS,
    FMASK_MASK_CLOUD,
    FMASK_MASK_SHADOW,
    FMASK_MASK_SNOW,
    FMASK_MASK_WATER,
    FMASK_MAX_AEROSOL,
    HLS_FILL_VALUE,
    HLS_SCALE_FACTOR,
    MANIFEST_DIR,
    MIN_VALID_OBS,
    NATIVE_RESOLUTION_M,
    NODATA,
    OBS_COUNT_NAME,
    OUTPUT_LAYERS,
    OUTPUT_SCALE,
    PERCENTILES,
    PERCENTILE_BLOCK_ROWS,
    STAT_NAMES,
    TARGET_CRS,
    TARGET_RESOLUTION_M,
    TILE_COMPOSITE_DIR,
    TILE_COMPOSITE_DIR_30M,
)
from utils.fmask import get_valid_mask
from utils.grid import tile_bounds, tile_shape

# utils.earthdata_auth is imported lazily inside __main__ so that the pure-NumPy
# statistics and encoding logic below stays importable (and unit-testable)
# without earthaccess installed or credentials configured.

# Reflectance outside this range is non-physical; clip rather than let a bad
# scene blow out the int16 encoding.
REFLECTANCE_CLIP = (-0.2, 1.6)

FMASK_KWARGS = dict(
    mask_cloud=FMASK_MASK_CLOUD,
    mask_adjacent=FMASK_MASK_ADJACENT,
    mask_shadow=FMASK_MASK_SHADOW,
    mask_cirrus=FMASK_MASK_CIRRUS,
    mask_snow=FMASK_MASK_SNOW,
    mask_water=FMASK_MASK_WATER,
    max_aerosol=FMASK_MAX_AEROSOL,
)


# ---------------------------------------------------------------------------
# Manifest + download
# ---------------------------------------------------------------------------
def load_manifest(tile_id: str, year: int) -> dict:
    path = os.path.join(MANIFEST_DIR, f"{tile_id}_{year}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No manifest at {path}. Run 01_search_stac_catalog.py for this tile/year first."
        )
    with open(path) as f:
        return json.load(f)


def _download_one(session, url: str, dest: str, retries: int = 3) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".part"
    for attempt in range(retries):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception:  # noqa: BLE001
            if os.path.exists(tmp):
                os.remove(tmp)
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (2 ** attempt))
    return dest  # pragma: no cover


def download_granules(granules: list, cache_dir: str, session, workers: int = 8) -> list:
    """Fetch every asset to `cache_dir` and return granules with local paths.

    Downloading first (rather than warping straight off /vsicurl) matters here
    because each granule is read once per band plus once per row block. Over
    HTTPS that would re-fetch the same bytes many times; from local disk it is
    free, which is what makes --row-blocks a cheap way to bound RAM.
    """
    os.makedirs(cache_dir, exist_ok=True)
    jobs = []
    for g in granules:
        for band, href in g["assets"].items():
            dest = os.path.join(cache_dir, f"{g['granule_id']}.{band}.tif")
            jobs.append((href, dest))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: _download_one(session, j[0], j[1]), jobs))

    local = []
    for g in granules:
        g = dict(g)
        g["assets"] = {
            band: os.path.join(cache_dir, f"{g['granule_id']}.{band}.tif")
            for band in g["assets"]
        }
        local.append(g)
    return local


# ---------------------------------------------------------------------------
# Per-granule read + mask + reproject
# ---------------------------------------------------------------------------
class Timer:
    """Phase timings, so optimisation targets measurements not guesses."""

    def __init__(self):
        self.t = {}
        self.n = {}

    def add(self, phase: str, seconds: float):
        self.t[phase] = self.t.get(phase, 0.0) + seconds

    def count(self, what: str, n: int = 1):
        self.n[what] = self.n.get(what, 0) + n

    def report(self, total_wall: float):
        print("\n[profile]")
        for phase, secs in sorted(self.t.items(), key=lambda kv: -kv[1]):
            print(f"    {phase:<28}{secs:8.1f} s   {secs / total_wall:5.1%}")
        acc = sum(self.t.values())
        print(f"    {'(unaccounted)':<28}{total_wall - acc:8.1f} s   "
              f"{(total_wall - acc) / total_wall:5.1%}")
        print(f"    {'TOTAL':<28}{total_wall:8.1f} s")
        if self.n:
            print("\n[counts]")
            for what, n in sorted(self.n.items(), key=lambda kv: -kv[1]):
                print(f"    {what:<28}{n:8,}")


TIMER = Timer()


class MaskCache:
    """Decoded Fmask keep-masks, cached bit-packed.

    Step 2 loops band-outer (to bound memory), so without a cache the Fmask for
    every granule is read from disk and bit-decoded once PER BAND -- six times
    the necessary work. Storing the decoded boolean mask costs 13.4 MB per
    granule, which is too much at 199 granules; np.packbits makes it 1.7 MB,
    so the whole tile-year fits in ~330 MB.
    """

    def __init__(self):
        self._d = {}

    def get(self, granule_id: str, fmask_path: str):
        hit = self._d.get(granule_id)
        if hit is None:
            t0 = time.perf_counter()
            valid, profile = read_valid_mask(fmask_path)
            TIMER.add("fmask read+decode", time.perf_counter() - t0)
            self._d[granule_id] = (np.packbits(valid), valid.shape, profile)
            return valid, profile

        packed, shape, profile = hit
        t0 = time.perf_counter()
        valid = np.unpackbits(packed, count=shape[0] * shape[1]).astype(bool)
        TIMER.add("fmask cache unpack", time.perf_counter() - t0)
        return valid.reshape(shape), profile

    def clear(self):
        self._d.clear()


def read_valid_mask(fmask_path: str) -> tuple:
    """Read Fmask as an integer in its native grid and decode it to a keep-mask.

    masked=False is deliberate: opening with masked=True yields a float array
    whose nodata cells are NaN, and casting NaN to uint8 silently produces 0,
    which decodes as 'clear sky'. Fmask must stay integral.
    """
    with rasterio.open(fmask_path) as src:
        arr = src.read(1, masked=False)
        profile = (src.transform, src.crs)
    return get_valid_mask(arr, **FMASK_KWARGS), profile


#: WHY THERE IS NO PARTIAL READ HERE
#: ---------------------------------
#: The obvious optimisation is to read only the part of a granule that overlaps
#: the current row block: the granule is otherwise read IN FULL once per block
#: per band (6,768 whole-file reads per tile-year at 282 granules), and
#: profiling put 67% of runtime in that read. It was implemented and measured at
#: 3.2x faster -- and then abandoned, because it changed the output.
#:
#: GDAL's warper does not merely sample a 2x2 bilinear kernel. For each internal
#: destination chunk it computes a required source window with its own safety
#: margin, and when the array it is handed is smaller than that, it clamps and
#: the ENTIRE chunk shifts slightly rather than just the chunk's edge. Measured
#: on the real tile: 41% of pixels differed, median 0.0003 and p99 0.0046
#: reflectance, with only 0.6% of the differences anywhere near a block seam.
#: N_OBS was bit-identical, so no observation was lost -- the values were simply
#: resampled from a marginally different source footprint.
#:
#: The margin cannot be derived, only measured, and it is geometry-dependent:
#:
#:     smallest pad giving an EXACT match, synthetic granule per region
#:         SK  ~52N   224 px        north ~61N   <=256 px
#:         BC  ~49N   <=512 px      Yukon ~65N   <=256 px
#:         ON  ~45N   >512 px  (still differing at 512)
#:
#: Any constant is therefore a guess that silently degrades somewhere in Canada,
#: and "somewhere" is exactly where nobody would look. Reverted.
#:
#: What IS kept is the cheap, exact half of the idea: a granule whose footprint
#: does not intersect this block at all cannot contribute to it, so the file is
#: never opened. That skipped 1,416 of 6,768 reads on the real tile with N_OBS
#: unchanged, which is the direct evidence that nothing was lost.
#:
#: If this needs revisiting, the safe lever is halving the stack's memory
#: (int16 + a sentinel instead of float32 + NaN) so that FEWER BLOCKS are
#: needed. Fewer blocks means fewer whole-file re-reads, with no change to what
#: any single warp is handed.


def source_window(src_transform, src_crs, src_shape, dst_transform, dst_shape):
    """Does this granule's footprint reach this destination block at all?

    Returns a Window covering the WHOLE granule when it does -- deliberately,
    see the note above: handing reproject() a sub-array changes its output.
    Returns None when there is no overlap, so the caller can skip the file.
    """
    dst_bounds = array_bounds(dst_shape[0], dst_shape[1], dst_transform)
    try:
        # densify_pts matters: Albers <-> UTM edges are curved, so transforming
        # only the four corners can under-cover the true footprint and clip a
        # sliver off the block.
        src_bounds = transform_bounds(TARGET_CRS, src_crs, *dst_bounds, densify_pts=21)
    except Exception:  # noqa: BLE001 - unprojectable block; fall back to full read
        return Window(0, 0, src_shape[1], src_shape[0])
    if not all(np.isfinite(src_bounds)):
        return Window(0, 0, src_shape[1], src_shape[0])

    win = from_bounds(*src_bounds, transform=src_transform)
    # Overlap test only. No padding, because the result is never used to crop
    # the read -- an empty intersection means "skip this file", anything else
    # means "read all of it".
    col_off = max(0, int(math.floor(win.col_off)))
    row_off = max(0, int(math.floor(win.row_off)))
    col_end = min(src_shape[1], int(math.ceil(win.col_off + win.width)))
    row_end = min(src_shape[0], int(math.ceil(win.row_off + win.height)))

    if col_end <= col_off or row_end <= row_off:
        return None
    return Window(0, 0, src_shape[1], src_shape[0])


def read_masked_reflectance(band_path: str, valid: np.ndarray) -> tuple:
    """Read one reflectance band, mask it in the SOURCE grid, and scale it.

    Reads the whole band deliberately -- see the note above source_window() for
    why cropping the read to the current block changes reproject()'s output.
    """
    _t0 = time.perf_counter()
    with rasterio.open(band_path) as src:
        raw = src.read(1, masked=False)
        nodata = src.nodata
        src_transform, src_crs = src.transform, src.crs

    if raw.shape != valid.shape:
        raise ValueError(
            f"{os.path.basename(band_path)} shape {raw.shape} does not match its "
            f"Fmask {valid.shape}; refusing to apply a misaligned mask"
        )

    arr = raw.astype(np.float32)
    fill = raw == (nodata if nodata is not None else HLS_FILL_VALUE)
    fill |= raw == HLS_FILL_VALUE

    arr *= np.float32(HLS_SCALE_FACTOR)
    arr[fill | ~valid] = np.nan
    # np.clip with a `where=` mask allocates a second boolean array and takes a
    # slow path; clipping unconditionally leaves NaN untouched anyway, because
    # every comparison against NaN is False.
    np.clip(arr, REFLECTANCE_CLIP[0], REFLECTANCE_CLIP[1], out=arr)
    TIMER.add("band read+mask+scale", time.perf_counter() - _t0)
    return arr, src_transform, src_crs


#: GDAL warps single-threaded unless told otherwise. Warping is the dominant
#: cost in this step, so this is the single biggest lever available.
WARP_THREADS = max(1, (os.cpu_count() or 4))


def warp_to_block(arr, src_transform, src_crs, dst_transform, dst_shape,
                  resampling=Resampling.bilinear, num_threads: int = None) -> np.ndarray:
    """Reproject an already-masked float array onto a destination block.

    src_nodata/dst_nodata are declared as NaN so GDAL excludes masked cells
    from the interpolation kernel instead of averaging them in.
    """
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    t0 = time.perf_counter()
    reproject(
        source=arr,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=TARGET_CRS,
        dst_nodata=np.nan,
        resampling=resampling,
        num_threads=WARP_THREADS if num_threads is None else num_threads,
        warp_mem_limit=512,
    )
    TIMER.add("warp (reproject)", time.perf_counter() - t0)
    return dst


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _percentiles_by_sort(block: np.ndarray, counts: np.ndarray, percentiles) -> np.ndarray:
    """Per-pixel percentiles along axis 0, via a single sort.

    Replaces np.nanpercentile, which was the dominant cost in this step.
    nanpercentile copies the array, relocates NaNs, then partitions -- for a
    (12, 512, 3400) block repeated six times per tile-year that is enormous.

    np.sort already places NaN at the END of each column, so one sort gives us
    every valid value in order, contiguous at the front, with `counts` telling
    us how many there are. The percentile is then a lookup plus a linear
    interpolation between two neighbours -- which is exactly what
    numpy's default 'linear' method computes, so results are identical.
    """
    srt = np.sort(block, axis=0)          # NaNs sort to the end
    n = counts.astype(np.float64)
    out = np.empty((len(percentiles), *counts.shape), dtype=np.float32)
    last = max(0, block.shape[0] - 1)

    for i, p in enumerate(percentiles):
        # Virtual position within the valid values only.
        pos = (n - 1.0) * (p / 100.0)
        np.clip(pos, 0, None, out=pos)
        lo = np.floor(pos).astype(np.intp)
        hi = np.ceil(pos).astype(np.intp)
        np.clip(lo, 0, last, out=lo)
        np.clip(hi, 0, last, out=hi)
        frac = (pos - lo).astype(np.float32)

        v_lo = np.take_along_axis(srt, lo[None, ...], axis=0)[0]
        v_hi = np.take_along_axis(srt, hi[None, ...], axis=0)[0]
        out[i] = v_lo + (v_hi - v_lo) * frac

    out[:, counts == 0] = np.nan
    return out


def percentile_stats(stack: np.ndarray, block_rows: int = PERCENTILE_BLOCK_ROWS):
    """Per-pixel percentiles over axis 0, computed in row blocks.

    `stack` is (time, rows, cols) float32 with NaN for masked observations.
    Returns (stats, n_obs) where stats is (len(PERCENTILES), rows, cols).

    Row-blocking matters because np.nanpercentile internally copies and sorts;
    doing it on a full (100, 3400, 3400) stack would transiently need several
    times the stack's own footprint.
    """
    _t0 = time.perf_counter()
    n_t, rows, cols = stack.shape
    stats = np.full((len(PERCENTILES), rows, cols), np.nan, dtype=np.float32)
    n_obs = np.zeros((rows, cols), dtype=np.int16)

    for r0 in range(0, rows, block_rows):
        r1 = min(rows, r0 + block_rows)
        block = stack[:, r0:r1, :]
        counts = np.count_nonzero(np.isfinite(block), axis=0)
        n_obs[r0:r1, :] = counts.astype(np.int16)

        stats[:, r0:r1, :] = _percentiles_by_sort(block, counts, PERCENTILES)

        # Below the minimum observation count the percentiles are meaningless.
        weak = counts < MIN_VALID_OBS
        if weak.any():
            stats[:, r0:r1, :][:, weak] = np.nan

    TIMER.add("percentiles", time.perf_counter() - _t0)
    return stats, n_obs


#: One HLS granule's Fmask is 3660 x 3660; np.packbits stores it 8 pixels per
#: byte. MaskCache holds one of these per granule for the whole tile-year.
FMASK_PACKED_BYTES = (3660 * 3660) // 8

#: GDAL's warp buffer (warp_mem_limit=512 MB) plus the transient per-granule
#: native-resolution float32 array and its unpacked boolean mask.
WARP_OVERHEAD_BYTES = 768 * (1 << 20)


def choose_row_blocks(n_granules: int, rows: int, cols: int, max_ram_gb: float) -> int:
    """Number of horizontal strips needed to keep PEAK RAM under budget.

    Two allocations scale with the block height, both float32 (not int16 --
    the stack has to hold NaN for masked observations, so it cannot be
    integral):

        stack        n_granules x block_h x cols x 4     (composite_tile_year)
        sorted copy  n_granules x sort_h  x cols x 4     (np.sort inside
                     _percentiles_by_sort; sort_h = min(block_h,
                     PERCENTILE_BLOCK_ROWS))

    Three more are held for the WHOLE tile-year no matter how finely it is
    blocked, so they must be SUBTRACTED from the budget rather than divided
    into it:

        stats_30m    6 bands x 4 stats x rows x cols x 4   (~1.03 GiB at 3400^2)
        mask cache   n_granules x FMASK_PACKED_BYTES       (~0.44 GiB at 282)
        warp/GDAL    WARP_OVERHEAD_BYTES

    The previous version modelled the stack as int16 with a x3 fudge factor,
    ignored the sort copy entirely, and ignored all three persistent
    allocations. At 282 granules it reported "5 blocks to stay under 4.0 GB"
    for a run whose true peak was about 6.4 GB -- which is what ran a 16 GB
    Mac mini out of memory once the 21 GB of downloaded granules was also
    competing for the page cache.
    """
    if n_granules == 0:
        return 1

    f32 = 4
    persistent = (
        len(CANONICAL_BANDS) * len(STAT_NAMES) * rows * cols * f32
        + n_granules * FMASK_PACKED_BYTES
        + WARP_OVERHEAD_BYTES
    )
    budget = max_ram_gb * (1 << 30) - persistent
    per_row = n_granules * cols * f32

    if budget <= per_row:
        # The fixed overhead alone exceeds the budget. One row per block is the
        # most we can do; say so rather than silently pretending it fits.
        print(f"[warn] --max-ram-gb {max_ram_gb} is below the {persistent / (1 << 30):.1f} GB "
              f"this tile needs before any blocking. Raise it, or expect swapping.")
        return rows

    # If block_h <= PERCENTILE_BLOCK_ROWS the sort copy is the same height as
    # the stack, so the cost is 2 rows' worth per row. Above that the sort copy
    # is capped at PERCENTILE_BLOCK_ROWS and stops growing.
    if budget / (2 * per_row) <= PERCENTILE_BLOCK_ROWS:
        max_rows = budget / (2 * per_row)
    else:
        max_rows = budget / per_row - PERCENTILE_BLOCK_ROWS

    max_rows = max(1, int(max_rows))
    return max(1, math.ceil(rows / max_rows))


def peak_ram_bytes(n_granules: int, rows: int, cols: int, block_h: int) -> int:
    """What choose_row_blocks' answer will actually cost. Used by its tests."""
    f32 = 4
    sort_h = min(block_h, PERCENTILE_BLOCK_ROWS)
    return (
        len(CANONICAL_BANDS) * len(STAT_NAMES) * rows * cols * f32
        + n_granules * FMASK_PACKED_BYTES
        + WARP_OVERHEAD_BYTES
        + n_granules * block_h * cols * f32
        + n_granules * sort_h * cols * f32
    )


# ---------------------------------------------------------------------------
# Main compositing routine
# ---------------------------------------------------------------------------
def subsample_granules(granules: list, limit: int) -> list:
    """Evenly thin a granule list in time, for TESTING ONLY.

    This is a blunt instrument: it ignores which MGRS tile each granule came
    from, so it can leave one corner of the square better observed than
    another. That is fine when you just want a composite to look at in twenty
    minutes instead of four hours; it is NOT the production capping strategy
    (which must sample per MGRS tile to keep coverage even).
    """
    if limit <= 0 or len(granules) <= limit:
        return granules
    ordered = sorted(granules, key=lambda g: g.get("datetime") or "")
    idx = np.linspace(0, len(ordered) - 1, limit).round().astype(int)
    return [ordered[i] for i in sorted(set(idx.tolist()))]


def composite_tile_year(tile_id: str, year: int, cache_dir: str, session,
                        max_ram_gb: float = 4.0, download_workers: int = 8,
                        limit_granules: int = 0):
    manifest = load_manifest(tile_id, year)
    granules = manifest["granules"]
    if not granules:
        raise RuntimeError(f"Manifest for {tile_id}/{year} contains no granules")

    if limit_granules:
        n_before = len(granules)
        granules = subsample_granules(granules, limit_granules)
        print(f"[{tile_id} {year}] TEST MODE: using {len(granules)} of {n_before} granules")

    rows, cols = tile_shape(tile_id, NATIVE_RESOLUTION_M)
    xmin, _, _, ymax = tile_bounds(tile_id, NATIVE_RESOLUTION_M)

    print(f"[{tile_id} {year}] {len(granules)} granules, 30m tile = {rows} x {cols}")
    _t0 = time.perf_counter()
    granules = download_granules(granules, cache_dir, session, workers=download_workers)
    TIMER.add("download", time.perf_counter() - _t0)

    n_blocks = choose_row_blocks(len(granules), rows, cols, max_ram_gb)
    block_h = math.ceil(rows / n_blocks)
    if n_blocks > 1:
        est = peak_ram_bytes(len(granules), rows, cols, block_h) / (1 << 30)
        print(f"[{tile_id} {year}] processing in {n_blocks} row blocks "
              f"of {block_h} rows; estimated peak RAM {est:.1f} GB "
              f"(budget {max_ram_gb} GB)")

    # Output accumulators at 30m.
    stats_30m = {band: np.full((len(STAT_NAMES), rows, cols), np.nan, dtype=np.float32)
                 for band in CANONICAL_BANDS}
    n_obs_30m = np.zeros((rows, cols), dtype=np.int16)

    # Decode each granule's Fmask once, not once per band.
    mask_cache = MaskCache()

    for band in CANONICAL_BANDS:
        usable = [g for g in granules if band in g["assets"] and "FMASK" in g["assets"]]
        if not usable:
            print(f"[{tile_id} {year}] [warn] no granules carry band {band}; leaving as nodata")
            continue

        for b in range(n_blocks):
            r0 = b * block_h
            r1 = min(rows, r0 + block_h)
            if r1 <= r0:
                continue
            dst_transform = from_origin(
                xmin, ymax - r0 * NATIVE_RESOLUTION_M,
                NATIVE_RESOLUTION_M, NATIVE_RESOLUTION_M,
            )
            dst_shape = (r1 - r0, cols)

            stack = np.empty((len(usable), *dst_shape), dtype=np.float32)
            n_skipped = 0
            for t, g in enumerate(usable):
                valid, profile = mask_cache.get(g["granule_id"], g["assets"]["FMASK"])
                full_transform, src_crs = profile

                # Skip granules whose footprint cannot reach this block: the
                # warp would produce nothing but NaN, so the file need not be
                # opened at all. Exact, unlike cropping the read itself.
                if source_window(full_transform, src_crs, valid.shape,
                                 dst_transform, dst_shape) is None:
                    stack[t] = np.nan
                    n_skipped += 1
                    del valid
                    continue

                arr, src_t, src_crs = read_masked_reflectance(g["assets"][band], valid)
                stack[t] = warp_to_block(arr, src_t, src_crs, dst_transform, dst_shape)
                del arr, valid
            TIMER.count("reads skipped (no overlap)", n_skipped)
            TIMER.count("full reads", len(usable) - n_skipped)

            pct, counts = percentile_stats(stack)
            del stack

            stats_30m[band][0:3, r0:r1, :] = pct
            stats_30m[band][3, r0:r1, :] = pct[2] - pct[0]      # AMP = P75 - P25
            np.maximum(n_obs_30m[r0:r1, :], counts, out=n_obs_30m[r0:r1, :])

    mask_cache.clear()

    if not np.any(n_obs_30m >= MIN_VALID_OBS):
        raise RuntimeError(
            f"No pixel in {tile_id}/{year} reached MIN_VALID_OBS={MIN_VALID_OBS} "
            "valid observations. Check the manifest, the season window, and the "
            "Fmask settings before treating this as a data gap."
        )

    return stats_30m, n_obs_30m


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _encode(arr: np.ndarray, scale: int) -> np.ndarray:
    out = np.full(arr.shape, NODATA, dtype=np.int16)
    finite = np.isfinite(arr)
    scaled = np.clip(np.rint(arr[finite] * scale), -32767, 32767)
    out[finite] = scaled.astype(np.int16)
    return out


def stack_layers(stats: dict, n_obs: np.ndarray) -> np.ndarray:
    """Assemble the 25 output layers in exactly CONFIG.OUTPUT_LAYERS order."""
    layers = []
    for band in CANONICAL_BANDS:
        for i in range(len(STAT_NAMES)):
            layers.append(_encode(stats[band][i], OUTPUT_SCALE))
    obs = n_obs.astype(np.int16).copy()
    obs[obs == 0] = NODATA
    layers.append(obs)
    return np.stack(layers, axis=0)


def downsample(stats: dict, n_obs: np.ndarray, tile_id: str):
    """Area-average the 30m statistics onto the 100m master grid.

    Resampling.average with nodata declared is the point here: a 100m cell
    becomes the mean of its VALID 30m cells. Without src_nodata set, a single
    NaN inside the 100m footprint propagates and blanks the whole cell.
    """
    out_rows, out_cols = tile_shape(tile_id, TARGET_RESOLUTION_M)
    xmin30, _, _, ymax30 = tile_bounds(tile_id, NATIVE_RESOLUTION_M)
    xmin, _, _, ymax = tile_bounds(tile_id, TARGET_RESOLUTION_M)
    src_transform = from_origin(xmin30, ymax30, NATIVE_RESOLUTION_M, NATIVE_RESOLUTION_M)
    dst_transform = from_origin(xmin, ymax, TARGET_RESOLUTION_M, TARGET_RESOLUTION_M)

    def _avg(arr2d):
        return warp_to_block(arr2d, src_transform, TARGET_CRS,
                             dst_transform, (out_rows, out_cols),
                             resampling=Resampling.average)

    stats_out = {}
    for band, arr in stats.items():
        stats_out[band] = np.stack([_avg(arr[i]) for i in range(arr.shape[0])], axis=0)

    obs = _avg(np.where(n_obs > 0, n_obs.astype(np.float32), np.nan))
    obs = np.where(np.isfinite(obs), np.rint(obs), 0).astype(np.int16)
    return stats_out, obs


def write_geotiff(path: str, data: np.ndarray, transform, layer_names: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.tif"
    profile = {
        "driver": "GTiff",
        "height": data.shape[1],
        "width": data.shape[2],
        "count": data.shape[0],
        "dtype": "int16",
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": NODATA,
        "compress": "DEFLATE",
        "predictor": 2,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
    }
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data)
        for i, name in enumerate(layer_names, start=1):
            dst.set_band_description(i, name)
        dst.update_tags(
            reflectance_scale_factor=str(1.0 / OUTPUT_SCALE),
            obs_count_band=OBS_COUNT_NAME,
            min_valid_obs=str(MIN_VALID_OBS),
            percentiles=",".join(str(p) for p in PERCENTILES),
        )
    os.replace(tmp, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download + composite one tile x year")
    ap.add_argument("--tile-id", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--keep-30m", action="store_true",
                    help="Also write the 30m tile composite (see README for storage cost)")
    ap.add_argument("--max-ram-gb", type=float, default=4.0,
                    help="Approximate RAM budget for the per-band time stack")
    ap.add_argument("--download-workers", type=int, default=8)
    ap.add_argument("--cache-dir", default=None,
                    help=f"Where to cache downloaded granules. Default: a per-tile-year "
                         f"subdirectory of CONFIG.GRANULE_CACHE_DIR ({GRANULE_CACHE_DIR}), "
                         f"removed when the tile finishes. NOT the system temp dir: one "
                         f"tile-year is ~21 GB and $TMPDIR is on the boot volume.")
    ap.add_argument("--keep-cache", action="store_true",
                    help="Keep the granule cache after the tile finishes. Downloads are "
                         "resumable, so this makes a re-run cost no bandwidth.")
    ap.add_argument("--limit-granules", type=int, default=0,
                    help="TESTING ONLY: use at most N granules, evenly spread in time. "
                         "Produces a valid-looking but under-sampled composite; never "
                         "use for production output.")
    args = ap.parse_args()

    out_100m = os.path.join(TILE_COMPOSITE_DIR, f"{args.tile_id}_{args.year}.tif")
    out_30m = os.path.join(TILE_COMPOSITE_DIR_30M, f"{args.tile_id}_{args.year}.tif")

    done = os.path.exists(out_100m) and (not args.keep_30m or os.path.exists(out_30m))
    if done and not args.overwrite:
        print(f"[skip] {out_100m} already exists")
        sys.exit(0)

    from utils.earthdata_auth import get_download_session, login

    auth = login()
    session = get_download_session(auth)

    _wall0 = time.perf_counter()
    # Default onto the data drive, not $TMPDIR. A per-tile-year subdirectory is
    # still removed on completion (unless --keep-cache), so the steady-state
    # footprint over a 776-tile run is one tile-year, not all of them.
    explicit_cache = args.cache_dir is not None
    cache_dir = args.cache_dir or os.path.join(
        GRANULE_CACHE_DIR, f"{args.tile_id}_{args.year}"
    )
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[{args.tile_id} {args.year}] granule cache: {cache_dir}")
    try:
        stats_30, obs_30 = composite_tile_year(
            args.tile_id, args.year, cache_dir, session,
            max_ram_gb=args.max_ram_gb, download_workers=args.download_workers,
            limit_granules=args.limit_granules,
        )

        if args.keep_30m:
            xmin, _, _, ymax = tile_bounds(args.tile_id, NATIVE_RESOLUTION_M)
            write_geotiff(
                out_30m,
                stack_layers(stats_30, obs_30),
                from_origin(xmin, ymax, NATIVE_RESOLUTION_M, NATIVE_RESOLUTION_M),
                OUTPUT_LAYERS,
            )
            print(f"[ok] wrote {out_30m}")

        stats_100, obs_100 = downsample(stats_30, obs_30, args.tile_id)
        del stats_30, obs_30

        xmin, _, _, ymax = tile_bounds(args.tile_id, TARGET_RESOLUTION_M)
        write_geotiff(
            out_100m,
            stack_layers(stats_100, obs_100),
            from_origin(xmin, ymax, TARGET_RESOLUTION_M, TARGET_RESOLUTION_M),
            OUTPUT_LAYERS,
        )
        print(f"[ok] wrote {out_100m}")
        TIMER.report(time.perf_counter() - _wall0)
        print(f"    warp threads: {WARP_THREADS}")
    finally:
        # An explicitly-given --cache-dir is the user's to manage; the default
        # per-tile-year directory is ours to clean up.
        if not args.keep_cache and not explicit_cache:
            shutil.rmtree(cache_dir, ignore_errors=True)
