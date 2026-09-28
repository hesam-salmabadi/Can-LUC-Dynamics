"""Unit tests for percentile compositing, encoding and grid/tile arithmetic.

These use synthetic arrays only -- no network, no Earthdata credentials, no
data drive. Run:  python -m pytest tests/ -q
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, HERE)


def _load_step2():
    """Import 02_process_tile_composite.py (module name starts with a digit)."""
    spec = importlib.util.spec_from_file_location(
        "step2", os.path.join(HERE, "02_process_tile_composite.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


step2 = pytest.importorskip("rasterio") and _load_step2()

from CONFIG import (  # noqa: E402
    CANONICAL_BANDS,
    MIN_VALID_OBS,
    NODATA,
    OBS_COUNT_NAME,
    OUTPUT_LAYERS,
    OUTPUT_SCALE,
    PERCENTILES,
    STAT_NAMES,
    TILE_SIZE_M,
    TILE_SIZE_PX_100M,
    TILE_SIZE_PX_30M,
)


class TestPercentileStats:
    def test_matches_numpy_on_clean_data(self):
        rng = np.random.default_rng(0)
        stack = rng.random((20, 8, 8)).astype(np.float32)
        stats, n_obs = step2.percentile_stats(stack, block_rows=3)
        expected = np.nanpercentile(stack, PERCENTILES, axis=0)
        np.testing.assert_allclose(stats, expected, rtol=1e-5)
        assert (n_obs == 20).all()

    def test_ignores_nan_observations(self):
        stack = np.full((10, 4, 4), np.nan, dtype=np.float32)
        stack[:5] = 0.2
        stats, n_obs = step2.percentile_stats(stack)
        assert (n_obs == 5).all()
        np.testing.assert_allclose(stats, 0.2, rtol=1e-6)

    def test_row_blocking_does_not_change_the_answer(self):
        rng = np.random.default_rng(7)
        stack = rng.random((15, 17, 5)).astype(np.float32)
        stack[rng.random(stack.shape) < 0.3] = np.nan
        a, na = step2.percentile_stats(stack, block_rows=17)
        b, nb = step2.percentile_stats(stack, block_rows=4)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_allclose(np.nan_to_num(a), np.nan_to_num(b), rtol=1e-6)
        np.testing.assert_array_equal(na, nb)

    def test_pixels_below_min_obs_become_nan(self):
        n = MIN_VALID_OBS - 1
        stack = np.full((10, 2, 2), np.nan, dtype=np.float32)
        stack[:n, 0, 0] = 0.5              # too few observations
        stack[:, 1, 1] = 0.5               # plenty
        stats, n_obs = step2.percentile_stats(stack)
        assert n_obs[0, 0] == n
        assert np.isnan(stats[:, 0, 0]).all(), "under-observed pixel must be nodata"
        assert np.isfinite(stats[:, 1, 1]).all()

    def test_all_nan_pixel_is_nan_not_zero(self):
        stack = np.full((6, 3, 3), np.nan, dtype=np.float32)
        stats, n_obs = step2.percentile_stats(stack)
        assert np.isnan(stats).all()
        assert (n_obs == 0).all()

    def test_amplitude_is_p75_minus_p25(self):
        rng = np.random.default_rng(3)
        stack = rng.random((12, 6, 6)).astype(np.float32)
        stats, _ = step2.percentile_stats(stack)
        amp = stats[2] - stats[0]
        assert (amp >= -1e-6).all(), "P75 - P25 must be non-negative"


class TestEncoding:
    def test_roundtrip_within_half_a_count(self):
        vals = np.array([0.0, 0.0432, 0.5, 1.0, -0.05], dtype=np.float32)
        enc = step2._encode(vals, OUTPUT_SCALE)
        back = enc.astype(np.float32) / OUTPUT_SCALE
        np.testing.assert_allclose(back, vals, atol=0.5 / OUTPUT_SCALE)

    def test_nan_becomes_nodata(self):
        vals = np.array([np.nan, 0.3], dtype=np.float32)
        enc = step2._encode(vals, OUTPUT_SCALE)
        assert enc[0] == NODATA
        assert enc[1] != NODATA

    def test_extremes_clip_inside_int16(self):
        vals = np.array([-100.0, 100.0], dtype=np.float32)
        enc = step2._encode(vals, OUTPUT_SCALE)
        assert enc.dtype == np.int16
        assert enc.min() >= -32767 and enc.max() <= 32767

    def test_nodata_sentinel_is_not_a_reachable_reflectance(self):
        # -9999 / 10000 = -0.9999, far outside the clip range, so a real
        # measurement can never collide with the nodata sentinel.
        lo, hi = step2.REFLECTANCE_CLIP
        assert not (lo <= NODATA / OUTPUT_SCALE <= hi)


class TestLayerOrdering:
    def test_layer_count_and_order(self):
        assert len(OUTPUT_LAYERS) == len(CANONICAL_BANDS) * len(STAT_NAMES) + 1
        assert OUTPUT_LAYERS[0] == f"{CANONICAL_BANDS[0]}_{STAT_NAMES[0]}"
        assert OUTPUT_LAYERS[-1] == OBS_COUNT_NAME
        assert len(set(OUTPUT_LAYERS)) == len(OUTPUT_LAYERS), "layer names must be unique"

    def test_stack_layers_matches_declared_order(self):
        rows, cols = 4, 5
        stats = {
            band: np.stack([
                np.full((rows, cols), (bi * 10 + si) / 100.0, dtype=np.float32)
                for si in range(len(STAT_NAMES))
            ])
            for bi, band in enumerate(CANONICAL_BANDS)
        }
        n_obs = np.full((rows, cols), 7, dtype=np.int16)
        out = step2.stack_layers(stats, n_obs)

        assert out.shape == (len(OUTPUT_LAYERS), rows, cols)
        assert out.dtype == np.int16
        for i, name in enumerate(OUTPUT_LAYERS[:-1]):
            band, stat = name.rsplit("_", 1)
            bi, si = CANONICAL_BANDS.index(band), STAT_NAMES.index(stat)
            assert out[i, 0, 0] == round((bi * 10 + si) / 100.0 * OUTPUT_SCALE), name
        assert out[-1, 0, 0] == 7

    def test_zero_observations_encoded_as_nodata(self):
        rows, cols = 2, 2
        stats = {b: np.full((len(STAT_NAMES), rows, cols), np.nan, dtype=np.float32)
                 for b in CANONICAL_BANDS}
        n_obs = np.zeros((rows, cols), dtype=np.int16)
        out = step2.stack_layers(stats, n_obs)
        assert (out[-1] == NODATA).all()


class TestRamBudget:
    """The budget must bound the allocations that ACTUALLY happen.

    The original version of this class asserted against the same wrong formula
    the code used (int16 x 3, no sort copy, no persistent accumulators), so it
    passed while the real run peaked ~60% over budget and killed a 16 GB
    machine. The tests below measure against peak_ram_bytes(), which enumerates
    every allocation by name, so a future change to any of them breaks a test
    rather than a laptop.
    """

    def test_more_granules_means_more_blocks(self):
        few = step2.choose_row_blocks(10, 3400, 3400, 8.0)
        many = step2.choose_row_blocks(200, 3400, 3400, 8.0)
        assert many >= few >= 1

    @pytest.mark.parametrize("n_g,budget", [
        (120, 4.0), (282, 4.0), (282, 8.0), (282, 16.0), (50, 2.0), (400, 12.0),
    ])
    def test_predicted_peak_stays_within_budget(self, n_g, budget):
        rows = cols = 3400
        n_blocks = step2.choose_row_blocks(n_g, rows, cols, budget)
        block_h = int(np.ceil(rows / n_blocks))
        peak_gb = step2.peak_ram_bytes(n_g, rows, cols, block_h) / (1 << 30)
        assert peak_gb <= budget * 1.02, (
            f"{n_g} granules at a {budget} GB budget -> {n_blocks} blocks of "
            f"{block_h} rows, which needs {peak_gb:.2f} GB"
        )

    def test_the_real_failing_case(self):
        """282 granules on a 3400^2 tile must not be given a 5-block plan.

        This is the exact configuration that ran out of memory: the old formula
        answered 5 blocks of 680 rows, whose true peak is well over 6 GB.
        """
        block_h_old = 680
        peak_old = step2.peak_ram_bytes(282, 3400, 3400, block_h_old) / (1 << 30)
        assert peak_old > 4.0, "the case this test guards is no longer over budget"

        n_blocks = step2.choose_row_blocks(282, 3400, 3400, 4.0)
        assert int(np.ceil(3400 / n_blocks)) < block_h_old

    def test_persistent_allocations_are_counted(self):
        """Budget below the fixed overhead must not silently claim to fit."""
        # stats_30m alone is ~1.03 GiB at 3400^2, so 0.5 GB cannot work.
        n_blocks = step2.choose_row_blocks(282, 3400, 3400, 0.5)
        assert n_blocks == 3400

    def test_zero_granules_is_safe(self):
        assert step2.choose_row_blocks(0, 3400, 3400, 4.0) == 1


class TestMasterGridConstantsAreLocked:
    """Pin CONFIG.MASTER_GRID to the values measured from the label rasters.

    WHY THIS EXISTS, and what it teaches about the limits of the other tests:

    Every property test below (TestRealGridTiling) checks that the tiling is
    self-consistent with whatever grid is declared. Change the declared width
    from 59,925 to 59,926 and they all still pass -- the lattice simply
    re-derives itself around the wrong number and remains internally perfect.

    Internal consistency cannot detect an incorrect premise. The only defences
    against a wrong MASTER_GRID are:
      1. this test, which locks the constants to what was measured; and
      2. verify_alignment.py / 03_compile_zarr.py --init, which compare against
         the actual tif and zarr on disk.

    Measured 2026-07 from:
        /Volumes/.../inputs/categorical/aafc_lulc_2020.tif        (100m)
        /Volumes/.../inputs/categorical_30m/aafc_lulc_2020.tif    (30m)
    and confirmed against canada_lulc_100m_v4.zarr / canada_lulc_30m_v5.zarr,
    all six sources agreeing to 0.000000 m.

    If you rebuild the label cubes and this test fails, that is the system
    working: update these numbers deliberately, and re-run every tile already
    written, because they assume the old grid.
    """

    EXPECTED = {
        100: {"res": 100.0, "xmin": -2_723_315.2711883797,
              "ymax": 2_906_631.2457867070, "width": 59_925, "height": 26_478},
        30: {"res": 30.0, "xmin": -2_723_315.2711883797,
             "ymax": 2_906_631.2457867070, "width": 199_751, "height": 88_260},
    }

    def test_constants_match_what_was_measured(self):
        from CONFIG import MASTER_GRID

        for res, exp in self.EXPECTED.items():
            got = MASTER_GRID[res]
            for key, val in exp.items():
                assert got[key] == pytest.approx(val, abs=1e-9), (
                    f"MASTER_GRID[{res}]['{key}'] is {got[key]}, measured value "
                    f"was {val}. If the label cubes were rebuilt, update both "
                    f"this test and CONFIG deliberately."
                )

    def test_both_resolutions_share_an_origin(self):
        from CONFIG import MASTER_GRID

        a, b = MASTER_GRID[30], MASTER_GRID[100]
        assert a["xmin"] == pytest.approx(b["xmin"], abs=1e-9)
        assert a["ymax"] == pytest.approx(b["ymax"], abs=1e-9)

    def test_the_two_grids_end_at_the_same_bottom_edge(self):
        from CONFIG import MASTER_GRID

        a, b = MASTER_GRID[30], MASTER_GRID[100]
        ymin_30 = a["ymax"] - a["height"] * a["res"]
        ymin_100 = b["ymax"] - b["height"] * b["res"]
        assert ymin_30 == pytest.approx(ymin_100, abs=1e-6)

    def test_declared_extent_is_close_to_the_requested_one(self):
        """Sanity floor: the measured grid should differ from MASTER_EXTENT by
        less than one pixel. A larger gap means these constants describe a
        different grid entirely, not gdalwarp's rounding."""
        from CONFIG import MASTER_EXTENT, MASTER_GRID

        nx0, ny0, nx1, ny1 = MASTER_EXTENT
        for res, d in MASTER_GRID.items():
            assert abs(d["xmin"] - nx0) < d["res"]
            assert abs(d["ymax"] - ny1) < d["res"]
            assert abs((d["xmin"] + d["width"] * d["res"]) - nx1) < d["res"]
            assert abs((d["ymax"] - d["height"] * d["res"]) - ny0) < d["res"]


class TestRealGridTiling:
    """The same tiling checks, run on the REAL CONFIG.MASTER_GRID.

    The synthetic-grid tests in test_integration.py hardcode expected values
    (tile 2 is 510 px wide) because a 3x2 lattice is small enough to verify by
    hand. That approach cannot scale to 59,925 x 26,478 -- computing the
    expected answer would mean using the very formula under test.

    So these check PROPERTIES instead: statements that must hold for any
    correct tiling, whatever its size, and that can be verified without
    re-deriving the answer.

        widths across a row must sum to the grid width
        tile k must end exactly where tile k+1 begins
        the first tile starts at 0, the last ends at the grid edge

    None of those require knowing that the last tile is 765 px wide. They would
    all fail if it were 764 or 766. No drive needed -- CONFIG.MASTER_GRID is
    plain constants.
    """

    def _grid(self, res=100):
        from utils.grid import get_master_grid

        return get_master_grid(res)

    def test_columns_are_contiguous_and_cover_the_grid(self):
        from utils.grid import tile_grid_shape, tile_id, tile_window

        g = self._grid(100)
        n_rows, n_cols = tile_grid_shape()

        edge = 0
        for c in range(n_cols):
            w = tile_window(tile_id(0, c), 100)
            assert w.col_off == edge, (
                f"column {c} starts at {w.col_off}, but column {c - 1} ended at {edge}"
            )
            assert w.width > 0
            edge += w.width
        assert edge == g.width, (
            f"tile columns cover {edge} pixels but the grid is {g.width} wide"
        )

    def test_rows_are_contiguous_and_cover_the_grid(self):
        from utils.grid import tile_grid_shape, tile_id, tile_window

        g = self._grid(100)
        n_rows, n_cols = tile_grid_shape()

        edge = 0
        for r in range(n_rows):
            w = tile_window(tile_id(r, 0), 100)
            assert w.row_off == edge
            assert w.height > 0
            edge += w.height
        assert edge == g.height

    def test_total_tile_area_equals_grid_area(self):
        from utils.grid import all_tile_ids, tile_window

        g = self._grid(100)
        total = sum(int(tile_window(t, 100).width) * int(tile_window(t, 100).height)
                    for t in all_tile_ids())
        assert total == g.width * g.height, (
            f"tiles cover {total:,} pixels, grid has {g.width * g.height:,}"
        )

    def test_only_the_last_row_and_column_are_partial(self):
        from utils.grid import tile_grid_shape, tile_id, tile_window
        from CONFIG import TILE_SIZE_PX_100M

        n_rows, n_cols = tile_grid_shape()
        for r in range(n_rows):
            for c in range(n_cols):
                w = tile_window(tile_id(r, c), 100)
                expect_full_w = c < n_cols - 1
                expect_full_h = r < n_rows - 1
                if expect_full_w:
                    assert w.width == TILE_SIZE_PX_100M, f"{tile_id(r, c)} width"
                if expect_full_h:
                    assert w.height == TILE_SIZE_PX_100M, f"{tile_id(r, c)} height"
                assert w.width <= TILE_SIZE_PX_100M
                assert w.height <= TILE_SIZE_PX_100M

    def test_bounds_and_window_agree(self):
        """tile_bounds (ground metres) and tile_window (pixel indices) are two
        views of the same tile; they must not drift apart."""
        from utils.grid import all_tile_ids, tile_bounds, tile_window

        g = self._grid(100)
        for tid in all_tile_ids():
            w = tile_window(tid, 100)
            xmin, ymin, xmax, ymax = tile_bounds(tid, 100)
            assert xmin == pytest.approx(g.xmin + w.col_off * g.res, abs=1e-6)
            assert ymax == pytest.approx(g.ymax - w.row_off * g.res, abs=1e-6)
            assert xmax - xmin == pytest.approx(w.width * g.res, abs=1e-6)
            assert ymax - ymin == pytest.approx(w.height * g.res, abs=1e-6)

    def test_every_tile_edge_is_a_whole_pixel_at_both_resolutions(self):
        from utils.grid import all_tile_ids, tile_bounds

        for res in (30, 100):
            g = self._grid(res)
            for tid in all_tile_ids():
                xmin, ymin, xmax, ymax = tile_bounds(tid, res)
                for edge, origin in ((xmin, g.xmin), (xmax, g.xmin)):
                    k = (edge - origin) / res
                    assert abs(k - round(k)) < 1e-9, (
                        f"{tid} at {res}m: edge is {k} pixels from the origin, "
                        "not a whole number"
                    )

    def test_all_tile_ids_are_unique_and_round_trip(self):
        from utils.grid import all_tile_ids, parse_tile_id, tile_id

        ids = all_tile_ids()
        assert len(set(ids)) == len(ids)
        for tid in ids:
            r, c = parse_tile_id(tid)
            assert tile_id(r, c) == tid


class TestModuleHygiene:
    """Static checks that need no optional dependencies installed.

    These exist because of a real bug: 03_compile_zarr.py called
    `ds.rio.write_crs(...)` without importing rioxarray. The `.rio` accessor is
    only registered as a side effect of that import, so the module compiled
    fine, passed every unit test, and then failed at runtime with
    "'Dataset' object has no attribute 'rio'". It went unnoticed because the
    tests that would have hit it were being skipped -- zarr was not installed
    in the environment where they ran.
    """

    def _sources(self):
        import glob as _glob

        paths = _glob.glob(os.path.join(HERE, "*.py"))
        paths += _glob.glob(os.path.join(HERE, "utils", "*.py"))
        paths += _glob.glob(os.path.join(HERE, "sandbox", "*.py"))
        out = {}
        for p in paths:
            with open(p) as f:
                out[os.path.relpath(p, HERE)] = f.read()
        return out

    def test_rio_accessor_users_import_rioxarray(self):
        offenders = []
        for name, src in self._sources().items():
            uses_rio = ".rio." in src
            imports = "import rioxarray" in src
            if uses_rio and not imports:
                offenders.append(name)
        assert not offenders, (
            f"these modules use the .rio accessor without importing rioxarray, "
            f"so it will not be registered at runtime: {offenders}"
        )

    def test_no_module_imports_a_missing_stdlib_name(self):
        """Every top-level `import x` / `from x import` name is resolvable, or
        is a known optional third-party dependency."""
        import ast

        optional = {
            "earthaccess", "geopandas", "shapely", "pystac_client", "rioxarray",
            "xarray", "zarr", "numcodecs", "dask", "matplotlib", "requests",
            "rasterio", "numpy", "pyproj", "pytest",
        }
        problems = []
        for name, src in self._sources().items():
            tree = ast.parse(src, filename=name)
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [node.module.split(".")[0]]
                for m in mods:
                    if m in optional or m in ("CONFIG", "utils"):
                        continue
                    try:
                        importlib.util.find_spec(m)
                    except (ImportError, ValueError):
                        problems.append(f"{name}: {m}")
        assert not problems, f"unresolvable imports: {problems}"


class TestTileArithmetic:
    """Tile geometry must nest exactly at both resolutions, or Step 3's
    region writes silently misregister the cube."""

    def test_tile_size_divides_evenly_at_both_resolutions(self):
        assert TILE_SIZE_M % 30 == 0
        assert TILE_SIZE_M % 100 == 0
        assert TILE_SIZE_PX_100M * 100 == TILE_SIZE_M
        assert TILE_SIZE_PX_30M * 30 == TILE_SIZE_M

    def test_tile_size_is_a_multiple_of_the_grid_alignment_period(self):
        """The 30m and 100m grids only coincide every lcm(30,100) = 300 m.

        Individual pixels do NOT nest (100/30 = 3.33). What must hold is that
        the tile size is a whole number of 300 m periods, so a tile boundary
        lands on a real pixel edge at both resolutions.
        """
        assert TILE_SIZE_M % 300 == 0, "tile size must be a multiple of lcm(30, 100)"
        assert TILE_SIZE_PX_30M % (TILE_SIZE_M // 300) == 0

    def test_zarr_chunks_equal_tile_size(self):
        from CONFIG import ZARR_CHUNKS

        assert ZARR_CHUNKS["y"] == TILE_SIZE_PX_100M
        assert ZARR_CHUNKS["x"] == TILE_SIZE_PX_100M

    def test_tile_id_roundtrip(self):
        from utils.grid import parse_tile_id, tile_id

        assert parse_tile_id(tile_id(12, 34)) == (12, 34)
        with pytest.raises(ValueError):
            parse_tile_id("nope")
