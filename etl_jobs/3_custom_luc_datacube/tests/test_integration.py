"""End-to-end integration test on synthetic data.

Exercises the parts that unit tests cannot: that a granule in a *different*
CRS lands on the right master-grid pixels, that cloud masking happens before
resampling, that 30m nests exactly inside 100m, and that a tile written into
a Zarr region comes back out at the right coordinates.

No network, no credentials, no data drive: a fake master grid is injected
into utils.grid's cache and synthetic granules are written to a tmpdir.

Run:  python -m pytest tests/ -q
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

from rasterio.transform import from_origin  # noqa: E402

# zarr/dask are only needed for the Step 3 round-trip; keep the rest of this
# module runnable without them so the masking and reprojection tests -- the
# ones guarding the actual correctness bugs -- always execute.
_HAS_ZARR = all(
    importlib.util.find_spec(m) is not None for m in ("zarr", "dask", "xarray", "numcodecs")
)
requires_zarr = pytest.mark.skipif(not _HAS_ZARR, reason="zarr/dask/numcodecs not installed")

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, HERE)

import utils.grid as grid_mod  # noqa: E402
from CONFIG import (  # noqa: E402
    CANONICAL_BANDS,
    HLS_SCALE_FACTOR,
    MIN_VALID_OBS,
    NODATA,
    OUTPUT_LAYERS,
    OUTPUT_SCALE,
    TARGET_CRS,
    TILE_SIZE_PX_100M,
)

# A small synthetic master grid: 3 x 2 tiles with partial edges, so the
# edge-clipping logic is exercised rather than assumed.
GRID_XMIN, GRID_YMAX = -2_000_000.0, 2_000_000.0
W100, H100 = 2550, 2040          # -> 3 cols x 2 rows of 1020px tiles


def _load_step2():
    spec = importlib.util.spec_from_file_location(
        "step2_int", os.path.join(HERE, "02_process_tile_composite.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


step2 = _load_step2()


def load_step3(name: str, zarr_path: str):
    """Load 03_compile_zarr.py for a test, pointed at a temporary store.

    The label-cube verification in init_store is neutralised here on purpose.
    These tests deliberately run on a SYNTHETIC 2550x2040 grid so they need no
    data drive; that grid legitimately does not match canada_lulc_100m_v4.zarr,
    and on a machine where the real cube is mounted the guard would (correctly)
    refuse to build the test store.

    The guard's own behaviour is covered separately, by
    tests/test_alignment_logic.py::TestLabelCubeGuard -- so disabling it here
    removes an irrelevant obstacle rather than a real check.
    """
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(HERE, "03_compile_zarr.py")
    )
    step3 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = step3
    spec.loader.exec_module(step3)
    step3.ZARR_PATH = zarr_path
    step3.verify_against_label_zarr = lambda *a, **k: None
    return step3


@pytest.fixture(autouse=True)
def fake_master_grid():
    """Inject a synthetic master grid so no data drive is needed."""
    saved = dict(grid_mod._CACHE)
    grid_mod._CACHE[100] = grid_mod.MasterGrid(
        res=100.0, xmin=GRID_XMIN, ymax=GRID_YMAX, width=W100, height=H100
    )
    grid_mod._CACHE[30] = grid_mod.MasterGrid(
        res=30.0, xmin=GRID_XMIN, ymax=GRID_YMAX,
        width=W100 * 10 // 3, height=H100 * 10 // 3,
    )
    yield
    grid_mod._CACHE.clear()
    grid_mod._CACHE.update(saved)


# ---------------------------------------------------------------------------
# Tiling geometry
# ---------------------------------------------------------------------------
class TestTilingGeometry:
    def test_lattice_shape(self):
        assert grid_mod.tile_grid_shape() == (2, 3)
        assert len(grid_mod.all_tile_ids()) == 6

    def test_interior_tile_is_full_size(self):
        w = grid_mod.tile_window("R000C000", 100)
        assert (w.width, w.height) == (TILE_SIZE_PX_100M, TILE_SIZE_PX_100M)

    def test_edge_tile_is_clipped_not_overhanging(self):
        w = grid_mod.tile_window("R000C002", 100)
        assert w.col_off == 2040
        assert w.width == W100 - 2040 == 510
        assert w.col_off + w.width == W100

    def test_tiles_tile_the_grid_exactly(self):
        """Every 100m pixel belongs to exactly one tile: no gaps, no overlaps."""
        covered = np.zeros((H100, W100), dtype=np.int8)
        for tid in grid_mod.all_tile_ids():
            w = grid_mod.tile_window(tid, 100)
            covered[w.row_off:w.row_off + w.height,
                    w.col_off:w.col_off + w.width] += 1
        assert (covered == 1).all(), "tiles must partition the grid exactly once"

    def test_30m_tile_nests_exactly_inside_100m_tile(self):
        for tid in grid_mod.all_tile_ids():
            b100 = grid_mod.tile_bounds(tid, 100)
            b30 = grid_mod.tile_bounds(tid, 30)
            # Left/top always coincide; right/bottom may differ only where the
            # grid edge falls between a 30m and a 100m boundary.
            assert b100[0] == pytest.approx(b30[0], abs=1e-6)
            assert b100[3] == pytest.approx(b30[3], abs=1e-6)

    def test_tile_bounds_are_whole_pixels_from_the_origin(self):
        for tid in grid_mod.all_tile_ids():
            for res in (30, 100):
                xmin, ymin, xmax, ymax = grid_mod.tile_bounds(tid, res)
                assert (xmin - GRID_XMIN) % res == pytest.approx(0, abs=1e-6)
                assert (GRID_YMAX - ymax) % res == pytest.approx(0, abs=1e-6)


# ---------------------------------------------------------------------------
# Synthetic granule -> composite
# ---------------------------------------------------------------------------
def write_granule(tmpdir, name, band_value, fmask_value, tile_id,
                  src_crs="EPSG:32613", n=400, res=30.0):
    """Write a fake HLS granule (band + Fmask) in a DIFFERENT CRS to the target,
    covering the given tile, so the reprojection path is genuinely exercised."""
    from rasterio.warp import transform_bounds

    xmin, ymin, xmax, ymax = grid_mod.tile_bounds(tile_id, 30)
    sxmin, symin, sxmax, symax = transform_bounds(TARGET_CRS, src_crs,
                                                  xmin, ymin, xmax, ymax)
    # Pad generously so the granule fully covers the tile after reprojection.
    pad = 0.25 * max(sxmax - sxmin, symax - symin)
    sxmin, symin, sxmax, symax = sxmin - pad, symin - pad, sxmax + pad, symax + pad
    res_x = (sxmax - sxmin) / n
    res_y = (symax - symin) / n
    transform = from_origin(sxmin, symax, res_x, res_y)

    paths = {}
    for label, value, dtype, nodata in (
        ("B04", band_value, "int16", -9999),
        ("Fmask", fmask_value, "uint8", 255),
    ):
        p = os.path.join(tmpdir, f"{name}.{label}.tif")
        arr = np.full((n, n), value, dtype=dtype)
        with rasterio.open(
            p, "w", driver="GTiff", height=n, width=n, count=1,
            dtype=dtype, crs=src_crs, transform=transform, nodata=nodata,
        ) as dst:
            dst.write(arr, 1)
        paths[label] = p
    return paths


class TestOverlapSkipOnly:
    """source_window() is an overlap TEST, not a crop. Both halves matter.

    History, because it is the whole reason these assertions are shaped this
    way: cropping the read to the overlapping window made Step 2 3.2x faster
    and changed 41% of output pixels. GDAL's warper asks for a larger source
    footprint than a bilinear kernel implies, and clamps silently when handed
    less, shifting whole internal chunks. The required margin is geometry-
    dependent -- ~224 source pixels at 52N, more than 512 at 45N -- so no
    constant is safe.

    An earlier version of this class tested "windowed == full read" on
    synthetic granules and PASSED while the real tile differed, because the
    synthetic pixels were coarse enough to hide a sloppy window. That is the
    cautionary part: these tests now pin the behaviour that survived, and
    explicitly assert that cropping has NOT crept back in.
    """

    def test_overlapping_granule_yields_the_whole_file(self, tmp_path):
        """Must return the full extent, so reproject() sees the same array."""
        paths = write_granule(str(tmp_path), "ov", 1234, 0, "R000C000")
        valid, (full_transform, src_crs) = step2.read_valid_mask(paths["Fmask"])

        xmin, _, _, ymax = grid_mod.tile_bounds("R000C000", 30)
        win = step2.source_window(
            full_transform, src_crs, valid.shape,
            from_origin(xmin, ymax, 30.0, 30.0),
            (200, grid_mod.tile_shape("R000C000", 30)[1]),
        )
        assert win is not None
        assert (int(win.row_off), int(win.col_off)) == (0, 0)
        assert (int(win.height), int(win.width)) == valid.shape, (
            "source_window must return the FULL granule for an overlapping "
            "block. Returning a crop reintroduces the resampling bug."
        )

    def test_non_overlapping_granule_returns_none(self, tmp_path):
        """The one exact saving: a granule that misses the block is skippable."""
        paths = write_granule(str(tmp_path), "far", 1234, 0, "R000C000")
        valid, (full_transform, src_crs) = step2.read_valid_mask(paths["Fmask"])

        far = step2.source_window(
            full_transform, src_crs, valid.shape,
            from_origin(GRID_XMIN + 2_000_000.0, GRID_YMAX - 1_500_000.0, 30.0, 30.0),
            (200, 200),
        )
        assert far is None

    def test_read_masked_reflectance_takes_no_window_argument(self):
        """Guard against the crop being reintroduced by signature.

        A future 'optimisation' that adds window= here would silently change
        every composite in the country by ~0.0005 reflectance, with N_OBS
        unchanged so nothing would look wrong.
        """
        import inspect
        params = inspect.signature(step2.read_masked_reflectance).parameters
        assert "window" not in params, (
            "read_masked_reflectance grew a window= parameter. Cropping the "
            "source read changes reproject() output -- see the note above "
            "source_window() in 02_process_tile_composite.py."
        )

    def test_skipping_is_only_for_genuinely_disjoint_granules(self, tmp_path):
        """A granule covering the block must never be skipped."""
        paths = write_granule(str(tmp_path), "cov", 1234, 0, "R000C000")
        valid, (full_transform, src_crs) = step2.read_valid_mask(paths["Fmask"])
        xmin, _, _, ymax = grid_mod.tile_bounds("R000C000", 30)
        rows_total, cols = grid_mod.tile_shape("R000C000", 30)
        for row0 in (0, rows_total // 3, 2 * rows_total // 3):
            win = step2.source_window(
                full_transform, src_crs, valid.shape,
                from_origin(xmin, ymax - row0 * 30.0, 30.0, 30.0),
                (min(200, rows_total - row0), cols),
            )
            assert win is not None, f"block at row {row0} is covered but was skipped"


class TestMaskBeforeResample:
    def test_cloudy_granule_contributes_nothing(self, tmp_path):
        """A fully cloudy granule must produce zero valid observations.

        This is the regression guard for the ordering bug: if the mask were
        applied after reprojection, or decoded from a float array, cloud
        radiance would survive here.
        """
        CLOUD = 0b00000010
        paths = write_granule(str(tmp_path), "cloudy", 5000, CLOUD, "R000C000")
        valid, _ = step2.read_valid_mask(paths["Fmask"])
        assert not valid.any()

        arr, src_t, src_crs = step2.read_masked_reflectance(paths["B04"], valid)
        assert np.isnan(arr).all(), "every cloudy pixel must be NaN before warping"

    def test_clear_granule_survives_reprojection_with_correct_scaling(self, tmp_path):
        CLEAR = 0
        paths = write_granule(str(tmp_path), "clear", 1234, CLEAR, "R000C000")
        valid, _ = step2.read_valid_mask(paths["Fmask"])
        assert valid.all()

        arr, src_t, src_crs = step2.read_masked_reflectance(paths["B04"], valid)
        np.testing.assert_allclose(arr, 1234 * HLS_SCALE_FACTOR, rtol=1e-5)

        xmin, _, _, ymax = grid_mod.tile_bounds("R000C000", 30)
        dst = step2.warp_to_block(
            arr, src_t, src_crs, from_origin(xmin, ymax, 30, 30), (64, 64)
        )
        assert np.isfinite(dst).all(), "reprojected block should be fully covered"
        np.testing.assert_allclose(dst, 1234 * HLS_SCALE_FACTOR, rtol=1e-3)

    def test_fill_value_is_not_treated_as_reflectance(self, tmp_path):
        paths = write_granule(str(tmp_path), "fill", -9999, 0, "R000C000")
        valid, _ = step2.read_valid_mask(paths["Fmask"])
        arr, _, _ = step2.read_masked_reflectance(paths["B04"], valid)
        assert np.isnan(arr).all(), "-9999 fill must become NaN, not -0.9999"

    def test_mismatched_fmask_shape_is_rejected(self, tmp_path):
        paths = write_granule(str(tmp_path), "g", 1000, 0, "R000C000", n=100)
        valid = np.ones((50, 50), dtype=bool)
        with pytest.raises(ValueError, match="misaligned"):
            step2.read_masked_reflectance(paths["B04"], valid)


# ---------------------------------------------------------------------------
# Downsampling
# ---------------------------------------------------------------------------
class TestDownsample:
    def test_average_ignores_nodata_instead_of_poisoning_the_cell(self):
        """Regression: without src_nodata declared, one NaN 30m cell blanks the
        whole 100m cell. A partly-cloudy 100m pixel should be the mean of its
        valid 30m cells, not NaN."""
        tid = "R000C000"
        rows, cols = grid_mod.tile_shape(tid, 30)
        stats = {b: np.full((4, rows, cols), 0.25, dtype=np.float32)
                 for b in CANONICAL_BANDS}
        # Punch scattered holes: ~1 in 7 of the 30m cells is masked.
        holes = np.zeros((rows, cols), dtype=bool)
        holes[::7, ::7] = True
        for b in CANONICAL_BANDS:
            stats[b][:, holes] = np.nan
        n_obs = np.where(holes, 0, 12).astype(np.int16)

        out_stats, out_obs = step2.downsample(stats, n_obs, tid)
        arr = out_stats[CANONICAL_BANDS[0]][0]
        assert np.isfinite(arr).mean() > 0.99, "holes must not blank whole 100m cells"
        np.testing.assert_allclose(arr[np.isfinite(arr)], 0.25, rtol=1e-3)
        assert out_obs.shape == grid_mod.tile_shape(tid, 100)

    def test_output_shape_matches_the_100m_tile_window(self):
        tid = "R001C002"          # corner tile: clipped in both directions
        rows, cols = grid_mod.tile_shape(tid, 30)
        stats = {b: np.full((4, rows, cols), 0.1, dtype=np.float32)
                 for b in CANONICAL_BANDS}
        n_obs = np.full((rows, cols), 5, dtype=np.int16)
        out_stats, out_obs = step2.downsample(stats, n_obs, tid)
        assert out_stats[CANONICAL_BANDS[0]].shape[1:] == grid_mod.tile_shape(tid, 100)
        assert out_obs.shape == grid_mod.tile_shape(tid, 100)


# ---------------------------------------------------------------------------
# GeoTIFF -> Zarr region round trip
# ---------------------------------------------------------------------------
def _make_tile_tif(path, tid, value):
    rows, cols = grid_mod.tile_shape(tid, 100)
    xmin, _, _, ymax = grid_mod.tile_bounds(tid, 100)
    data = np.stack([
        np.full((rows, cols), value + i, dtype=np.int16)
        for i in range(len(OUTPUT_LAYERS))
    ])
    step2.write_geotiff(path, data, from_origin(xmin, ymax, 100, 100), OUTPUT_LAYERS)
    return data


@requires_zarr
class TestZarrRoundTrip:
    def test_tile_lands_on_the_right_national_pixels(self, tmp_path):
        import xarray as xr

        zarr_path = str(tmp_path / "cube.zarr")
        step3 = load_step3("step3_int", zarr_path)

        years = [2020, 2021]
        step3.init_store(years)

        tid = "R001C002"
        tif = str(tmp_path / f"{tid}_2021.tif")
        written = _make_tile_tif(tif, tid, 100)
        step3.write_tile(years, tid, 2021, tif)

        w = grid_mod.tile_window(tid, 100)
        r0, c0 = int(w.row_off), int(w.col_off)
        first = OUTPUT_LAYERS[0]

        # Read RAW: mask_and_scale=False disables CF decoding, so we see exactly
        # the int16 bytes on disk rather than xarray's decoded view of them.
        raw = xr.open_zarr(zarr_path, consolidated=True, mask_and_scale=False)
        block = raw[first].isel(
            time=1, y=slice(r0, r0 + w.height), x=slice(c0, c0 + w.width)
        ).values
        assert block.dtype == np.int16, "the cube must be stored as int16"
        np.testing.assert_array_equal(block, written[0])

        # The untouched year and a neighbouring tile must still hold the sentinel.
        assert (raw[first].isel(time=0, y=slice(r0, r0 + 5), x=slice(c0, c0 + 5)).values
                == NODATA).all()
        assert (raw[first].isel(time=1, y=slice(0, 5), x=slice(0, 5)).values
                == NODATA).all()

    def test_default_read_decodes_nodata_to_nan(self, tmp_path):
        """Document the read-side contract, which surprises people.

        Because the store declares _FillValue = -9999, a default xarray read
        performs CF decoding: the sentinel becomes NaN and the array is
        promoted to float32. You will NOT see -9999 unless you ask for a raw
        read. Both views are correct; know which one you are looking at.
        """
        import xarray as xr

        step3 = load_step3("step3_nan", str(tmp_path / "cube.zarr"))
        step3.init_store([2020])

        first = OUTPUT_LAYERS[0]

        decoded = xr.open_zarr(step3.ZARR_PATH, consolidated=True)[first]
        assert decoded.dtype == np.float32, "CF decoding promotes int16 to float32"
        assert np.isnan(decoded.isel(time=0, y=slice(0, 4), x=slice(0, 4)).values).all()

        raw = xr.open_zarr(step3.ZARR_PATH, consolidated=True,
                           mask_and_scale=False)[first]
        assert raw.dtype == np.int16
        assert (raw.isel(time=0, y=slice(0, 4), x=slice(0, 4)).values == NODATA).all()

    def test_repeat_write_is_idempotent(self, tmp_path):
        import xarray as xr

        step3 = load_step3("step3_idem", str(tmp_path / "cube.zarr"))

        years = [2020]
        step3.init_store(years)
        tid = "R000C000"
        tif = str(tmp_path / f"{tid}_2020.tif")
        _make_tile_tif(tif, tid, 42)

        def read_raw():
            return xr.open_zarr(step3.ZARR_PATH, consolidated=True,
                                mask_and_scale=False)[OUTPUT_LAYERS[0]].values

        step3.write_tile(years, tid, 2020, tif)
        a = read_raw().copy()
        step3.write_tile(years, tid, 2020, tif)
        b = read_raw()

        np.testing.assert_array_equal(a, b)
        assert xr.open_zarr(step3.ZARR_PATH).sizes["time"] == 1, \
            "re-running must not append a duplicate time step"

    def test_misregistered_tile_is_refused(self, tmp_path):
        step3 = load_step3("step3_bad", str(tmp_path / "cube.zarr"))
        step3.init_store([2020])

        tid = "R000C000"
        rows, cols = grid_mod.tile_shape(tid, 100)
        xmin, _, _, ymax = grid_mod.tile_bounds(tid, 100)
        data = np.zeros((len(OUTPUT_LAYERS), rows, cols), dtype=np.int16)
        bad = str(tmp_path / f"{tid}_2020.tif")
        # Shift the origin by half a pixel -- exactly the kind of silent
        # misregistration the check exists to catch.
        step2.write_geotiff(bad, data, from_origin(xmin + 50, ymax, 100, 100), OUTPUT_LAYERS)

        with pytest.raises(ValueError, match="does not match its"):
            step3.write_tile([2020], tid, 2020, bad)


class TestGeoTiffMetadata:
    def test_band_descriptions_survive_the_geotiff(self, tmp_path):
        tid = "R000C000"
        tif = str(tmp_path / "t.tif")
        _make_tile_tif(tif, tid, 7)
        with rasterio.open(tif) as src:
            assert list(src.descriptions) == OUTPUT_LAYERS
            assert src.nodata == NODATA
            assert src.tags()["reflectance_scale_factor"] == str(1.0 / OUTPUT_SCALE)
            assert src.tags()["min_valid_obs"] == str(MIN_VALID_OBS)
