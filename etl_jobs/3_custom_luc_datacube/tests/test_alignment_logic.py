"""Unit tests for the alignment checker itself.

A verification tool that cannot detect the problem it exists to detect is worse
than no tool -- it manufactures false confidence. So these tests feed it known
-good and known-broken grids and confirm it says the right thing.
"""
import importlib.util
import os
import sys

import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, HERE)


def _load():
    spec = importlib.util.spec_from_file_location(
        "verify_alignment", os.path.join(HERE, "verify_alignment.py")
    )
    mod = importlib.util.module_from_spec(spec)
    # Register before executing: @dataclass resolves type hints via
    # sys.modules[cls.__module__], which is None for an unregistered module.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


va = _load()
GridSpec = va.GridSpec

X0, Y0 = -2_723_315.2711883797, 2_906_631.245786707


def g100(source="a", xmin=X0, ymax=Y0, width=59925, height=26478, res=100.0):
    return GridSpec(source, res, xmin, ymax, width, height)


def g30(source="b", xmin=X0, ymax=Y0, width=199751, height=88260, res=30.0):
    return GridSpec(source, res, xmin, ymax, width, height)


class TestAcceptsGoodGrids:
    def test_identical_grids_pass(self):
        assert va.compare_same_res([g100("a"), g100("b"), g100("c")], 100) == []

    def test_real_30m_100m_pair_is_consistent(self):
        """The real pair shares an origin and coincides every 300 m.

        Note it does NOT require an integer resolution ratio: 100/30 = 3.33,
        so individual pixels genuinely do not nest. Only tile boundaries need
        to align, and 102,000 m is a multiple of lcm(30, 100) = 300.
        """
        assert va.compare_cross_res(g30(), g100()) == []

    def test_pixel_centres_agree(self):
        s = g100()
        cx, cy = s.pixel_centre(0, 0)
        assert cx == pytest.approx(X0 + 50)
        assert cy == pytest.approx(Y0 - 50)


class TestCatchesRealMisalignment:
    """Each of these is a way the project could silently break."""

    def test_half_pixel_shift_is_caught(self):
        shifted = g100("shifted", xmin=X0 + 50)
        problems = va.compare_same_res([g100(), shifted], 100)
        assert any("ORIGIN MISMATCH" in p for p in problems)
        assert any("0.5000" in p for p in problems), "should report the offset in pixels"

    def test_one_millimetre_shift_is_caught(self):
        """Sub-pixel offsets are the dangerous ones: nothing crashes, every
        model just gets slightly worse."""
        shifted = g100("shifted", xmin=X0 + 0.01)
        problems = va.compare_same_res([g100(), shifted], 100)
        assert any("ORIGIN MISMATCH" in p for p in problems)

    def test_tolerance_does_not_flag_floating_point_noise(self):
        noisy = g100("noisy", xmin=X0 + 1e-9, ymax=Y0 - 1e-9)
        assert va.compare_same_res([g100(), noisy], 100) == []

    def test_wrong_pixel_size_is_caught(self):
        """The failure mode where a tool fits the extent exactly by adjusting
        resolution -- 99.99926 m pixels instead of 100 m."""
        squeezed = g100("squeezed", res=99.99926)
        problems = va.compare_same_res([g100(), squeezed], 100)
        assert any("PIXEL SIZE MISMATCH" in p for p in problems)

    def test_off_by_one_shape_is_caught(self):
        """ceil() vs int() when recomputing from MASTER_EXTENT."""
        ceiled = g100("ceiled", width=59926, height=26479)
        problems = va.compare_same_res([g100(), ceiled], 100)
        assert any("SHAPE MISMATCH" in p for p in problems)

    def test_differently_anchored_resolutions_are_caught(self):
        """The dangerous one: 30m and 100m label cubes anchored 15 m apart.
        Nothing crashes; features and labels just disagree between resolutions.
        """
        offset30 = g30("offset", xmin=X0 + 15)
        problems = va.compare_cross_res(offset30, g100())
        assert any("CROSS-RESOLUTION ORIGIN MISMATCH" in p for p in problems)

    def test_resolution_pair_that_breaks_tile_alignment_is_caught(self):
        """35m and 100m coincide only every 700 m; 102,000 is not a multiple
        of 700, so tile edges would fall mid-pixel."""
        odd = g30("odd", res=35.0)
        problems = va.compare_cross_res(odd, g100())
        assert any("TILE ALIGNMENT" in p for p in problems)

    def test_pixels_are_not_required_to_nest(self):
        """Guard against re-introducing the integer-ratio assumption.

        100/30 is 3.33: a 100m cell spans three-and-a-third 30m cells, so
        pixels do not nest. Step 2 handles the partial overlap with
        area-weighted averaging. Demanding an integer ratio here would reject
        the project's own perfectly valid grid.
        """
        assert va.compare_cross_res(g30(), g100()) == []


class TestSpotCheck:
    def test_spot_check_passes_on_agreeing_grids(self):
        assert va.spot_check({100: [g100("a"), g100("b")]}) == []

    def test_spot_check_catches_a_shift(self):
        problems = va.spot_check({100: [g100("a"), g100("b", xmin=X0 + 100)]})
        assert problems, "a full-pixel shift must be reported by the spot check"

    def test_spot_check_ignores_single_source(self):
        assert va.spot_check({100: [g100("only")]}) == []


class TestLabelCubeGuard:
    """utils.grid.verify_against_label_zarr — the runtime guard in Step 3.

    This is the check that fires when CONFIG.MASTER_GRID and the real label
    cube disagree. It is exercised here rather than in test_integration.py,
    because those tests deliberately run on a synthetic grid that does not
    match the real cube, so the guard is switched off there.

    The label zarr is faked by monkeypatching, so no data drive is needed.
    """

    def _grid_mod(self):
        import utils.grid as gm

        return gm

    def _fake_label_cube(self, monkeypatch, gm, spec):
        monkeypatch.setattr(gm.os.path, "exists", lambda p: True)
        monkeypatch.setattr(gm, "_grid_from_label_zarr", lambda res: spec)

    def test_passes_when_grids_agree(self, monkeypatch):
        gm = self._grid_mod()
        good = gm.MasterGrid(res=100.0, xmin=X0, ymax=Y0, width=59925, height=26478)
        self._fake_label_cube(monkeypatch, gm, good)
        gm.verify_against_label_zarr(100, good)          # must not raise

    def test_raises_on_a_shifted_origin(self, monkeypatch):
        gm = self._grid_mod()
        declared = gm.MasterGrid(res=100.0, xmin=X0, ymax=Y0, width=59925, height=26478)
        cube = gm.MasterGrid(res=100.0, xmin=X0 + 50, ymax=Y0, width=59925, height=26478)
        self._fake_label_cube(monkeypatch, gm, cube)
        with pytest.raises(ValueError, match="GRID MISMATCH"):
            gm.verify_against_label_zarr(100, declared)

    def test_raises_on_a_different_shape(self, monkeypatch):
        gm = self._grid_mod()
        declared = gm.MasterGrid(res=100.0, xmin=X0, ymax=Y0, width=59925, height=26478)
        cube = gm.MasterGrid(res=100.0, xmin=X0, ymax=Y0, width=59926, height=26478)
        self._fake_label_cube(monkeypatch, gm, cube)
        with pytest.raises(ValueError, match="GRID MISMATCH"):
            gm.verify_against_label_zarr(100, declared)

    def test_raises_on_a_different_pixel_size(self, monkeypatch):
        gm = self._grid_mod()
        declared = gm.MasterGrid(res=100.0, xmin=X0, ymax=Y0, width=59925, height=26478)
        cube = gm.MasterGrid(res=99.99926, xmin=X0, ymax=Y0, width=59925, height=26478)
        self._fake_label_cube(monkeypatch, gm, cube)
        with pytest.raises(ValueError, match="GRID MISMATCH"):
            gm.verify_against_label_zarr(100, declared)

    def test_error_names_both_sides_and_the_offset(self, monkeypatch):
        """The message has to be actionable: which two things disagree, and by
        how much, in metres AND pixels."""
        gm = self._grid_mod()
        declared = gm.MasterGrid(res=100.0, xmin=X0, ymax=Y0, width=59925, height=26478)
        cube = gm.MasterGrid(res=100.0, xmin=X0 + 250, ymax=Y0, width=59925, height=26478)
        self._fake_label_cube(monkeypatch, gm, cube)
        with pytest.raises(ValueError) as exc:
            gm.verify_against_label_zarr(100, declared)
        msg = str(exc.value)
        assert "CONFIG.MASTER_GRID" in msg
        assert "Zarr" in msg
        assert "250.000000" in msg          # the offset in metres
        assert "2.5000" in msg              # the same offset in pixels

    def test_silently_skips_when_the_cube_is_absent(self, monkeypatch):
        """No drive mounted is not an error -- it just means no check."""
        gm = self._grid_mod()
        monkeypatch.setattr(gm.os.path, "exists", lambda p: False)
        declared = gm.MasterGrid(res=100.0, xmin=X0, ymax=Y0, width=59925, height=26478)
        gm.verify_against_label_zarr(100, declared)      # must not raise


class TestGridSpecGeometry:
    def test_bounds_derive_correctly(self):
        s = g100()
        assert s.xmax == pytest.approx(X0 + 59925 * 100)
        assert s.ymin == pytest.approx(Y0 - 26478 * 100)

    def test_30m_and_100m_bottom_edges_coincide(self):
        """88260 * 30 == 26478 * 100; the real grids share a bottom edge."""
        assert g30().ymin == pytest.approx(g100().ymin, abs=1e-6)
