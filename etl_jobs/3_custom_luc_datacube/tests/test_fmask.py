"""Unit tests for HLS Fmask bit-decoding.

Run:  python -m pytest tests/ -q      (from etl_jobs/3_custom_luc_datacube/)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.fmask import (  # noqa: E402
    AEROSOL_LEVELS,
    FMASK_FILL_VALUE,
    decode_fmask,
    get_valid_mask,
)


def bits(*positions, aerosol=0):
    v = 0
    for p in positions:
        v |= 1 << p
    return v | (aerosol << 6)


CLEAR = bits()
CLOUD = bits(1)
ADJACENT = bits(2)
SHADOW = bits(3)
SNOW = bits(4)
WATER = bits(5)
CIRRUS = bits(0)


class TestDecode:
    def test_each_bit_maps_to_its_layer(self):
        arr = np.array([[CIRRUS, CLOUD, ADJACENT], [SHADOW, SNOW, WATER]], dtype=np.uint8)
        d = decode_fmask(arr)
        assert d["cirrus"][0, 0] and not d["cloud"][0, 0]
        assert d["cloud"][0, 1]
        assert d["adjacent_cloud"][0, 2]
        assert d["cloud_shadow"][1, 0]
        assert d["snow_ice"][1, 1]
        assert d["water"][1, 2]

    def test_aerosol_bits(self):
        arr = np.array([bits(aerosol=a) for a in range(4)], dtype=np.uint8)
        assert list(decode_fmask(arr)["aerosol_level"]) == [0, 1, 2, 3]

    def test_fill_detected(self):
        arr = np.array([CLEAR, FMASK_FILL_VALUE], dtype=np.uint8)
        assert list(decode_fmask(arr)["fill"]) == [False, True]

    def test_clear_pixel_has_no_flags(self):
        d = decode_fmask(np.array([CLEAR], dtype=np.uint8))
        for key in ("cirrus", "cloud", "adjacent_cloud", "cloud_shadow",
                    "snow_ice", "water", "fill"):
            assert not d[key][0], key


class TestFloatInputRegression:
    """The bug this module was rewritten to prevent.

    Fmask opened with masked=True comes back as float with NaN for nodata.
    The old code did .astype(np.uint8) on that, and NaN -> uint8 yields 0,
    which decodes as a perfectly clear sky. Cloud passed straight through the
    mask, silently.
    """

    def test_nan_is_fill_not_clear(self):
        arr = np.array([[np.nan, float(CLOUD)]], dtype=np.float32)
        d = decode_fmask(arr)
        assert d["fill"][0, 0], "NaN must be treated as fill, not as a clear pixel"
        assert not get_valid_mask(arr)[0, 0]

    def test_integral_floats_decode_identically_to_ints(self):
        vals = [CLEAR, CLOUD, SHADOW, WATER, bits(aerosol=3)]
        as_int = decode_fmask(np.array(vals, dtype=np.uint8))
        as_float = decode_fmask(np.array(vals, dtype=np.float64))
        for key in as_int:
            np.testing.assert_array_equal(as_int[key], as_float[key], err_msg=key)

    def test_reflectance_array_is_rejected(self):
        with pytest.raises(ValueError, match="non-integral"):
            decode_fmask(np.array([0.0432, 0.1187], dtype=np.float32))

    def test_out_of_range_is_rejected(self):
        with pytest.raises(ValueError, match="0-255"):
            decode_fmask(np.array([-9999, 12], dtype=np.int16))

    def test_bool_rejected(self):
        with pytest.raises(ValueError):
            decode_fmask(np.array([True, False]))


class TestValidMask:
    def test_defaults_drop_cloud_family_keep_land_classes(self):
        arr = np.array([CLEAR, CLOUD, ADJACENT, SHADOW, CIRRUS, SNOW, WATER], dtype=np.uint8)
        got = get_valid_mask(arr)
        assert list(got) == [True, False, False, False, False, True, True]

    def test_snow_and_water_can_be_masked(self):
        arr = np.array([SNOW, WATER], dtype=np.uint8)
        assert list(get_valid_mask(arr, mask_snow=True, mask_water=True)) == [False, False]

    def test_aerosol_ceiling_actually_filters(self):
        arr = np.array([bits(aerosol=a) for a in range(4)], dtype=np.uint8)
        assert list(get_valid_mask(arr, max_aerosol="moderate")) == [True, True, True, False]
        assert list(get_valid_mask(arr, max_aerosol="low")) == [True, True, False, False]

    def test_high_aerosol_is_a_noop_by_design(self):
        arr = np.array([bits(aerosol=a) for a in range(4)], dtype=np.uint8)
        assert all(get_valid_mask(arr, max_aerosol="high"))

    def test_default_ceiling_is_not_the_noop(self):
        import inspect

        default = inspect.signature(get_valid_mask).parameters["max_aerosol"].default
        assert default != "high", "default aerosol ceiling must actually filter something"
        assert default in AEROSOL_LEVELS

    def test_bad_aerosol_name_raises(self):
        with pytest.raises(ValueError):
            get_valid_mask(np.array([CLEAR], dtype=np.uint8), max_aerosol="none")

    def test_combined_flags(self):
        cloudy_and_watery = bits(1, 5)
        assert not get_valid_mask(np.array([cloudy_and_watery], dtype=np.uint8))[0]
