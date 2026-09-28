"""Sensor identification and band mapping.

THE BUG THIS EXISTS FOR
-----------------------
CONFIG.HLS_BAND_MAP used to be keyed on the STAC collection ids we send in the
search: "HLSL30.v2.0" / "HLSS30.v2.0". CMR-STAC accepts those as search terms
but reports item.collection_id back as "HLSL30_2.0" / "HLSS30_2.0" -- underscore
instead of dot-v.

Consequence: every band lookup missed, every granule ended up with an empty
asset dict, every one was dropped for "no Fmask", and Step 1 cheerfully wrote
a manifest containing zero granules. A full summer over Saskatoon -- 286 real,
mostly clear granules -- reported as "0 granules" with no error at all.

The strings below are the ones actually observed from CMR-STAC in July 2026.
"""
import os
import sys

import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, HERE)

from CONFIG import CANONICAL_BANDS, HLS_BAND_MAP  # noqa: E402
from utils.hls import SENSORS, band_assets, sensor_of  # noqa: E402

# Verbatim from the catalogue, via sandbox/debug_stac.py
REAL_COLLECTION_IDS = ["HLSS30_2.0", "HLSL30_2.0"]
REAL_GRANULE_IDS = [
    "HLS.S30.T13UDU.2020153T180921.v2.0",
    "HLS.L30.T13UDQ.2020182T175909.v2.0",
]
REAL_ASSET_KEYS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08",
                   "B09", "B10", "B11", "B12", "B8A", "Fmask", "SAA", "SZA",
                   "VAA", "VZA", "browse", "metadata"]


class TestRegressionRealCatalogueStrings:
    def test_the_exact_ids_that_broke_it(self):
        assert sensor_of("HLS.S30.T13UDU.2020153T180921.v2.0", "HLSS30_2.0") == "S30"
        assert sensor_of("HLS.L30.T13UDQ.2020182T175909.v2.0", "HLSL30_2.0") == "L30"

    def test_collection_id_alone_still_works(self):
        """Even with no granule id, the underscore form must resolve."""
        assert sensor_of(None, "HLSS30_2.0") == "S30"
        assert sensor_of(None, "HLSL30_2.0") == "L30"

    def test_the_old_dotted_form_also_works(self):
        """Whichever form the catalogue switches to, both must resolve."""
        assert sensor_of(None, "HLSS30.v2.0") == "S30"
        assert sensor_of(None, "HLSL30.v2.0") == "L30"

    @pytest.mark.parametrize("gid", REAL_GRANULE_IDS)
    def test_real_granules_map_to_a_full_band_set(self, gid):
        sensor = sensor_of(gid, None)
        assets = {k: {"href": f"https://example/{k}.tif"} for k in REAL_ASSET_KEYS}
        got = band_assets(assets, HLS_BAND_MAP, sensor)
        assert "FMASK" in got, "Fmask must always map"
        for band in CANONICAL_BANDS:
            assert band in got, f"{band} missing for {sensor}"

    def test_end_to_end_funnel_keeps_a_real_granule(self):
        """Mirror Step 1's filter chain on a realistic granule."""
        gid, cid = REAL_GRANULE_IDS[0], REAL_COLLECTION_IDS[0]
        sensor = sensor_of(gid, cid)
        assert sensor is not None
        assets = band_assets(
            {k: {"href": f"https://example/{k}.tif"} for k in REAL_ASSET_KEYS},
            HLS_BAND_MAP, sensor)
        assert "FMASK" in assets
        assert any(b in assets for b in HLS_BAND_MAP if b != "FMASK")


class TestSensorOf:
    def test_granule_id_wins_over_collection_id(self):
        """The granule id is the product's own naming; trust it first."""
        assert sensor_of("HLS.L30.T13UDQ.2020182T175909.v2.0", "HLSS30_2.0") == "L30"

    def test_case_insensitive(self):
        assert sensor_of("hls.s30.t13udu.2020153t180921.v2.0", None) == "S30"

    def test_unknown_returns_none_rather_than_guessing(self):
        assert sensor_of("SOMETHING.ELSE.2020", "MOD09GA") is None
        assert sensor_of(None, None) is None
        assert sensor_of("", "") is None

    def test_ambiguous_collection_id_returns_none(self):
        """A string mentioning both must not silently pick one."""
        assert sensor_of(None, "HLS_L30_AND_S30") is None

    def test_does_not_match_a_substring_by_accident(self):
        assert sensor_of("HLS.XS30Y.T13UDU.2020153.v2.0", None) is None


class TestBandMap:
    def test_keyed_by_sensor_not_collection_id(self):
        """Guard against reverting to collection-id keys."""
        for canonical, per_sensor in HLS_BAND_MAP.items():
            assert set(per_sensor) == set(SENSORS), (
                f"{canonical} is keyed on {sorted(per_sensor)}; expected "
                f"{sorted(SENSORS)}. Keying on collection ids is what caused "
                "the silent zero-granule bug."
            )

    def test_nir_differs_between_sensors(self):
        """The whole reason a per-sensor map is needed: Landsat NIR is B05,
        Sentinel-2 NIR is B8A."""
        assert HLS_BAND_MAP["NIR"]["L30"] == "B05"
        assert HLS_BAND_MAP["NIR"]["S30"] == "B8A"

    def test_swir_differs_between_sensors(self):
        assert HLS_BAND_MAP["SWIR1"]["L30"] == "B06"
        assert HLS_BAND_MAP["SWIR1"]["S30"] == "B11"
        assert HLS_BAND_MAP["SWIR2"]["L30"] == "B07"
        assert HLS_BAND_MAP["SWIR2"]["S30"] == "B12"

    def test_every_mapped_band_exists_in_the_real_asset_list(self):
        """Catches a typo like B8a or FMask against the real key list."""
        for canonical, per_sensor in HLS_BAND_MAP.items():
            for sensor, native in per_sensor.items():
                assert native in REAL_ASSET_KEYS, (
                    f"{canonical}/{sensor} maps to {native!r}, which is not "
                    f"among the assets HLS actually publishes"
                )


class TestBandAssets:
    def test_missing_assets_are_skipped_not_faked(self):
        partial = {"B02": {"href": "x"}, "Fmask": {"href": "y"}}
        got = band_assets(partial, HLS_BAND_MAP, "S30")
        assert set(got) == {"BLUE", "FMASK"}

    def test_accepts_objects_with_an_href_attribute(self):
        class Asset:
            def __init__(self, href):
                self.href = href

        got = band_assets({"B04": Asset("http://x")}, HLS_BAND_MAP, "L30")
        assert got["RED"] == "http://x"

    def test_empty_assets_give_empty_result(self):
        assert band_assets({}, HLS_BAND_MAP, "S30") == {}
