import os
import sys
import argparse
import xarray as xr
import numpy as np
import rioxarray
import numcodecs
from dask.diagnostics import ProgressBar

# Adjust imports relative to this script's directory
etl_jobs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if etl_jobs_dir not in sys.path:
    sys.path.insert(0, etl_jobs_dir)

from CONFIG import BASE_DIR, BASE_DIR_30M, ZARR_PATH, ZARR_PATH_30M, TARGET_CRS

# =========================================================
# 1. OPTIMIZED NUMPY INNER FUNCTIONS (LUT = 10x Less Memory)
# =========================================================

# Every code AAFC actually publishes, from the official legend:
# https://agriculture.canada.ca/atlas/data_donnees/landuse/supportdocument_documentdesupport/
#     aafc_landuse_classification_aac_classification_de_utilisation_des_terres.csv
# Re-check with:  python etl_jobs/3_custom_luc_datacube/sandbox/verify_label_codes.py --official
#
# Listing them explicitly (rather than relying on the default) is the point:
# an unlisted code is indistinguishable from a code deliberately sent to Other,
# which is how codes 63-69 and 73-79 sat in "Other" unnoticed. AAFC_CODES lets
# _build_aafc_lut() assert that every published code has been considered.
AAFC_CODES = {
    21, 22, 24, 25, 28, 29,          # settlement / roads
    31,                              # water
    41, 42, 43, 44, 47, 48, 49,      # forest + forest wetland
    51, 52, 55, 56,                  # cropland
    63, 64, 65, 66, 67, 68, 69,      # grassland, by ecozone
    73, 74, 75, 76, 78, 79,          # wetland, by ecozone
    81, 82, 84, 88, 89,              # newly-detected settlement / roads
    91, 92,                          # other land, snow and ice
}


#: Sentinel used only by verification tooling. Building a table with this as the
#: default makes "explicitly sent to Other" distinguishable from "never mapped
#: and silently defaulted" -- the two are identical once both are 8, which is
#: precisely why the missing AAFC codes went unnoticed for so long.
UNMAPPED = np.int16(99)

OTHER = 7
NODATA_CLASS = -9999


# =========================================================
# CLASS 2 IS "FOREST AND SHRUBLAND", NOT "FOREST"
# =========================================================
#
# Renamed 2026-09-23. The membership is unchanged -- shrubland has always been
# mapped here (NRCan 8 and 11, ACI 50, Copernicus 20) -- but the class was
# labelled "Forest", which understated its contents and invited anyone reading
# a forest area to take it as pure forest.
#
# The grouping matters because shrubland has no class of its own in this scheme
# and forest and grassland are both defensible destinations for it. NRCan 8 and
# 11 alone are roughly a tenth of Canada's land pixels, so the choice moves a
# large area between two reported classes with nothing on the ground changing.
# Naming the class for what it holds makes that visible rather than hidden.
#
# DOWNSTREAM: report class 2 as "forest and shrubland". Do not label it as
# forest, and do not compare it against a forest-only reference without
# accounting for the shrubland component.
# =========================================================


def _build_aafc_lut(default=OTHER):
    """AAFC Land Use code -> 7-class scheme.

    Verified against the published legend on 2026-07-28. The previous version
    mapped codes 61, 62 and 71, which AAFC does not publish and which appear in
    no vintage of the rasters (confirmed 2026-09-03 with `np.unique()` on a real
    aafc_lulc_2020.tif -- 61/62/71 are 0 pixels; 63-69/73-79 are the real codes)
    -- those three lines were dead. More seriously it omitted 63-69 (grassland),
    73-79 (wetland) and 85 (new roads), all of which DO occur, so they fell
    through to the Other default and were stored as "Other". Nationally that
    was ~6% of land pixels labelled grassland-as-Other and ~8%
    labelled wetland-as-Other.

    Grassland note: AAFC's grassland codes are ecozone-based (Prairie, Boreal,
    Montane, ...) and carry NO managed/unmanaged distinction. That distinction
    no longer exists in this scheme anyway (classes Managed/Unmanaged grassland
    were merged 2026-09-03, see MERGE NOTE below) -- all AAFC grassland maps
    to 1 (Grassland).
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[[51, 52, 55, 56]] = 0                          # 0: Cropland
    lut[[63, 64, 65, 66, 67, 68, 69]] = 1              # 1: Grassland
    lut[[41, 43, 47, 49]] = 2                          # 2: Forest and shrubland
    lut[31] = 3                                        # 3: Water
    lut[[42, 44, 48,                                   # 4: Wetland (forest wetland
         73, 74, 75, 76, 78, 79]] = 4                  #    + wetland by ecozone)
    lut[[21, 22, 24, 25, 28, 29,                       # 5: Urban
         81, 82, 84, 85, 88, 89]] = 5
    lut[[91, 92]] = OTHER                              # 7: Other land, snow/ice
    #                                                    Deliberate, not defaulted.
    return lut


def _assert_all_aafc_codes_mapped():
    """Every code AAFC publishes must be named explicitly, not defaulted.

    Built with a sentinel default so that "deliberately Other" and "never
    mapped" are distinguishable -- checking `lut[c] == OTHER` cannot tell them
    apart, which is the exact blind spot that hid the missing codes.
    """
    probe = _build_aafc_lut(default=UNMAPPED)
    unhandled = sorted(c for c in AAFC_CODES if probe[c] == UNMAPPED)
    if unhandled:
        raise ValueError(
            f"AAFC codes {unhandled} are published by AAFC but are not mapped. "
            f"Assign each one -- use OTHER explicitly if that is what you mean, "
            f"so the intent is visible in the table."
        )


_assert_all_aafc_codes_mapped()


def _build_nrcan_lut(default=OTHER):
    """NRCan Land Cover of Canada code -> 7-class scheme.

    Codes 13 (polar barren-lichen-moss), 16 (barren lands) and 19 (snow and
    ice) were previously left unmapped and reached Other via the default. The
    destination was right, but it was right by accident, and it is 6.2% of
    Canada's land pixels -- far too large a share to be resting on a default.
    They are now explicit.

    Judgment call, unchanged: codes 8 (temperate/sub-polar shrubland) and 11
    (sub-polar/polar shrubland-lichen-moss) are SHRUBLAND, mapped here to
    Forest. Defensible as woody vegetation, and consistent with ACI 50, but it
    is a choice rather than a fact. Revisit if shrubland ever needs its own
    class -- together they are ~10% of land pixels, so the choice is not minor.
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[15] = 0                                        # 0: Cropland
    lut[[10, 12]] = 1                                  # 1: Grassland
    lut[[1, 2, 5, 6, 8, 11]] = 2                       # 2: Forest and shrubland (8, 11)
    lut[18] = 3                                        # 3: Water
    lut[14] = 4                                        # 4: Wetland
    lut[17] = 5                                        # 5: Urban
    lut[[13, 16, 19]] = OTHER                          # 7: barren / snow+ice
    #                                                    Deliberate, not defaulted.
    return lut


def _build_aci_lut(default=OTHER):
    """AAFC Annual Crop Inventory code -> 7-class scheme.

    Code 10 is CLOUD, not a land cover. It previously reached Other via the
    default, which taught the model that cloud is a terrain type. It now maps
    to NODATA_CLASS so those pixels are excluded from training rather than
    labelled. This is the one behavioural change in this function; revert the
    single line if you would rather keep them as Other.

    Code 30 (exposed land and barren) is genuinely Other and is now explicit.

    Pasture/Forage (122) reclassified 2026-09-03: previously fed a standalone
    Managed grassland class, now merged into 0 (Cropland). ACI's own
    definition of 122 is "periodically cultivated... tame grasses and other
    perennial crops such as alfalfa and clover grown alone or as mixtures for
    hay, pasture or seed" -- a cultivated, harvested crop, not natural
    grassland. Code 110 ("Grassland": native grasses) is the only ACI code
    that still maps to 1 (Grassland).

    NOTE: this table has been diffed against ACI's published legend
    (ISO 19131 Annual Crop Inventory spec, reads/) -- codes 10, 20, 30, 34,
    35, 50, 60, 80, 85, 110, 120-199, 200/210/220/230 all match their
    documented definitions.
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[[120, 121, 122, 130, 131]] = 0                 # 0: Cropland (+ 122 pasture/forage)
    lut[132:200] = 0                                   #    all crop types
    lut[110] = 1                                       # 1: Grassland
    lut[[50, 200, 210, 220, 230]] = 2                  # 2: Forest and shrubland (50)
    lut[20] = 3                                        # 3: Water
    lut[[80, 85]] = 4                                  # 4: Wetland (+peatland)
    lut[34] = 5                                        # 5: Urban
    # ============================================================
    # TODO -- class 6 IS "OTHER". FOLD IT DOWNSTREAM.
    # ============================================================
    # ACI code 35 (Greenhouses) is the ONLY code in ANY of the five products
    # that reaches class 6. Decision taken 2026-09-23: greenhouses belong in
    # Other (7), not in a class of their own -- 4,011 ha nationally in 2021,
    # and no other product can distinguish them, so a dedicated class buys
    # nothing and implies a distinction the data cannot support.
    #
    # The LUT is deliberately NOT changed here yet, because doing so would
    # invalidate both v6 cubes and force a full rebuild. Until that rebuild
    # happens:
    #
    #     TREAT CLASS 6 AS CLASS 7 IN ALL DOWNSTREAM CALCULATIONS.
    #
    # On the next cube rebuild, change the line below to OTHER and delete this
    # block. Anything aggregating by class must fold 6 into 7 until then.
    lut[35] = 6                                        # 6: Greenhouses -> treat as Other
    lut[[30, 60]] = OTHER                              # 7: exposed/barren, burnt area
    #   60 is "Forest Fire / Burnt Area -- land that has experienced fire this
    #   season" (ACI spec p.27). A fresh burn is spectrally bare, and code 30
    #   already folds in "burned areas", so Other is the consistent home. Note
    #   this differs on purpose from AAFC 49, "Forest regenerating after fire
    #   (<20 years)", which is green again and maps to Forest.
    lut[10] = NODATA_CLASS                             #    cloud -> not observed
    return lut


COPERNICUS_CODES = {
    0,                                        # no input data
    111, 112, 113, 114, 115, 116,             # closed forest, all types
    121, 122, 123, 124, 125, 126,             # open forest, all types
    20,                                       # shrubs
    30,                                       # herbaceous vegetation (grassland)
    90,                                       # herbaceous wetland
    100,                                      # moss and lichen
    60,                                       # bare / sparse vegetation
    40,                                       # cropland (temporary crops + harvest/
                                              # bare-soil cycle -- NOT pasture, see 30)
    50,                                       # urban / built-up
    70,                                       # snow and ice
    80,                                       # permanent water bodies
    200,                                      # open sea
}


def _build_copernicus_lut(default=OTHER):
    """Copernicus CGLS-LC100 (100m) discrete code -> 7-class scheme.

    Verified against CGLOPS1_PUM_LC100m-V3_I3.4.pdf, Table 4 (full 23-class
    legend). Code 40 ("Cultivated and managed vegetation/agriculture") is
    CGLS's own class name, but per their definition it means temporary
    crops with a harvest + bare-soil cycle -- annual/perennial cropland,
    NOT grazing land. Pasture is permanent grass cover and falls under
    30 instead, which maps to 1 (Grassland) -- no managed/unmanaged split
    exists in this scheme any more (merged 2026-09-03), so this is no longer
    a judgment call the way it was before the merge.

    Shrubs (20) mapped to Forest, consistent with the same judgment call
    already made for NRCan (8, 11) and ACI (50) -- woody vegetation, but a
    choice rather than a fact.

    Moss/lichen (100) mapped to Other, consistent with NRCan's
    barren-lichen-moss codes (13). Open sea (200) mapped to Water alongside
    permanent water bodies (80) -- irrelevant for most of Canada's interior
    but matters for coastal pixels.
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[40] = 0                                          # 0: Cropland
    lut[30] = 1                                          # 1: Grassland
    lut[[111, 112, 113, 114, 115, 116,                   # 2: Forest and shrubland
         121, 122, 123, 124, 125, 126, 20]] = 2          #    (+ shrubs)
    lut[[80, 200]] = 3                                   # 3: Water
    lut[90] = 4                                          # 4: Wetland
    lut[50] = 5                                          # 5: Urban
    lut[[60, 100, 70]] = OTHER                           # 7: bare/moss-lichen/snow+ice
    #                                                      Deliberate, not defaulted.
    lut[0] = NODATA_CLASS                                #    no input data -> not observed
    return lut


def _assert_all_copernicus_codes_mapped():
    probe = _build_copernicus_lut(default=UNMAPPED)
    unhandled = sorted(c for c in COPERNICUS_CODES if probe[c] == UNMAPPED)
    if unhandled:
        raise ValueError(
            f"Copernicus codes {unhandled} are published but are not mapped. "
            f"Assign each one -- use OTHER explicitly if that is what you mean."
        )


_assert_all_copernicus_codes_mapped()


ESRI_CODES = {1, 2, 4, 5, 7, 8, 9, 10, 11}


def _build_esri_lut(default=OTHER):
    """Esri/Impact Observatory Sentinel-2 (10m) LULC code -> 7-class scheme.

    Verified against reads/Esri_manual.md. Values 3 and 6 are not part of
    this product's domain (gap in the original numbering) -- nothing to
    map, nothing silently defaulted.

    Rangeland (11) explicitly bundles "pastures" with natural
    meadows/savanna in ESRI's own class definition, with no way to tell
    them apart -- moot now that Managed/Unmanaged grassland are merged
    (2026-09-03): mapped to 1 (Grassland), same as every other source.

    Flooded vegetation (4) mapped to Wetland (4) as the closest analogue --
    ESRI's own definition ("obvious intermixing of water... seasonally
    flooded... rice paddies") is wetland-shaped, not a distinct class here.

    Clouds (10) mapped to NODATA_CLASS, consistent with ACI's cloud
    handling (code 10 there too, same treatment for the same reason).
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[5] = 0                                           # 0: Cropland
    lut[11] = 1                                          # 1: Grassland
    lut[2] = 2                                           # 2: Forest and shrubland (trees only here)
    lut[1] = 3                                           # 3: Water
    lut[4] = 4                                           # 4: Wetland (flooded veg)
    lut[7] = 5                                           # 5: Urban (built area)
    lut[[8, 9]] = OTHER                                  # 7: bare ground, snow/ice
    #                                                      Deliberate, not defaulted.
    lut[10] = NODATA_CLASS                               #    clouds -> not observed
    return lut


def _assert_all_esri_codes_mapped():
    probe = _build_esri_lut(default=UNMAPPED)
    unhandled = sorted(c for c in ESRI_CODES if probe[c] == UNMAPPED)
    if unhandled:
        raise ValueError(
            f"Esri codes {unhandled} are published but are not mapped. "
            f"Assign each one -- use OTHER explicitly if that is what you mean."
        )


_assert_all_esri_codes_mapped()


# =========================================================
# MERGE NOTE: Managed + Unmanaged grassland -> one Grassland class
# =========================================================
#
# Superseded 2026-09-03. This pipeline previously carried Managed grassland
# (1) and Unmanaged grassland (2) as separate classes, on the reasoning that
# only ACI's code 122 ("Pasture / Forages") could actually distinguish
# managed grassland, while AAFC, NRCan, Copernicus and Esri all structurally
# cannot -- so class 1 was really "managed grassland where ACI happened to
# be the source," not a clean national signal. That asymmetry was real, but
# the decision now is to merge rather than keep it visible: the two classes
# collapse into a single class 1 (Grassland), and every source's grassland
# code (AAFC 63-69, NRCan 10/12, ACI 110, Copernicus 30, Esri 11) maps to it.
#
# At the same time, ACI code 122 (Pasture/Forages -- tame grasses, alfalfa,
# clover grown for hay/pasture/seed) moved OUT of grassland entirely and
# into 0 (Cropland): it is a cultivated, harvested crop by ACI's own
# definition, not natural grassland cover, and grouping it with cropland
# matches how the other sources already treat comparable managed vegetation
# (e.g. Copernicus code 40).
#
# Every class number after Grassland shifted down by one as a result --
# this is a full renumbering (8 classes -> 7), not an added gap. See the
# class scheme comment at the top of each _build_*_lut function for the
# per-source mapping under the new numbers.
# =========================================================


_AAFC_LUT = _build_aafc_lut()
_NRCAN_LUT = _build_nrcan_lut()
_ACI_LUT = _build_aci_lut()
_COPERNICUS_LUT = _build_copernicus_lut()
_ESRI_LUT = _build_esri_lut()


def _apply_lut(arr, nodata, lut):
    """Shared body: map codes through `lut`, preserving nodata.

    Was duplicated three times. Identical logic in three places is how two of
    them drift apart without anyone noticing.
    """
    out = np.full_like(arr, OTHER, dtype=np.int16)
    out[arr == nodata] = NODATA_CLASS

    # Only map valid pixel indices (0-255) to prevent out-of-bounds error
    mask = (arr >= 0) & (arr <= 255) & (arr != nodata)
    out[mask] = lut[arr[mask]]
    return out


def _reclassify_aafc_np(arr, nodata):
    """LUT vectorization for 7-class AAFC mapping."""
    return _apply_lut(arr, nodata, _AAFC_LUT)


def _reclassify_nrcan_np(arr, nodata):
    """LUT vectorization for 7-class NRCan mapping."""
    return _apply_lut(arr, nodata, _NRCAN_LUT)


def _reclassify_aci_np(arr, nodata):
    """LUT vectorization for 7-class ACI mapping."""
    return _apply_lut(arr, nodata, _ACI_LUT)


def _reclassify_copernicus_np(arr, nodata):
    """LUT vectorization for 7-class Copernicus mapping."""
    return _apply_lut(arr, nodata, _COPERNICUS_LUT)


def _reclassify_esri_np(arr, nodata):
    """LUT vectorization for 7-class Esri mapping."""
    return _apply_lut(arr, nodata, _ESRI_LUT)


# =========================================================
# 2. XARRAY / DASK WRAPPERS
# =========================================================

def reclassify_aafc(da):
    nodata = da.rio.nodata if da.rio.nodata is not None else -9999
    out = xr.apply_ufunc(
        _reclassify_aafc_np,
        da,
        kwargs={'nodata': nodata},
        dask='parallelized',
        output_dtypes=[np.int16]
    )
    out.rio.write_nodata(-9999, inplace=True)
    out.rio.write_crs(TARGET_CRS, inplace=True)
    return out

def reclassify_nrcan(da):
    nodata = da.rio.nodata if da.rio.nodata is not None else -9999
    out = xr.apply_ufunc(
        _reclassify_nrcan_np,
        da,
        kwargs={'nodata': nodata},
        dask='parallelized',
        output_dtypes=[np.int16]
    )
    out.rio.write_nodata(-9999, inplace=True)
    out.rio.write_crs(TARGET_CRS, inplace=True)
    return out

def reclassify_aci(da):
    nodata = da.rio.nodata if da.rio.nodata is not None else -9999
    out = xr.apply_ufunc(
        _reclassify_aci_np,
        da,
        kwargs={'nodata': nodata},
        dask='parallelized',
        output_dtypes=[np.int16]
    )
    
    out.rio.write_nodata(-9999, inplace=True)
    out.rio.write_crs(TARGET_CRS, inplace=True)
    return out

def reclassify_copernicus(da):
    nodata = da.rio.nodata if da.rio.nodata is not None else -9999
    out = xr.apply_ufunc(
        _reclassify_copernicus_np,
        da,
        kwargs={'nodata': nodata},
        dask='parallelized',
        output_dtypes=[np.int16]
    )
    out.rio.write_nodata(-9999, inplace=True)
    out.rio.write_crs(TARGET_CRS, inplace=True)
    return out

def reclassify_esri(da):
    nodata = da.rio.nodata if da.rio.nodata is not None else -9999
    out = xr.apply_ufunc(
        _reclassify_esri_np,
        da,
        kwargs={'nodata': nodata},
        dask='parallelized',
        output_dtypes=[np.int16]
    )
    out.rio.write_nodata(-9999, inplace=True)
    out.rio.write_crs(TARGET_CRS, inplace=True)
    return out

# =========================================================
# 3. ZARR COMPILATION ENGINE (YEAR-BY-YEAR APPEND)
# =========================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load categorical data to Zarr")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=100,
                        help="Spatial resolution of the output data (e.g., 100 or 30)")
    args = parser.parse_args()

    # Use the local threaded scheduler to avoid Distributed graph serialization overhead
    import dask
    dask.config.set(scheduler='threads', num_workers=4)

    # Dynamically select paths based on resolution
    if args.resolution == 100:
        base_dir = BASE_DIR
        zarr_out = ZARR_PATH
    else:
        base_dir = BASE_DIR_30M
        zarr_out = ZARR_PATH_30M

    print(f"Starting pipeline for {args.resolution}m resolution...")
    print(f"Reading from: {base_dir}")
    print(f"Writing to: {zarr_out}")

    # =========================================================
    # 1. DICTIONARIES & FILE PATHS
    # =========================================================
    aafc_files = {
        2000: f"{base_dir}/aafc_lulc_2000.tif",
        2005: f"{base_dir}/aafc_lulc_2005.tif",
        2010: f"{base_dir}/aafc_lulc_2010.tif",
        2015: f"{base_dir}/aafc_lulc_2015.tif",
        2020: f"{base_dir}/aafc_lulc_2020.tif"
    }

    nrcan_files = {
        2010: f"{base_dir}/nrcan_lulc_2010.tif",
        2015: f"{base_dir}/nrcan_lulc_2015.tif",
        2020: f"{base_dir}/nrcan_lulc_2020.tif"
    }

    aci_files = {
        year: f"{base_dir}/aafc_aci_{year}.tif" for year in range(2011, 2026)
    }

    copernicus_files = {
        year: f"{base_dir}/copernicus_lulc_{year}.tif" for year in range(2015, 2020)
    }

    esri_files = {
        year: f"{base_dir}/esri_lulc_{year}.tif" for year in range(2017, 2026)
    }

    all_times = sorted(list(set(
        list(aafc_files.keys()) +
        list(nrcan_files.keys()) +
        list(aci_files.keys()) +
        list(copernicus_files.keys()) +
        list(esri_files.keys())
    )))
    print(f"Building datacube for years: {all_times}")

    # Grab a template to ensure perfectly locked coordinates and shapes for empty years
    template_year = list(aafc_files.keys())[0]
    template = rioxarray.open_rasterio(
        aafc_files[template_year], 
        chunks={'x': 2048, 'y': 2048}
    ).isel(band=0, drop=True)

    def get_layer(year, files_dict, reclass_func, var_name):
        """Fetches the real data or generates a purely lazy empty layer."""
        if year in files_dict and os.path.exists(files_dict[year]):
            da = rioxarray.open_rasterio(
                files_dict[year], 
                chunks={'x': 2048, 'y': 2048}
            ).isel(band=0, drop=True)
            da = reclass_func(da)
            # Force coordinates to perfectly match the template to prevent Zarr append issues
            da = da.assign_coords({"x": template.x, "y": template.y})
        else:
            import dask.array as dask_arr
            lazy_empty = dask_arr.full(
                template.shape, 
                fill_value=-9999, 
                dtype=np.int16, 
                chunks=template.chunks
            )
            da = xr.DataArray(lazy_empty, coords=template.coords, dims=template.dims)
            da.rio.write_nodata(-9999, inplace=True)
            da.rio.write_crs(TARGET_CRS, inplace=True)
            
        da = da.expand_dims(time=[year])
        da.name = var_name
        return da

    # 5. Define Zarr Encoding
    var_encoding = {
        "dtype": "int16",
        "compressor": numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2),
        "_FillValue": -9999,
        "chunks": (1, 2048, 2048) 
    }
    master_encoding = {
        "lulc": var_encoding,
        "lulc_nrcan": var_encoding,
        "lulc_aci": var_encoding,
        "lulc_copernicus": var_encoding,
        "lulc_esri": var_encoding
    }

    # Iterate year by year and append to the Zarr store
    for i, year in enumerate(all_times):
        print(f"\n--- Processing Year {year} ({i+1}/{len(all_times)}) ---")
        
        da_aafc = get_layer(year, aafc_files, reclassify_aafc, "lulc")
        da_nrcan = get_layer(year, nrcan_files, reclassify_nrcan, "lulc_nrcan")
        da_aci = get_layer(year, aci_files, reclassify_aci, "lulc_aci")
        da_copernicus = get_layer(year, copernicus_files, reclassify_copernicus, "lulc_copernicus")
        da_esri = get_layer(year, esri_files, reclassify_esri, "lulc_esri")
        
        ds_year = xr.Dataset({
            "lulc": da_aafc,
            "lulc_nrcan": da_nrcan,
            "lulc_aci": da_aci,
            "lulc_copernicus": da_copernicus,
            "lulc_esri": da_esri
        })
        
        # Clean up metadata collisions
        for var in ["lulc", "lulc_nrcan", "lulc_aci", "lulc_copernicus", "lulc_esri"]:
            if "_FillValue" in ds_year[var].attrs:
                del ds_year[var].attrs["_FillValue"]
                
        with ProgressBar():
            if i == 0:
                # First year: Initialize the Zarr store
                ds_year.to_zarr(
                    zarr_out, 
                    mode='w', 
                    consolidated=True, 
                    encoding=master_encoding,
                    zarr_format=2
                )
            else:
                # Subsequent years: Append along the time dimension
                ds_year.to_zarr(
                    zarr_out, 
                    mode='a', 
                    consolidated=True, 
                    append_dim='time'
                )

    print("\n--- Master Zarr DataCube write complete! ---")