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
    81, 82, 84, 85, 88, 89,          # newly-detected settlement / roads
    91, 92,                          # other land, snow and ice
}


#: Sentinel used only by verification tooling. Building a table with this as the
#: default makes "explicitly sent to Other" distinguishable from "never mapped
#: and silently defaulted" -- the two are identical once both are 8, which is
#: precisely why the missing AAFC codes went unnoticed for so long.
UNMAPPED = np.int16(99)

OTHER = 8
NODATA_CLASS = -9999


def _build_aafc_lut(default=OTHER):
    """AAFC Land Use code -> 8-class scheme.

    Verified against the published legend on 2026-07-28. The previous version
    mapped codes 61, 62 and 71, which AAFC does not publish and which appear in
    no vintage of the rasters -- those three lines were dead. More seriously it
    omitted 63-69 (grassland), 73-79 (wetland) and 85 (new roads), all of which
    DO occur, so they fell through to the class-8 default and were stored as
    "Other". Nationally that was ~6% of land pixels labelled grassland-as-Other
    and ~8% labelled wetland-as-Other, and it left classes 1 and 2 empty for
    this source entirely.

    Grassland note: AAFC's grassland codes are ecozone-based (Prairie, Boreal,
    Montane, ...) and carry NO managed/unmanaged distinction. They therefore all
    map to 2 (Unmanaged), on the assumption that tame pasture and hayland are
    captured by AAFC 51 "Cropland". Class 1 (Managed) is fed only by ACI 122
    (forage), which is the one source that actually reports land use intensity.
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[[51, 52, 55, 56]] = 0                          # 0: Cropland
    #                                                    1: Managed grassland
    #                                                       -- not derivable from
    #                                                       AAFC; supplied by ACI
    lut[[63, 64, 65, 66, 67, 68, 69]] = 2              # 2: Unmanaged grassland
    lut[[41, 43, 47, 49]] = 3                          # 3: Forest
    lut[31] = 4                                        # 4: Water
    lut[[42, 44, 48,                                   # 5: Wetland (forest wetland
         73, 74, 75, 76, 78, 79]] = 5                  #    + wetland by ecozone)
    lut[[21, 22, 24, 25, 28, 29,                       # 6: Urban
         81, 82, 84, 85, 88, 89]] = 6
    lut[[91, 92]] = OTHER                              # 8: Other land, snow/ice
    #                                                    Deliberate, not defaulted.
    return lut


def _assert_all_aafc_codes_mapped():
    """Every code AAFC publishes must be named explicitly, not defaulted.

    Built with a sentinel default so that "deliberately Other" and "never
    mapped" are distinguishable -- checking `lut[c] == 8` cannot tell them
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
    """NRCan Land Cover of Canada code -> 8-class scheme.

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
    lut[[10, 12]] = 2                                  # 2: Unmanaged grassland
    lut[[1, 2, 5, 6, 8, 11]] = 3                       # 3: Forest (+shrubland)
    lut[18] = 4                                        # 4: Water
    lut[14] = 5                                        # 5: Wetland
    lut[17] = 6                                        # 6: Urban
    lut[[13, 16, 19]] = OTHER                          # 8: barren / snow+ice
    #                                                    Deliberate, not defaulted.
    return lut


def _build_aci_lut(default=OTHER):
    """AAFC Annual Crop Inventory code -> 8-class scheme.

    Code 10 is CLOUD, not a land cover. It previously reached Other via the
    default, which taught the model that cloud is a terrain type. It now maps
    to NODATA_CLASS so those pixels are excluded from training rather than
    labelled. This is the one behavioural change in this function; revert the
    single line if you would rather keep them as Other.

    Code 30 (exposed land and barren) is genuinely Other and is now explicit.

    NOTE: unlike AAFC, this table has NOT been diffed against ACI's published
    legend -- the ACI rasters were not found on disk, so even the data-driven
    audit could not run. Treat it as unverified until
    sandbox/verify_label_codes.py --source aci has been pointed at real files.
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[[120, 121, 130, 131]] = 0                      # 0: Cropland
    lut[132:200] = 0                                   #    all crop types
    lut[122] = 1                                       # 1: Managed grassland (forage)
    lut[110] = 2                                       # 2: Unmanaged grassland
    lut[[50, 200, 210, 220, 230]] = 3                  # 3: Forest (+shrubland 50)
    lut[20] = 4                                        # 4: Water
    lut[[80, 85]] = 5                                  # 5: Wetland (+peatland)
    lut[34] = 6                                        # 6: Urban
    lut[35] = 7                                        # 7: Artificial surface
    lut[[30, 60]] = OTHER                              # 8: exposed/barren, burnt area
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
    """Copernicus CGLS-LC100 (100m) discrete code -> 8-class scheme.

    Verified against CGLOPS1_PUM_LC100m-V3_I3.4.pdf, Table 4 (full 23-class
    legend). Code 40 ("Cultivated and managed vegetation/agriculture") is
    CGLS's own class name, but per their definition it means temporary
    crops with a harvest + bare-soil cycle -- annual/perennial cropland,
    NOT grazing land. Pasture is permanent grass cover and falls under
    30 instead. See the MANAGED VS UNMANAGED GRASSLAND note below the LUTs
    for why class 30 goes to Unmanaged and never to Managed.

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
    lut[30] = 2                                          # 2: Unmanaged grassland
    lut[[111, 112, 113, 114, 115, 116,                   # 3: Forest
         121, 122, 123, 124, 125, 126, 20]] = 3          #    (+ shrubs)
    lut[[80, 200]] = 4                                   # 4: Water
    lut[90] = 5                                          # 5: Wetland
    lut[50] = 6                                          # 6: Urban
    lut[[60, 100, 70]] = OTHER                           # 8: bare/moss-lichen/snow+ice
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
    """Esri/Impact Observatory Sentinel-2 (10m) LULC code -> 8-class scheme.

    Verified against reads/Esri_manual.md. Values 3 and 6 are not part of
    this product's domain (gap in the original numbering) -- nothing to
    map, nothing silently defaulted.

    Rangeland (11) explicitly bundles "pastures" with natural
    meadows/savanna in ESRI's own class definition, with no way to tell
    them apart. See MANAGED VS UNMANAGED GRASSLAND below -- mapped to 2
    (Unmanaged), not 1, same as every other non-ACI source.

    Flooded vegetation (4) mapped to Wetland (5) as the closest analogue --
    ESRI's own definition ("obvious intermixing of water... seasonally
    flooded... rice paddies") is wetland-shaped, not a distinct class here.

    Clouds (10) mapped to NODATA_CLASS, consistent with ACI's cloud
    handling (code 10 there too, same treatment for the same reason).
    """
    lut = np.full(256, default, dtype=np.int16)
    lut[5] = 0                                           # 0: Cropland
    lut[11] = 2                                          # 2: Unmanaged grassland
    lut[2] = 3                                           # 3: Forest (trees)
    lut[1] = 4                                           # 4: Water
    lut[4] = 5                                           # 5: Wetland (flooded veg)
    lut[7] = 6                                           # 6: Urban (built area)
    lut[[8, 9]] = OTHER                                  # 8: bare ground, snow/ice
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
# MANAGED (1) VS UNMANAGED (2) GRASSLAND -- cross-source note
# =========================================================
#
# Class 1 exists to hold forage/pasture/tame-hay -- the "grassland that is
# actually agriculture." Class 2 is everything else herbaceous: native
# prairie, tundra, meadow, savanna. Whether a source can tell these apart
# is a property of that source's own legend, not a modelling choice we get
# to make per-pixel. As of this pass:
#
#   ACI       -- CAN distinguish. Code 122 ("Pasture / Forages": tame
#                grasses, alfalfa, clover grown for hay/pasture/seed) is a
#                real, dedicated managed-grassland class -> 1. Code 110
#                ("Grassland": native grasses) -> 2. ACI is the ONLY source
#                in this pipeline that populates class 1 today.
#
#   AAFC      -- CANNOT distinguish, on the raster codes actually in use.
#                The reads/ ISO 19131 spec doc (Table 1) advertises codes
#                61 "Grassland Managed" (cattle grazing) and 62 "Grassland
#                Unmanaged" as if AAFC ships a managed/unmanaged split --
#                but etl_jobs/3_custom_luc_datacube/sandbox/
#                verify_label_codes.py's --official diff against AAFC's own
#                published atlas CSV says 61/62/71 occur in NO vintage of
#                the actual rasters, and the real ecozone-based codes are
#                63-69 (grassland) / 73-79 (wetland) instead -- which carry
#                NO managed/unmanaged distinction at all. Two "official"
#                AAFC sources disagree; the code follows the raster-
#                verified one. All AAFC grassland -> 2. If this ever gets
#                re-verified with `np.unique()` on a real aafc_lulc_*.tif
#                and 61/62 turn out to actually be present on disk, this is
#                the line to revisit -- 61 would belong in class 1, not 2.
#
#   NRCan     -- CANNOT distinguish. Codes 10/12 ("grassland") carry no
#                management signal at all -> 2.
#
#   Copernicus -- CANNOT distinguish. Code 30 ("herbaceous vegetation") is
#                one undifferentiated bucket -> 2.
#
#   Esri      -- CANNOT distinguish, and arguably worse: code 11
#                ("Rangeland") explicitly bundles pasture INTO the same
#                class as natural meadow/savanna/lawns in its own written
#                definition, so there is no per-pixel way to pull pasture
#                back out -> 2.
#
# Net effect: class 1 is not "all managed grassland in Canada" -- it is
# "managed grassland where ACI happened to be the source." Any year/area
# where ACI has no coverage (ACI only starts 2013, and only recent years
# have full-country extent) will undercount class 1 and correspondingly
# overcount class 2, purely because the other four sources structurally
# cannot make the distinction. This is not a bug to fix in the LUTs --
# it's a ceiling on the data. Decided 2026-09-03: keep classes 0
# (Cropland) and 1 (Managed grassland) separate rather than merging them
# into one Agriculture class, so this asymmetry stays visible instead of
# being silently averaged away.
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
    """LUT vectorization for 8-class AAFC mapping."""
    return _apply_lut(arr, nodata, _AAFC_LUT)


def _reclassify_nrcan_np(arr, nodata):
    """LUT vectorization for 8-class NRCan mapping."""
    return _apply_lut(arr, nodata, _NRCAN_LUT)


def _reclassify_aci_np(arr, nodata):
    """LUT vectorization for 8-class ACI mapping."""
    return _apply_lut(arr, nodata, _ACI_LUT)


def _reclassify_copernicus_np(arr, nodata):
    """LUT vectorization for 8-class Copernicus mapping."""
    return _apply_lut(arr, nodata, _COPERNICUS_LUT)


def _reclassify_esri_np(arr, nodata):
    """LUT vectorization for 8-class Esri mapping."""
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
        year: f"{base_dir}/aafc_aci_{year}.tif" for year in range(2013, 2025)
    }

    all_times = sorted(list(set(list(aafc_files.keys()) + list(nrcan_files.keys()) + list(aci_files.keys()))))
    print(f"Building datacube for years: {all_times}")

    # Grab a template to ensure perfectly locked coordinates and shapes for empty years
    template_year = list(aafc_files.keys())[0]
    template = rioxarray.open_rasterio(
        aafc_files[template_year], 
        chunks={'x': 2048, 'y': 2048}
    ).isel(band=0, drop=True)

    def get_layer(year, files_dict, reclass_func, var_name):
        """Fetches the real data or generates a purely lazy empty layer."""
        if year in files_dict:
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
    master_encoding = {"lulc": var_encoding, "lulc_nrcan": var_encoding, "lulc_aci": var_encoding}

    # Iterate year by year and append to the Zarr store
    for i, year in enumerate(all_times):
        print(f"\n--- Processing Year {year} ({i+1}/{len(all_times)}) ---")
        
        da_aafc = get_layer(year, aafc_files, reclassify_aafc, "lulc")
        da_nrcan = get_layer(year, nrcan_files, reclassify_nrcan, "lulc_nrcan")
        da_aci = get_layer(year, aci_files, reclassify_aci, "lulc_aci")
        
        ds_year = xr.Dataset({
            "lulc": da_aafc,
            "lulc_nrcan": da_nrcan,
            "lulc_aci": da_aci
        })
        
        # Clean up metadata collisions
        for var in ["lulc", "lulc_nrcan", "lulc_aci"]:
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