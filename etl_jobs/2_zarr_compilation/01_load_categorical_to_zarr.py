import sys
import xarray as xr
import rioxarray
import numcodecs
from dask.diagnostics import ProgressBar

# Adjust imports since we are in a subfolder
sys.path.append('..') 
from CONFIG import BASE_DIR, ZARR_PATH, TARGET_CRS  # Only need the master ZARR_PATH now

# =========================================================
# 1. DICTIONARIES & FILE PATHS
# =========================================================


aafc_files = {
    2000: f"{BASE_DIR}/aafc_lulc_2000.tif",
    2005: f"{BASE_DIR}/aafc_lulc_2005.tif",
    2010: f"{BASE_DIR}/aafc_lulc_2010.tif",
    2015: f"{BASE_DIR}/aafc_lulc_2015.tif",
    2020: f"{BASE_DIR}/aafc_lulc_2020.tif"
}

nrcan_files = {
    2010: f"{BASE_DIR}/nrcan_lulc_2010.tif",
    2015: f"{BASE_DIR}/nrcan_lulc_2015.tif",
    2020: f"{BASE_DIR}/nrcan_lulc_2020.tif"
}

# =========================================================
# 2. RECLASSIFICATION LOGIC
# =========================================================
def reclassify_aafc(da):
    out = xr.full_like(da, 5, dtype="int16")  # default class = 5 (unclassified)
    out = xr.where(da.isin([31]), 0, out)
    urban_codes = [21, 22, 24, 25, 28, 29, 81, 82, 84, 88, 89, 83, 85, 86, 87]
    out = xr.where(da.isin(urban_codes), 1, out)
    forest_codes = [41, 43, 47, 49, 62, 63, 64, 65, 66, 67, 68, 69]
    out = xr.where(da.isin(forest_codes), 2, out)
    ag_codes = [51, 52, 55, 56, 61] # add 62 and rerun the test 
    out = xr.where(da.isin(ag_codes), 3, out)
    wet_codes = [71, 72, 73, 74, 75, 76, 77, 78, 79, 42, 44, 48]
    out = xr.where(da.isin(wet_codes), 4, out)

    # Preserve nodata explicitly
    out = xr.where(da == da.rio.nodata, -9999, out)

    out.rio.write_nodata(-9999, inplace=True)
    out.rio.write_crs(TARGET_CRS, inplace=True)
    return out

def reclassify_nrcan(da):
    out = xr.full_like(da, 5, dtype="int16")  # default class = 5 (unclassified)
    out = xr.where(da.isin([18]), 0, out)
    out = xr.where(da.isin([17]), 1, out)
    nat_veg_codes = [1, 2, 5, 6, 8, 10, 11, 12]
    out = xr.where(da.isin(nat_veg_codes), 2, out)
    out = xr.where(da.isin([15]), 3, out)
    out = xr.where(da.isin([14]), 4, out)

    # Preserve nodata explicitly
    out = xr.where(da == da.rio.nodata, -9999, out)

    out.rio.write_nodata(-9999, inplace=True)
    out.rio.write_crs(TARGET_CRS, inplace=True)
    return out

# =========================================================
# 3. BUILD DASK GRAPHS
# =========================================================
def build_dataarray(tif_dict, reclass_func, var_name):
    """Helper to lazily load and concat a single dataset."""
    print(f"Mapping Dask graph for {var_name}...")
    datasets = []
    for year in sorted(tif_dict.keys()):
        da = rioxarray.open_rasterio(
            tif_dict[year], 
            chunks={'x': 4096, 'y': 4096}
        ).isel(band=0, drop=True)
        
        da_class = reclass_func(da)
        da_class = da_class.expand_dims(time=[year])
        datasets.append(da_class)
        
    da_all = xr.concat(datasets, dim='time')
    da_all.name = var_name
    return da_all

if __name__ == "__main__":
    # 1. Build the DataArrays lazily
    da_aafc = build_dataarray(aafc_files, reclassify_aafc, "lulc")
    da_nrcan = build_dataarray(nrcan_files, reclassify_nrcan, "lulc_nrcan")

    # 2. Align the time dimensions (Prevents NRCan from becoming float64)
    print("Aligning time dimensions...")
    da_nrcan = da_nrcan.reindex(time=da_aafc.time, fill_value=-9999)

    # 3. Combine into a single Master Dataset
    print("Merging into Master DataCube...")
    ds_master = xr.Dataset({
        "lulc": da_aafc,
        "lulc_nrcan": da_nrcan
    })

    # 4. Clean up metadata collisions for both variables
    for var in ["lulc", "lulc_nrcan"]:
        if "_FillValue" in ds_master[var].attrs:
            del ds_master[var].attrs["_FillValue"]

    # 5. Define Zarr Encoding
    # We apply the exact same compression and chunking to both variables
    var_encoding = {
        "dtype": "int16",
        "compressor": numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2),
        "_FillValue": -9999,
        "chunks": (1, 4096, 4096) 
    }
    
    master_encoding = {
        "lulc": var_encoding,
        "lulc_nrcan": var_encoding
    }

    # 6. Export to Zarr
    print("Streaming master computation to Zarr...")
    with ProgressBar():
        ds_master.to_zarr(
            ZARR_PATH, 
            mode='w', 
            consolidated=True, 
            compute=True,
            encoding=master_encoding,
            zarr_format=2
        )
    
    print("\n--- Master Zarr DataCube write complete! ---")