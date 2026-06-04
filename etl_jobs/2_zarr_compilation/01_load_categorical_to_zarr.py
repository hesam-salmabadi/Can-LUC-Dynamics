import sys
import argparse
import xarray as xr
import numpy as np
import rioxarray
import numcodecs
from dask.diagnostics import ProgressBar

# Adjust imports since we are in a subfolder
sys.path.append('..') 
from CONFIG import BASE_DIR, BASE_DIR_30M, ZARR_PATH, ZARR_PATH_30M, TARGET_CRS

# =========================================================
# 1. OPTIMIZED NUMPY INNER FUNCTIONS (LUT = 10x Less Memory)
# =========================================================

def _reclassify_aafc_np(arr, nodata):
    """LUT vectorization for 8-class AAFC mapping."""
    lut = np.full(256, 8, dtype=np.int16) # Default is 8
    lut[[51, 52, 55, 56]] = 0             # 0: Cropland
    lut[61] = 1                           # 1: Managed Grassland
    lut[62] = 2                           # 2: Unmanaged Grassland
    lut[[41, 43, 47, 49]] = 3             # 3: Forests
    lut[31] = 4                           # 4: Water Body
    lut[[71, 42, 44, 48]] = 5             # 5: Wetland
    lut[[21, 22, 24, 25, 28, 29, 81, 82, 84, 88, 89]] = 6 # 6: Urban Development
    
    out = np.full_like(arr, 8, dtype=np.int16)
    out[arr == nodata] = -9999
    
    # Only map valid pixel indices (0-255) to prevent out-of-bounds error
    mask = (arr >= 0) & (arr <= 255) & (arr != nodata)
    out[mask] = lut[arr[mask]]
    return out

def _reclassify_nrcan_np(arr, nodata):
    """LUT vectorization for 8-class NRCan mapping."""
    lut = np.full(256, 8, dtype=np.int16)
    lut[15] = 0
    lut[[10, 12]] = 2
    lut[[1, 2, 5, 6, 8, 11]] = 3
    lut[18] = 4
    lut[14] = 5
    lut[17] = 6
    
    out = np.full_like(arr, 8, dtype=np.int16)
    out[arr == nodata] = -9999
    
    mask = (arr >= 0) & (arr <= 255) & (arr != nodata)
    out[mask] = lut[arr[mask]]
    return out

def _reclassify_aci_np(arr, nodata):
    """LUT vectorization for 8-class ACI mapping."""
    lut = np.full(256, 8, dtype=np.int16)
    lut[[120, 121, 130, 131]] = 0
    lut[132:200] = 0 # Cropland
    lut[122] = 1 # Managed grass land --> this is forage land in aci 
    lut[110] = 2 # Unmanaged grass land
    lut[[50, 200, 210, 220, 230]] = 3 # Forests
    lut[20] = 4 # Water Body
    lut[[80, 85]] = 5 # Wetland
    lut[34] = 6 # Urban Development
    lut[35] = 7 # Artificial Surface
    
    out = np.full_like(arr, 8, dtype=np.int16)
    out[arr == nodata] = -9999
    
    mask = (arr >= 0) & (arr <= 255) & (arr != nodata)
    out[mask] = lut[arr[mask]]
    return out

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