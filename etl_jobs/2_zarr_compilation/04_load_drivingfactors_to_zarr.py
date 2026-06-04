import os
import argparse
import glob
import xarray as xr
import rioxarray
import numcodecs
from dask.diagnostics import ProgressBar
import sys
sys.path.append('..')
from CONFIG import ZARR_PATH, ZARR_PATH_30M, TARGET_CRS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load continuous driving factors to Zarr")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=100,
                        help="Spatial resolution of the output data (e.g., 100 or 30)")
    args = parser.parse_args()

    # 1. Configuration
    if args.resolution == 100:
        CONTINUOUS_DIR = "/Volumes/Expansion/AGR_data/data/proc/inputs/continuous"
        ZARR_STORE = ZARR_PATH
    else:
        CONTINUOUS_DIR = "/Volumes/Expansion/AGR_data/data/proc/inputs/continuous_30m"
        ZARR_STORE = ZARR_PATH_30M
        
    print(f"Adding driving factors to {args.resolution}m resolution Zarr: {ZARR_STORE}")

# Find all TIFF files in the directory
tif_files = glob.glob(os.path.join(CONTINUOUS_DIR, "*.tif"))
tif_files.sort()

print(f"Found {len(tif_files)} continuous variables to process.")

# 2. Processing Loop
for tif_path in tif_files:
    # Extract variable name from filename (e.g., 'dem.tif' -> 'dem')
    var_name = os.path.basename(tif_path).replace(".tif", "")
    print(f"\n--- Processing: {var_name} ---")

    # A. Lazy Load with matching spatial chunks
    da = rioxarray.open_rasterio(
        tif_path, 
        chunks={'x': 2048, 'y': 2048}
    ).isel(band=0, drop=True)
    
    # B. Explicitly name the DataArray and attach CRS
    da.name = var_name
    da.rio.write_crs(TARGET_CRS, inplace=True)
    
    # Wrap in Dataset for Zarr export
    ds_var = da.to_dataset()

    # C. Handle NoData and Metadata Collisions
    # Dynamically grab the nodata value from the TIFF (often -9999 or -32768)
    nodata_val = da.rio.nodata
    if nodata_val is None:
        nodata_val = -9999 # Fallback just in case
        
    ds_var[var_name].rio.write_nodata(nodata_val, inplace=True)

    # Nuke the conflicting _FillValue attribute
    if "_FillValue" in ds_var[var_name].attrs:
        del ds_var[var_name].attrs["_FillValue"]

    # D. Define Encoding
    # Continuous data is often float32 or int32. We dynamically grab the native dtype.
    # Note: Chunks are only 2D (4096, 4096) because there is no time dimension!
    encoding = {
        var_name: {
            "dtype": str(da.dtype),
            "compressor": numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2),
            "_FillValue": nodata_val,
            "chunks": (4096, 4096) 
        }
    }

    # E. Append to existing Zarr store
    print(f"Appending {var_name} to Master DataCube...")
    with ProgressBar():
        ds_var.to_zarr(
            ZARR_STORE, 
            mode='a', # 'a' for append to add new variables
            consolidated=True, 
            compute=True,
            encoding=encoding,
            zarr_format=2
        )
    
    print(f"Success! {var_name} added.")

print("\nAll continuous variables successfully appended to the data cube!")