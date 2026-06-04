import xarray as xr
import rioxarray
import sys

sys.path.append('./../..')

from CONFIG import ZARR_PATH, TARGET_CRS

print("Loading Master Zarr DataCube...")
ds_zarr = xr.open_zarr(ZARR_PATH)

# Select the first year of the AAFC data specifically
da_year = ds_zarr["lulc"].isel(time=0)

# Ensure CRS and Nodata are attached
da_year.rio.write_crs(TARGET_CRS, inplace=True)
da_year.rio.write_nodata(-9999, inplace=True)

# Update the slice to fit INSIDE the new 100m shape (26478, 59925)
da_subset = da_year.isel(
    y=slice(10000, 15000), 
    x=slice(20000, 25000)
)

# Fix the metadata collision
if "_FillValue" in da_subset.attrs:
    del da_subset.attrs["_FillValue"]

print("Exporting test TIFF for QGIS...")
output_tif = "qgis_visual_check_100m.tif"
da_subset.rio.to_raster(
    output_tif, 
    tiled=True, 
    compress="lzw",
    dtype="int16"
)

print(f"Done! You can now drag {output_tif} into QGIS.")