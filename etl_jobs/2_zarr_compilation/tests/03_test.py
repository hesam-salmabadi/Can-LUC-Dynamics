import xarray as xr
import rioxarray

import sys
sys.path.append('..')
from CONFIG import ZARR_PATH, TARGET_CRS

print("Loading Master Zarr DataCube...")
ds = xr.open_zarr(ZARR_PATH)

PROVINCE_CODE = 24  # Quebec

# 1. Select the LULC data for 2010
da_lulc = ds["lulc"].sel(time=2010)
da_prov = ds["province"]

print(f"Computing the spatial mask for Province Code {PROVINCE_CODE} in memory...")
# --- THE FIX ---
# Compute the boolean mask first so xarray knows the bounding box dimensions
prov_mask = (da_prov == PROVINCE_CODE).compute()

print("Cropping and masking the LULC data...")
# 2. Now 'drop=True' will work perfectly because the mask is in memory
da_masked = da_lulc.where(prov_mask, drop=True)

# 3. Clean up the Data Type
da_masked = da_masked.fillna(-9999).astype("int16")

# 4. Attach strict spatial metadata
da_masked.rio.write_crs(TARGET_CRS, inplace=True)
da_masked.rio.write_nodata(-9999, inplace=True)

if "_FillValue" in da_masked.attrs:
    del da_masked.attrs["_FillValue"]

print("Exporting Province TIFF for QGIS...")

# 5. Export to GeoTIFF
output_tif = f"lulc_2010_province_{PROVINCE_CODE}_test.tif"
da_masked.rio.to_raster(
    output_tif, 
    tiled=True, 
    compress="lzw",
    dtype="int16"
)

print(f"Done! {output_tif} is ready to be dragged into QGIS.")