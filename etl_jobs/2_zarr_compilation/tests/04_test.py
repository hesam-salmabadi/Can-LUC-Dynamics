import os
import xarray as xr
import rioxarray
import sys
sys.path.append('..')
from CONFIG import ZARR_PATH, TARGET_CRS

print("Loading Master Zarr DataCube...")
ds = xr.open_zarr(ZARR_PATH)

# Using Prince Edward Island (11) for a blazing fast QA test
PROVINCE_CODE = 11 

print(f"Computing the spatial mask for Province Code {PROVINCE_CODE} in memory...")
da_prov = ds["province"]
prov_mask = (da_prov == PROVINCE_CODE).compute()

# Create a dedicated directory for your QGIS test files
output_dir = "qgis_qa_continuous_tests"
os.makedirs(output_dir, exist_ok=True)

# Automatically find all static 2D variables (skipping time-series LULC and the province mask itself)
continuous_vars = [
    var for var in ds.data_vars 
    if len(ds[var].dims) == 2 and var != "province"
]

print(f"Found {len(continuous_vars)} continuous layers to export.")

for var_name in continuous_vars:
    print(f" -> Extracting and exporting: {var_name}")
    
    # 1. Mask and crop to the province boundary using our pre-computed boolean mask
    da_masked = ds[var_name].where(prov_mask, drop=True)
    
    # 2. Handle NoData
    # Continuous variables are safely handled as floats with a standard nodata value
    da_masked = da_masked.fillna(-9999.0)
    
    # 3. Attach strict spatial metadata
    da_masked.rio.write_crs(TARGET_CRS, inplace=True)
    da_masked.rio.write_nodata(-9999.0, inplace=True)
    
    if "_FillValue" in da_masked.attrs:
        del da_masked.attrs["_FillValue"]
        
    # 4. Export to GeoTIFF
    output_tif = os.path.join(output_dir, f"qa_{var_name}_prov_{PROVINCE_CODE}.tif")
    
    da_masked.rio.to_raster(
        output_tif, 
        tiled=True, 
        compress="lzw"
    )

print(f"\nDone! All test TIFFs are saved in the '{output_dir}' folder.")
print("Drag them into QGIS and toggle them on/off to verify perfect pixel alignment.")