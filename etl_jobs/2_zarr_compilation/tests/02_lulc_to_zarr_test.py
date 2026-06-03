import xarray as xr
import rioxarray
import sys 

sys.path.append('..') 
from CONFIG import BASE_DIR, ZARR_PATH

# 1. Load one of your original TIFFs
tif_path = f"{BASE_DIR}/aafc_lulc_2010.tif"
da_tif = rioxarray.open_rasterio(tif_path).isel(band=0, drop=True)

# 2. Load the new Zarr dataset lazily
ds_zarr = xr.open_zarr(ZARR_PATH)
da_zarr = ds_zarr["lulc"]

# Note: rioxarray usually picks up the spatial_ref from the Zarr automatically,
# but we explicitly write the CRS here just to be absolutely sure the bounds compute correctly
da_zarr.rio.write_crs(da_tif.rio.crs, inplace=True)

# 3. Extract the Affine transform (pixel size and exact origin)
tif_transform = da_tif.rio.transform()
zarr_transform = da_zarr.rio.transform()

# 4. Extract the exact bounding box
tif_bounds = da_tif.rio.bounds()
zarr_bounds = da_zarr.rio.bounds()

# 5. Print the comparison
print("--- SPATIAL VERIFICATION ---")
print("1. Affine Transform (Pixel Origin & Resolution):")
print(f"   TIFF: {tif_transform}")
print(f"   Zarr: {zarr_transform}")
print(f"   Match: {tif_transform == zarr_transform}\n")

print("2. Bounding Box (MinX, MinY, MaxX, MaxY):")
print(f"   TIFF: {tif_bounds}")
print(f"   Zarr: {zarr_bounds}")
print(f"   Match: {tif_bounds == zarr_bounds}\n")

print("3. Shape (Y, X):")
print(f"   TIFF: {da_tif.shape}")
print(f"   Zarr: {da_zarr.isel(time=0).shape}")
print(f"   Match: {da_tif.shape == da_zarr.isel(time=0).shape}")