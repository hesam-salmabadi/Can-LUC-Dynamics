import xarray as xr
import rioxarray
import argparse
import sys


#####
# cd tests
# python 05_export_province_to_tiff.py --resolution 30 --pruid 13 --year 2020 --var lulc_aci
#####

sys.path.append('../..')
from CONFIG import ZARR_PATH, ZARR_PATH_30M, TARGET_CRS

def main():
    parser = argparse.ArgumentParser(description="Export Province to TIFF")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=30)
    parser.add_argument("--pruid", type=str, default="13", help="Province code (13 = NB)")
    parser.add_argument("--year", type=int, default=2020)
    parser.add_argument("--var", type=str, default="lulc_aci")
    args = parser.parse_args()

    zarr_path = ZARR_PATH if args.resolution == 100 else ZARR_PATH_30M
    
    print(f"Loading Zarr metadata from {zarr_path}...")
    # mask_and_scale=False is CRITICAL! It stops Xarray from converting -9999 
    # to NaN, which prevents the data from silently exploding into Float64 in memory.
    ds = xr.open_zarr(zarr_path, mask_and_scale=False)
    
    if 'province_bounds' not in ds.attrs:
        print("ERROR: province_bounds not found. Please run 03a_inject_province_bounds_to_zarr.py first.")
        return

    bounds = ds.attrs['province_bounds'][args.pruid]
    
    # 1. Fast Crop & Compute Natively to RAM
    print(f"Slicing bounding box for PRUID {args.pruid} and loading into RAM...")
    
    # By adding .compute(), Dask instantly reads just the 4 chunks covering NB 
    # and pulls them straight into memory (~200 MB). This completely bypasses Dask's graph engine!
    da = ds[args.var].sel(time=args.year).sel(
        x=slice(bounds['minx'], bounds['maxx']), 
        y=slice(bounds['maxy'], bounds['miny'])
    ).compute()
    
    da_prov = ds['province'].sel(
        x=slice(bounds['minx'], bounds['maxx']), 
        y=slice(bounds['maxy'], bounds['miny'])
    ).compute()
    
    # 2. Exact Mask
    print("Applying exact province mask natively in memory...")
    # Because both arrays are already standard NumPy arrays in RAM, 
    # this mask takes less than 0.01 seconds.
    da = da.where(da_prov == int(args.pruid), -9999) 
    
    # 3. Clean Metadata
    da.rio.write_crs(TARGET_CRS, inplace=True)
    da.rio.write_nodata(-9999, inplace=True)
    if "_FillValue" in da.attrs:
        del da.attrs["_FillValue"]
        
    output_tif = f"export_{args.var}_pruid{args.pruid}_{args.year}_{args.resolution}m.tif"
    print(f"Saving out to {output_tif}...")
    
    # 4. Export (instantly from memory)
    da.rio.to_raster(
        output_tif,
        compress="lzw",
        dtype="int16"
    )
    print("Export complete!")

if __name__ == "__main__":
    main()
