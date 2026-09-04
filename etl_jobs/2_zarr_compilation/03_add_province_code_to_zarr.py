import os
import sys

# Ensure PROJ data path points to the active conda/micromamba environment
sys_prefix = sys.prefix
proj_dir = os.path.join(sys_prefix, "share", "proj")
if os.path.exists(proj_dir):
    os.environ["PROJ_LIB"] = proj_dir
    os.environ["PROJ_DATA"] = proj_dir

import argparse
import xarray as xr
import numpy as np
import geopandas as gpd
from rasterio import features
from affine import Affine
import numcodecs

etl_jobs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if etl_jobs_dir not in sys.path:
    sys.path.insert(0, etl_jobs_dir)

from CONFIG import ZARR_PATH, ZARR_PATH_30M, TARGET_CRS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add province code to Zarr")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=100,
                        help="Spatial resolution of the output data (e.g., 100 or 30)")
    args = parser.parse_args()

    # 1. Load existing dataset structure
    if args.resolution == 100:
        zarr_path = ZARR_PATH
    else:
        zarr_path = ZARR_PATH_30M

    print(f"Adding province codes to {args.resolution}m resolution Zarr: {zarr_path}")
    ds = xr.open_zarr(zarr_path, chunks=None)

    width = ds.sizes['x']
    height = ds.sizes['y']

    res_x = ds.x[1].values - ds.x[0].values
    res_y = ds.y[1].values - ds.y[0].values
    transform = Affine.translation(
        ds.x[0].item() - res_x.item()/2, 
        ds.y[0].item() - res_y.item()/2
    ) * Affine.scale(res_x.item(), res_y.item())

    # 2. Get Canada Province Boundaries
    print("Fetching province boundaries...")
    # Added the 'zip+' prefix for safe remote reading
    url = "zip+https://www12.statcan.gc.ca/census-recensement/2021/geo/sip-pis/boundary-limites/files-fichiers/lpr_000b21a_e.zip"
    gdf = gpd.read_file(url)

    # 3. Reproject
    print("Reprojecting vectors...")
    gdf = gdf.to_crs(TARGET_CRS)

    # 4. Rasterize 
    print("Rasterizing province codes...")
    gdf['PRUID_INT'] = gdf['PRUID'].astype(int)
    shapes = ((geom, value) for geom, value in zip(gdf.geometry, gdf['PRUID_INT']))

    # Note: This is an in-memory operation. 
    # For 100m, it's ~1.5 GB. For 30m, it's ~12 GB of RAM!
    print(f"Allocating an in-memory uint8 array of size {height}x{width}...")
    province_grid = features.rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,        
        dtype='uint8', 
        all_touched=True 
    )

    # 5. Wrap in Xarray
    ds_prov = xr.Dataset(
        data_vars={"province": (("y", "x"), province_grid)},
        coords={"y": ds.y.values, "x": ds.x.values}
    )

    # Add Attributes & Metadata
    ds_prov['province'].attrs = {
        "description": "Canada Province/Territory Codes (PRUID)",
        "codes": {
            10: "Newfoundland and Labrador", 11: "Prince Edward Island", 
            12: "Nova Scotia", 13: "New Brunswick", 
            24: "Quebec", 35: "Ontario", 
            46: "Manitoba", 47: "Saskatchewan", 
            48: "Alberta", 59: "British Columbia", 
            60: "Yukon", 61: "Northwest Territories", 62: "Nunavut"
        }
    }

    # Attach rioxarray metadata
    ds_prov['province'].rio.write_crs(TARGET_CRS, inplace=True)
    ds_prov['province'].rio.write_nodata(0, inplace=True)
    if "_FillValue" in ds_prov['province'].attrs:
        del ds_prov['province'].attrs["_FillValue"]

    # 6. Append to Zarr
    print("Appending to Zarr...")
    ds_prov = ds_prov.chunk({'y': 2048, 'x': 2048}) # PERFECTLY MATCHED TO MASTER CUBE CHUNKS

    encoding = {
        "province": {
            "dtype": "uint8",
            "compressor": numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2),
            "_FillValue": 0
        }
    }

    # Mode 'a' adds it alongside the existing variables
    ds_prov.to_zarr(
        zarr_path, 
        mode='a', 
        encoding=encoding,
        zarr_format=2,
        consolidated=True
    )

    print("Success! Province layer added.")