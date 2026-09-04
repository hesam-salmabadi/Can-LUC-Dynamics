import os
import sys

# Ensure PROJ data path points to the active conda/micromamba environment
sys_prefix = sys.prefix
proj_dir = os.path.join(sys_prefix, "share", "proj")
if os.path.exists(proj_dir):
    os.environ["PROJ_LIB"] = proj_dir
    os.environ["PROJ_DATA"] = proj_dir

import argparse
import geopandas as gpd
import zarr

etl_jobs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if etl_jobs_dir not in sys.path:
    sys.path.insert(0, etl_jobs_dir)

from CONFIG import ZARR_PATH, ZARR_PATH_30M, TARGET_CRS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inject Province Bounding Boxes into Zarr Metadata")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=100,
                        help="Spatial resolution of the target Zarr store (e.g., 100 or 30)")
    args = parser.parse_args()

    # 1. Select correct path
    if args.resolution == 100:
        zarr_path = ZARR_PATH
    else:
        zarr_path = ZARR_PATH_30M

    print(f"Injecting bounds into {args.resolution}m resolution Zarr: {zarr_path}")

    # 2. Fetch Province Boundaries
    print("Fetching Canada Province Boundaries (StatCan)...")
    url = "zip+https://www12.statcan.gc.ca/census-recensement/2021/geo/sip-pis/boundary-limites/files-fichiers/lpr_000b21a_e.zip"
    
    # Load and reproject to match the DataCube CRS
    gdf = gpd.read_file(url).to_crs(TARGET_CRS)

    # 3. Calculate Bounding Boxes
    print("Calculating spatial bounding boxes for fast indexing...")
    bounds_dict = {}
    for _, row in gdf.iterrows():
        pruid = str(int(row['PRUID'])) # Zarr JSON attributes require string keys
        minx, miny, maxx, maxy = row.geometry.bounds
        bounds_dict[pruid] = {
            "minx": minx,
            "miny": miny,
            "maxx": maxx,
            "maxy": maxy
        }

    # 4. Inject into Zarr Metadata
    print("Writing directly to Zarr global metadata...")
    z_group = zarr.open(zarr_path, mode='a')
    z_group.attrs['province_bounds'] = bounds_dict

    print(f"Success! {len(bounds_dict)} province bounds injected successfully.")
