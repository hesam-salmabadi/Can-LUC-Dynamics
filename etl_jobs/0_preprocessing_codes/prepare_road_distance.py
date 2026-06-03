import os
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import features
from scipy.ndimage import distance_transform_edt
from rasterio.crs import CRS
from tqdm import tqdm
import subprocess



# === Helper Functions ===


def reproject_shapefile(gdf, target_crs):
    return gdf.to_crs(target_crs)


def rasterize_points(gdf, pixel_size, burn_value=1, data_type= 'uint8'):
    minx, miny, maxx, maxy = gdf.total_bounds
    shape = (int((maxy - miny) / pixel_size), int((maxx - minx) / pixel_size))
    
    from rasterio.transform import from_origin
    transform = from_origin(minx, maxy, pixel_size, pixel_size)
    raster = features.rasterize(
        ((geom, burn_value) for geom in gdf.geometry),
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype= data_type
    )
    return transform, raster


def out_meta_gen(data, transform, target_crs, driver_name = 'GTiff', data_type = 'uint8'):
    return {
        'driver': driver_name,
        'height': data.shape[0],
        'width': data.shape[1],
        'count': 1,
        'dtype': data_type,
        'crs': target_crs,   # CRS of the original GeoDataFrame
        'transform': transform      # The same transform used in rasterize()
    }


def save_raster(path, array, meta):
    with rasterio.open(path, 'w', **meta) as dst:
        dst.write(array, 1)
    print(f"✅ Saved: {path}")



# === Constants ===
TARGET_CRS = CRS.from_string(
    "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
)



# Constants for rasterization
NEW_RESOLUTION = 100

IN_SHAPE_FOLDER = "/Volumes/Expansion/AGR_data/data/raw/National_road_netwrok_merged/statcan/sub_shp"
OUT_RASTER_FOLDER = "/Volumes/Expansion/AGR_data/data/raw/National_road_netwrok_merged/distance_raster"


ROAD_CLASSES = {
    # "major": os.path.join(IN_SHAPE_FOLDER, "major_roads.shp"),
    "paved": os.path.join(IN_SHAPE_FOLDER, "secondary_roads.shp"),
    'roads': os.path.join(IN_SHAPE_FOLDER, "all_roads.shp")
}



for name, gdf_name in tqdm(ROAD_CLASSES.items(), desc="Processing road classes"):
    gdf = gpd.read_file(gdf_name)
    gdf = reproject_shapefile(gdf, TARGET_CRS)

    transform, raster = rasterize_points(gdf, pixel_size=NEW_RESOLUTION, burn_value=1, data_type='uint8')

    # Save temporary rasterized roads
    temp_raster_path = os.path.join(OUT_RASTER_FOLDER, f"{name}_roads_tmp.tif")
    temp_meta = out_meta_gen(raster, transform, TARGET_CRS, data_type='uint8')
    save_raster(temp_raster_path, raster, temp_meta)

    # Output distance raster path
    distance_path = os.path.join(OUT_RASTER_FOLDER, f"{name}_distance.tif")

    # Run GDAL proximity (much more memory efficient than scipy distance transform)
    subprocess.run([
        "gdal_proximity.py",
        temp_raster_path,
        distance_path,
        "-distunits", "GEO"
    ], check=True)

    print(f"✅ Distance raster created: {distance_path}")