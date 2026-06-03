import os
import geopandas as gpd
import pandas as pd
from rasterio.crs import CRS
import rasterio
import numpy as np
from rasterio import features
from scipy.ndimage import distance_transform_edt


# === Paths ===
folder_path = "/Volumes/Expansion/AGR_data/data/raw/StatCanData"
csd_shapefile = os.path.join(folder_path, "CSD2021/lcsd000b21a_e/lcsd000b21a_e.shp")
population_csv = os.path.join(folder_path, '98100002-eng/98100002.csv')
output_shapefile = "/Volumes/Expansion/AGR_data/data/raw/residential/shapefiles"
output_raster = "/Volumes/Expansion/AGR_data/data/raw/residential/rasters"

# === Constants ===
TARGET_CRS = CRS.from_string(
    "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
)


CITY_CLASSES = {
    "major": "major_cities.shp",
    "secondary": "secondary_cities.shp",
    'major_secondary': "major_secondary_cities.shp",
    "tertiary": "tertiary_cities.shp",
    "other": "other_cities.shp",
    "all": "all_cities.shp"
}

# Constants for rasterization
NEW_RESOLUTION = 100



# === Helper Functions ===
# def classify_city(pop):
#     if pop >= 25_000: return 'Major City'
#     elif pop >= 10_000: return 'Small City'
#     elif pop >= 100: return 'Rural Center'
#     else: return 'Other'


def classify_city(pop):
    # if pop >= 25_000: return 'Major City'
    if pop >= 10_000: return 'Big City'
    elif pop >= 100: return 'Rural Center'
    else: return 'Other'


def export_points_by_class(points_gdf, city_class_list, output_base, filename):
    path = os.path.join(output_base, filename)
    mask = points_gdf['city_class'].isin(city_class_list)
    subset = points_gdf[mask]
    subset.to_file(path)
    print(f"✅ Saved {city_class_list} points to {path}")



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

def compute_distance(binary_raster, transform):
    inverted = 1 - binary_raster
    dist = distance_transform_edt(inverted) * transform.a
    return dist


    # === Load Data ===
gdf = gpd.read_file(csd_shapefile)
pop_df = pd.read_csv(population_csv)

# === Clean and Rename Population Table ===
pop_df = pop_df[[
    'Population and dwelling counts (13): Population, 2021 [1]',
    'GEO', 'DGUID',
    'Population and dwelling counts (13): Land area in square kilometres, 2021 [10]'
]].rename(columns={
    'Population and dwelling counts (13): Population, 2021 [1]': 'Population',
    'Population and dwelling counts (13): Land area in square kilometres, 2021 [10]': 'Land area (km2)'
})

# === Merge Population with Geometry ===
gdf = gdf.merge(pop_df, on='DGUID', how='left')


gdf['city_class'] = gdf['Population'].apply(classify_city)

# === Create Centroids (use representative_point() if needed for polygons) ===
points = gdf.copy()
points['geometry'] = points['geometry'].centroid  # Use representative_point() if polygons are concave
points = reproject_shapefile(points, TARGET_CRS)

# === Export city shapefile(center points)  ===
# export_points_by_class(points, ['Major City'], output_base=output_shapefile, filename="major_cities.shp")
# export_points_by_class(points, ['Small City'], output_base=output_shapefile, filename="secondary_cities.shp")
# export_points_by_class(points, ['Rural Center'], output_base=output_shapefile, filename="tertiary_cities.shp")
# export_points_by_class(points, ['Other'], output_base=output_shapefile, filename="other_cities.shp")
# export_points_by_class(points, ['Major City', 'Small City', 'Rural Center'], output_base=output_shapefile, filename="all_cities.shp")

# export_points_by_class(points, ['Rural Center'], output_base=output_shapefile, filename="tertiary_cities.shp")
export_points_by_class(points, ['Big City'], output_base=output_shapefile, filename="big_cities.shp")
# === Export city polygons  ===
# gdf[gdf.Population >= 25_000].to_file(os.path.join(output_shapefile, "major_cities_polygon.shp"))
# gdf[(gdf.Population >= 10_000) & (gdf.Population < 25_000)].to_file(os.path.join(output_shapefile, "secondary_cities_polygon.shp"))
# gdf[(gdf.Population < 10_000) & (gdf.Population >= 100)].to_file(os.path.join(output_shapefile, "tertiary_cities_polygon.shp"))





for name, filename in CITY_CLASSES.items():
    print(f"📍 Processing {name} cities...")

    # Load and reproject
    gdf = gpd.read_file(os.path.join(output_shapefile, filename))
    gdf = reproject_shapefile(gdf, TARGET_CRS)

    # Rasterize
    transform, raster = rasterize_points(gdf, pixel_size=NEW_RESOLUTION, burn_value=1, data_type='uint8')

    # Save binary raster
    # raster_path = os.path.join(output_raster, f"{name}_cities_raster.tif")
    # save_raster(raster_path, raster, out_meta_gen(raster, transform=transform, target_crs=TARGET_CRS))

    # Compute distance transform
    distance = compute_distance(raster, transform)

    distance_path = os.path.join(output_raster, f"{name}_cities_raster_distance.tif")
    save_raster(distance_path, distance, out_meta_gen(distance, transform=transform, data_type='float32', target_crs=TARGET_CRS))