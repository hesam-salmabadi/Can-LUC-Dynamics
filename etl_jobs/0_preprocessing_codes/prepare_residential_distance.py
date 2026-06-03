


import os
import geopandas as gpd
from rasterio.crs import CRS
import rasterio
from rasterio import features
import subprocess



# === Paths ===
output_shapefile = "/Volumes/Expansion/AGR_data/data/raw/residential/shapefiles"
output_raster = "/Volumes/Expansion/AGR_data/data/raw/residential/rasters"

# === Constants ===
TARGET_CRS = CRS.from_string(
    "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
)


CITY_CLASSES = {
    "major": "major_cities.shp", # above 25K
    "secondary": "secondary_cities.shp", # between 10K and 25K
    'big': "big_cities.shp", # above 10K (includes major and secondary)
    "tertiary": "tertiary_cities.shp", # between 100 and 10K (includes some rural centers)
    # "other": "other_cities.shp", # below 100 or unclassified (includes some rural centers and other small population centers)
    "all": "all_cities.shp" # above 100 (includes major, secondary, and some rural centers)
}

# Constants for rasterization
NEW_RESOLUTION = 100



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

    # Save temporary binary raster (required for GDAL proximity)
    temp_raster_path = os.path.join(output_raster, f"{name}_cities_tmp.tif")
    temp_meta = out_meta_gen(raster, transform=transform, target_crs=TARGET_CRS, data_type='uint8')
    save_raster(temp_raster_path, raster, temp_meta)

    # Output distance raster
    distance_path = os.path.join(output_raster, f"{name}_cities_raster_distance.tif")

    # Run GDAL proximity (memory efficient distance calculation)
    subprocess.run([
        "gdal_proximity.py",
        temp_raster_path,
        distance_path,
        "-distunits", "GEO"
    ], check=True)

    print(f"✅ Distance raster created: {distance_path}")

    # Remove temporary raster
    os.remove(temp_raster_path)