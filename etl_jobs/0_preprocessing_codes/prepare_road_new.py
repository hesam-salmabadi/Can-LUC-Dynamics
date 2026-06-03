import os
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import features
from scipy.ndimage import distance_transform_edt
from rasterio.crs import CRS



# === Helper Functions ===
def classify_road_type(row):
    roadclass = row['ROADCLASS']
    pav = str(row['PAVSTATUS']).lower()
    is_major = roadclass in ['Freeway', 'Expressway / Highway','Expressway', 'Highway', 'Expressway /Highway', 'Expressway/ Highway', 'Expressway/Highway']
    is_paved = pav == 'paved'
    return pd.Series({'IS_MAJOR_ROAD': int(is_major), 'IS_PAVED_ROAD': int(is_paved)})


def save_filtered_roads(roads, column, value, output_path, output_name):
    filtered = roads[roads[column] == value]
    out_path = os.path.join(output_path, f"{output_name}.shp")
    filtered.to_file(out_path)
    return filtered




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




def read_roads(folder_path, province_code):
    pattern = os.path.join(
        folder_path,
        f"NRN_RRN_{province_code}_SHAPE",
        f"NRN_{province_code}_*_SHAPE_en",
        "*_ROADSEG.shp"
    )
    shp = glob.glob(pattern)[0]
    return gpd.read_file(shp)





    # === Paths ===
main_folder = "/Volumes/Expansion/AGR_data/data/raw/National_road_netwrok_merged/statcan/"
shapefile_path = "lrnf000r23a_e/lrnf000r23a_e.shp"
output_folder_shp = "/Volumes/Expansion/AGR_data/data/raw/National_road_netwrok_merged/statcan/sub_shp" 
output_folder_tiff = "/Volumes/Expansion/AGR_data/data/raw/National_road_netwrok_merged/statcan/sub_tiff" 



# Helper function to get reference crs and meta
def get_target_crs(ref_tiff_path: str) -> CRS:
    """
    Reads the CRS from a reference TIFF and returns it as a CRS.from_proj4() object.

    Parameters:
        ref_tiff_path (str): Path to the reference GeoTIFF.

    Returns:
        CRS: A CRS object initialized using CRS.from_proj4(...).
    """
    with rasterio.open(ref_tiff_path) as src:
        proj4_str = src.crs.to_proj4()
        return CRS.from_proj4(proj4_str)



# === Constants ===
TARGET_CRS = CRS.from_string(
    "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
)



ROAD_CLASSES = {
    "major": 'major_roads.shp',
    "paved": 'paved_roads.shp'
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

def compute_distance(binary_raster, transform):
    inverted = 1 - binary_raster
    dist = distance_transform_edt(inverted) * transform.a
    return dist





# ===============================
# 1️⃣ Read original shapefile
# ===============================
gdf = gpd.read_file(os.path.join(main_folder, shapefile_path))
gdf  = reproject_shapefile(gdf, TARGET_CRS)
gdf.to_file(os.path.join(output_folder_shp, "all_roads.shp"))

# ===============================
# 2️⃣ Define categories
# ===============================

major_roads = [
    'HWY',     # Highway
    'AUT',     # Autoroute (French highway)
    'FWY',     # Freeway
    'EXPY',    # Expressway
    'TRUNK',   # Trunk (major inter-city road)
    'BYPASS',  # By-pass (road bypassing town center)
    'PKY',     # Parkway
    ]

secondary_roads = [
    'RD',      # Road
    'RANG',    # Rang (Quebec rural range road)
    'RG',      # Range (Prairie rural range road)
    'SIDERD',  # Sideroad (rural concession road)
    'LINE',    # Line (township boundary road)
    'TLINE',   # Townline (road along town boundary)
    'CONC',    # Concession (Ontario rural concession road)
    'CH',      # Chemin (French for road, often rural)
    'MONTÉE'   # Montée (Quebec rural ascending road)
    'RTE',     # Route (English)
    'ROUTE'    # Route (French)
]

excluded_types = [
    'BOUL', 'AVE', 'AV', 'ST', 'DR', 'LANE', 'CRT', 'WAY', 'RUE',
    'CLOSE', 'CRES', 'GATE', 'PLACE', 'PL', 'CIR', 'GDNS',
    'GREEN', 'TERR', 'PASS', 'SQ', 'GROVE', 'BAY', 'CÔTE',
    'TSSE', 'COMMON', 'MANOR', 'IMP', 'ESTATE', 'GLEN',
    'COVE', 'FRONT', 'VIEW', 'RISE', 'DOWNS', 'VILLAS',
    'ALLEY', 'PATH', 'RIDGE', 'MEWS', 'MALL', 'ROW',
    'LOOP', 'CTR', 'PARADE', 'WALK', 'MTN', 'KEY',
    'ISLAND', 'CAPE', 'CHASE', 'MEADOW', 'QUAI',
    'BEND', 'WHARF', 'WYND', 'ACRES', 'COURS',
    'COUR', 'BRGE', 'DIVERS', 'POINTE', 'QUAY',
    'PTWAY', 'PLAZA', 'END', 'HGHLDS', 'CREST',
    'LANEWY', 'VOIE', 'WOOD', 'REACH', 'HAVEN',
    'BROOK', 'BEACH', 'LKOUT', 'ESPL', 'ÎLE',
    'VISTA', 'VALE', 'FARM', 'PLAT', 'GLADE',
    'INLET', 'PORT', 'TRACE', 'PARC', 'RUIS',
    'CDS', 'DALE', 'TRNABT', 'ORCH', 'MAZE',
    'KNOLL', 'CARREF', 'LMTS', 'BYWAY',
    'FOREST', 'FIELD', 'PINES', 'ABBEY', 'CROFT', 'C'
]

# ===============================
# 3️⃣ Create subsets
# ===============================
gdf_major = gdf[gdf['TYPE'].isin(major_roads)]
gdf_major = reproject_shapefile(gdf_major, TARGET_CRS)

gdf_secondary = gdf[gdf['TYPE'].isin(secondary_roads)]
gdf_secondary = reproject_shapefile(gdf_secondary, TARGET_CRS)

gdf_excluded = gdf[gdf['TYPE'].isin(excluded_types)]
gdf_excluded = reproject_shapefile(gdf_excluded, TARGET_CRS)







# ===============================
# 4️⃣ Save new shapefiles
# ===============================

os.makedirs(output_folder_shp, exist_ok=True)

gdf_major.to_file(os.path.join(output_folder_shp, "major_roads.shp"))
gdf_secondary.to_file(os.path.join(output_folder_shp, "secondary_roads.shp"))
gdf_excluded.to_file(os.path.join(output_folder_shp, "excluded_roads.shp"))

print("✅ Shapefiles created successfully.")





ROAD_CLASSES = {
    "major": os.path.join(output_folder_shp, "major_roads.shp"),
    # "paved": os.path.join(output_folder_shp, "secondary_roads.shp"),
    # 'roads': os.path.join(output_folder_shp, "all_roads.shp")
}

output_path_raster = "/Volumes/Expansion/AGR_data/data/proc/inputs/continuous"

for name, gdf_name in ROAD_CLASSES.items():
    gdf = gpd.read_file(gdf_name)
    gdf = reproject_shapefile(gdf, TARGET_CRS)

    transform, raster = rasterize_points(gdf, pixel_size=NEW_RESOLUTION, burn_value=1, data_type= 'uint8')
    out_meta = out_meta_gen(raster, transform, TARGET_CRS,  data_type = 'float32')
    distance_path = os.path.join(output_path_raster, f"{name}_distance.tif")
    distance_raster = compute_distance(raster, transform)
    save_raster(distance_path, distance_raster, out_meta)