from pyproj import CRS

ZARR_PATH = "/Volumes/Expansion/AGR_data/data/proc/canada_lulc_100m_v4.zarr"
ZARR_PATH_30M = "/Volumes/Expansion/AGR_data/data/proc/canada_lulc_30m_v5.zarr"

BASE_DIR = "/Volumes/Expansion/AGR_data/data/proc/inputs/categorical"
BASE_DIR_30M = "/Volumes/Expansion/AGR_data/data/proc/inputs/categorical_30m"

TARGET_CRS = CRS.from_string(
    "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
)




# STAC Endpoints
NASA_STAC_URL = "https://cmr.earthdata.nasa.gov/stac/LPCLOUD"
PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Target Summer Window
GROWING_SEASON_START = "06-01"
GROWING_SEASON_END = "09-30"