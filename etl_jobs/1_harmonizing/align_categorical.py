import os
import subprocess
import argparse

# 1. Define Master Grid Parameters
TARGET_CRS = (
    "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
)

MASTER_EXTENT = [
    "-2723315.2711883797",  
    "258817.9488159753",    
    "3269229.0034364914",   
    "2906631.245786707"     
]

# 3. Dictionary Mapping: { "Raw_Absolute_Path" : "Clean_Unified_Name.tif" }
categorical_files_map = {
    # AAFC Land Use
    "/Volumes/Expansion/AGR_data/data/raw/aafc_landuse/reporjected_merged/AAFC2000.tif": "aafc_lulc_2000.tif",
    "/Volumes/Expansion/AGR_data/data/raw/aafc_landuse/reporjected_merged/AAFC2005.tif": "aafc_lulc_2005.tif",
    "/Volumes/Expansion/AGR_data/data/raw/aafc_landuse/reporjected_merged/AAFC2010.tif": "aafc_lulc_2010.tif",
    "/Volumes/Expansion/AGR_data/data/raw/aafc_landuse/reporjected_merged/AAFC2015.tif": "aafc_lulc_2015.tif",
    "/Volumes/Expansion/AGR_data/data/raw/aafc_landuse/reporjected_merged/AAFC2020.tif": "aafc_lulc_2020.tif",
    
    # NRCan Landcover
    "/Volumes/Expansion/AGR_data/data/raw/lulc_nrcan/landcover-2010-classification.tif": "nrcan_lulc_2010.tif",
    "/Volumes/Expansion/AGR_data/data/raw/lulc_nrcan/landcover-2015-classification.tif": "nrcan_lulc_2015.tif",
    "/Volumes/Expansion/AGR_data/data/raw/lulc_nrcan/landcover-2020-classification.tif": "nrcan_lulc_2020.tif",

    # Annual Crop Inventory from AAFC ------ ACI 30m (2011 - 2025)
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2011.tif": 'aafc_aci_2011.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2012.tif": 'aafc_aci_2012.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2013.tif": 'aafc_aci_2013.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2014.tif": 'aafc_aci_2014.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2015.tif": 'aafc_aci_2015.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2016.tif": 'aafc_aci_2016.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2017.tif": 'aafc_aci_2017.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2018.tif": 'aafc_aci_2018.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2019.tif": 'aafc_aci_2019.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2020.tif": 'aafc_aci_2020.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2021.tif": 'aafc_aci_2021.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2022.tif": 'aafc_aci_2022.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2023.tif": 'aafc_aci_2023.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2024.tif": 'aafc_aci_2024.tif',
    "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2025.tif": 'aafc_aci_2025.tif',

    # Copernicus Land Cover 100m
    "/Volumes/Expansion/AGR_data/data/raw/copernicus_LC/res_100m/PROBAV_LC100_global_v3.0.1_2015-base_Discrete-Classification-map_EPSG-4326.tif": "copernicus_lulc_2015.tif",
    "/Volumes/Expansion/AGR_data/data/raw/copernicus_LC/res_100m/PROBAV_LC100_global_v3.0.1_2016-conso_Discrete-Classification-map_EPSG-4326.tif": "copernicus_lulc_2016.tif",
    "/Volumes/Expansion/AGR_data/data/raw/copernicus_LC/res_100m/PROBAV_LC100_global_v3.0.1_2017-conso_Discrete-Classification-map_EPSG-4326.tif": "copernicus_lulc_2017.tif",
    "/Volumes/Expansion/AGR_data/data/raw/copernicus_LC/res_100m/PROBAV_LC100_global_v3.0.1_2018-conso_Discrete-Classification-map_EPSG-4326.tif": "copernicus_lulc_2018.tif",
    "/Volumes/Expansion/AGR_data/data/raw/copernicus_LC/res_100m/PROBAV_LC100_global_v3.0.1_2019-nrt_Discrete-Classification-map_EPSG-4326.tif": "copernicus_lulc_2019.tif",

    # ESRI 30m Land Cover (Canada Mask)
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2017.tif": "esri_lulc_2017.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2018.tif": "esri_lulc_2018.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2019.tif": "esri_lulc_2019.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2020.tif": "esri_lulc_2020.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2021.tif": "esri_lulc_2021.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2022.tif": "esri_lulc_2022.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2023.tif": "esri_lulc_2023.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2024.tif": "esri_lulc_2024.tif",
    "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask/esri_lulc_2025.tif": "esri_lulc_2025.tif",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align categorical data to Master Grid")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=100,
                        help="Spatial resolution of the output data (e.g., 100 or 30)")
    args = parser.parse_args()

    RESOLUTION = str(args.resolution)
    
    # 2. Setup File Paths dynamically based on resolution
    if args.resolution == 100:
        output_dir = "/Volumes/Expansion/AGR_data/data/proc/inputs/categorical"
    else:
        output_dir = f"/Volumes/Expansion/AGR_data/data/proc/inputs/categorical_{args.resolution}m"
        
    os.makedirs(output_dir, exist_ok=True)
    
    # 4. Process the Files Loop
    for raw_path, clean_name in categorical_files_map.items():
        if not os.path.exists(raw_path):
            print(f"Skipping {clean_name}: Raw file not found at {raw_path}")
            continue

        in_path = raw_path
        out_path = os.path.join(output_dir, clean_name)
        
        print(f"Aligning {clean_name} to Master Grid at {RESOLUTION}m...")
        
        # Construct the gdalwarp command for CATEGORICAL data
        gdal_cmd = [
            "gdalwarp",
            "-t_srs", TARGET_CRS,                  
            "-te", *MASTER_EXTENT,                 
            "-tr", RESOLUTION, RESOLUTION,         
            "-r", "near",                          # <-- Nearest neighbor for classes
            "-ot", "Int16",                        # <-- Match your Zarr int16 logic
            "-dstnodata", "-9999",                 
            "-co", "COMPRESS=LZW",                 
            "-co", "PREDICTOR=2",                  # <-- Predictor 2 for integers
            "-co", "TILED=YES",                   
            "-co", "BIGTIFF=YES",
            "-overwrite",
            in_path,
            out_path
        ]
        
        # Execute the command
        subprocess.run(gdal_cmd, check=True)

    print(f"All categorical files successfully aligned to the Master Grid at {RESOLUTION}m.")