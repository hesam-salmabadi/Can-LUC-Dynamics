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
continuous_files_map = {
    # '/Volumes/Expansion/AGR_data/data/raw/landform/canada/Geomorphons 90m_2.tif': 'landform.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/National_road_netwrok_merged/distance_raster/roads_distance.tif': 'distance_to_roads_all.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/global_population_density/Global_2020_PopulationDensity30sec_GPWv4.tiff': 'population_density.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/DEM/dem_canada_full.tif': 'dem.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/bedrock/depth_to_bedrock_canada_100m/depth_to_bedrock_canada_100m.tif': 'bedrock_depth.tif',
    
    # # Soil Variables
    # '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/BD_predicted/BD_Weighted_Average_0_60cm_Windowed.tif': 'soil_bulk_density_0_60cm.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/BD_predicted/BD_Weighted_Average_0_100cm_Windowed.tif': 'soil_bulk_density_0_100cm.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/CEC_predicted/CEC_Weighted_Average_0_60cm_Windowed.tif': 'soil_cec_0_60cm.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/CEC_predicted/CEC_Weighted_Average_0_100cm_Windowed.tif': 'soil_cec_0_100cm.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/Clay_predicted/Clay_Weighted_Average_0_60cm_Windowed.tif': 'soil_clay_0_60cm.tif',
    # '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/Clay_predicted/Clay_Weighted_Average_0_100cm_Windowed.tif': 'soil_clay_0_100cm.tif',
    '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/pHCACL2_predicted/pHCACL2_Weighted_Average_0_60cm_Windowed.tif': 'soil_ph_0_60cm.tif',
    '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/pHCACL2_predicted/pHCACL2_Weighted_Average_0_100cm_Windowed.tif': 'soil_ph_0_100cm.tif',
    '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/Sand_predicted/Sand_Weighted_Average_0_60cm_Windowed.tif': 'soil_sand_0_60cm.tif',
    '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/Sand_predicted/Sand_Weighted_Average_0_100cm_Windowed.tif': 'soil_sand_0_100cm.tif',
    '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/SOC_predicted/SOC_Weighted_Average_0_60cm_Windowed.tif': 'soil_soc_0_60cm.tif',
    '/Volumes/Expansion/AGR_data/data/raw/gridded_soils_canada/SOC_predicted/SOC_Weighted_Average_0_100cm_Windowed.tif': 'soil_soc_0_100cm.tif',
    
    # City Distances
    '/Volumes/Expansion/AGR_data/data/raw/residential/rasters/big_cities_raster_distance.tif': 'distance_to_cities_big.tif',
    '/Volumes/Expansion/AGR_data/data/raw/residential/rasters/tertiary_cities_raster_distance.tif': 'distance_to_cities_tertiary.tif'
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align continuous data to Master Grid")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=100,
                        help="Spatial resolution of the output data (e.g., 100 or 30)")
    args = parser.parse_args()

    RESOLUTION = str(args.resolution)

    # 2. Setup File Paths dynamically based on resolution
    if args.resolution == 100:
        output_dir = "/Volumes/Expansion/AGR_data/data/proc/inputs/continuous"
    else:
        output_dir = f"/Volumes/Expansion/AGR_data/data/proc/inputs/continuous_{args.resolution}m"
        
    os.makedirs(output_dir, exist_ok=True)

    # 4. Process the Files Loop
    for raw_path, clean_name in continuous_files_map.items():
        
        # The input path is directly from the dictionary key
        in_path = raw_path
        
        # The output path joins your target directory with the new clean name
        out_path = os.path.join(output_dir, clean_name)
        
        print(f"Aligning {clean_name} to Master Grid at {RESOLUTION}m...")
        
        # Construct the gdalwarp command
        gdal_cmd = [
            "gdalwarp",
            "-t_srs", TARGET_CRS,                  
            "-te", *MASTER_EXTENT,                 
            "-tr", RESOLUTION, RESOLUTION,         
            "-r", "bilinear",                      # Correct for continuous data!
            "-ot", "Float32",
            "-dstnodata", "-9999",                 
            "-co", "COMPRESS=LZW",                 
            "-co", "PREDICTOR=3",                  
            "-co", "TILED=YES",                   
            "-co", "BIGTIFF=YES",
            "-overwrite",
            in_path,
            out_path
        ]
        
        # Execute the command
        subprocess.run(gdal_cmd, check=True)

    print(f"All continuous files successfully aligned to the Master Grid at {RESOLUTION}m.")