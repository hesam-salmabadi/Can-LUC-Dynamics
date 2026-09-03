import argparse
import pandas as pd
import glob
import os

def process_census_data(input_folder, output_csv, resolution):
    # Standard mapping for province codes
    province_codes = {
        "Newfoundland and Labrador": 10, "Prince Edward Island": 11, 
        "Nova Scotia": 12, "New Brunswick": 13, 
        "Quebec": 24, "Ontario": 35, 
        "Manitoba": 46, "Saskatchewan": 47, 
        "Alberta": 48, "British Columbia": 59, 
        "Yukon": 60, "Northwest Territories": 61, "Nunavut": 62
    }

    all_records = []
    
    # Grab all census csvs in the target folder
    csv_files = glob.glob(os.path.join(input_folder, "census_agr_*.csv"))
    print(f"Found {len(csv_files)} census datasets in {input_folder}")
    
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        print(f"\nProcessing {filename}...")
        df_census = pd.read_csv(csv_file)
        
        # Determine the "LULC_Product" name based on the filename
        # e.g. "census_agr_cropland.csv" -> "census_agr_cropland"
        product_name = filename.replace('.csv', '')
        
        # Clean and map
        df_census['Province'] = df_census['GEO'].map(province_codes)
        df_census['Year'] = df_census['REF_DATE']
        df_census['Area_Hectares'] = pd.to_numeric(df_census['VALUE'], errors='coerce')
        
        # Drop rows where we have no data or province didn't map
        df_census = df_census.dropna(subset=['Area_Hectares', 'Province'])
        
        # Build the standardized columns to perfectly match `extract_area_stats.py`
        df_census['LULC_Product'] = product_name
        
        # Map specific census files to the equivalent Satellite LULC Code.
        # census_agr_tame (Tame/Seeded Pasture) maps to 0, not 1: the satellite
        # side folded ACI 122 (Pasture/Forages) into Cropland on 2026-09-03, so
        # Cropland (0) is now the only class that means "agriculture" on either
        # side. Satellite class 1 (Grassland) is unmanaged/native land cover
        # with no Census agriculture equivalent -- do not map anything to it.
        file_to_class = {
            "census_agr_cropland": 0,
            "census_agr_summerfallow": 0,
            "census_agr_tame": 0,
            "census_agr_other": pd.NA  # Leaves it blank for unclassified
        }
        
        # Assign the code and cast to a pandas nullable Integer ('Int64')
        df_census['LULC_Class'] = df_census['LULC_Product'].map(file_to_class).astype('Int64')
        
        df_census['Province'] = df_census['Province'].astype(int)
        df_census['Year'] = df_census['Year'].astype(int)
        
        # Dynamic back-calculation of Pixel_Count based on target resolution
        # 30m resolution = 0.09 Hectares/pixel
        # 100m resolution = 1.0 Hectares/pixel
        divisor = 0.09 if resolution == 30 else 1.0
        df_census['Pixel_Count'] = (df_census['Area_Hectares'] / divisor).astype(int)
        
        # Reorder to the standard format
        final_cols = ['Year', 'Province', 'LULC_Product', 'LULC_Class', 'Pixel_Count', 'Area_Hectares']
        all_records.append(df_census[final_cols])
        
    if len(all_records) > 0:
        final_df = pd.concat(all_records, ignore_index=True)
        final_df = final_df.sort_values(by=['LULC_Product', 'Province', 'Year'])
        
        # Save to the standardized outputs folder
        final_df.to_csv(output_csv, index=False)
        print(f"\n==========================================")
        print(f"-> Saved consolidated census data to {output_csv}!")
        print(f"==========================================")
    else:
        print("No valid census data found to process.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Census Area Statistics")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=30)
    args = parser.parse_args()

    input_folder = "../data/census"
    output_csv = f"outputs/area_stats_census_agr_{args.resolution}m.csv"
    
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    process_census_data(input_folder, output_csv, args.resolution)
