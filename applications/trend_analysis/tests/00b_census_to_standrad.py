import pandas as pd
import numpy as np

# --- 1. Configuration ---
input_census_csv = './data/census_agr_tame.csv'  # Replace with your downloaded census filename
output_csv = './data/census_area_by_province_year_tame.csv'

# Your province mapping
province_codes = {
    10: "Newfoundland and Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia", 
    60: "Yukon", 61: "Northwest Territories", 62: "Nunavut"
}

# Reverse the mapping to go from Name -> Code
name_to_code = {name: code for code, name in province_codes.items()}

# --- 2. Load and Transform Data ---
print("Loading Census data...")
df_census = pd.read_csv(input_census_csv)

# Create the 'province' column using the inverted dictionary
df_census['province'] = df_census['GEO'].map(name_to_code)

# Rename the time column
df_census['time'] = df_census['REF_DATE']

# Clean the 'VALUE' column to become 'area_hectares'
# pd.to_numeric with 'coerce' turns statcan's empty strings and ".." into NaN
df_census['area_hectares'] = pd.to_numeric(df_census['VALUE'], errors='coerce')

# Drop any rows where the area is NaN (missing data years)
df_census = df_census.dropna(subset=['area_hectares'])

# Create the LULC column and hardcode to 3.0 (Agriculture)
# Note: I am naming this 'lulc' to match your PyMC script's `df['lulc'] == target_lulc_class` filter.
df_census['lulc'] = 3.0 

# --- 3. Filter and Save ---
# Keep only the columns your downstream PyMC pipeline expects
final_cols = ['province', 'lulc', 'area_hectares', 'time']
df_final = df_census[final_cols]

# Sort chronologically and spatially just to be clean
df_final = df_final.sort_values(by=['province', 'time'])

print(f"Saving formatted data to {output_csv}...")
df_final.to_csv(output_csv, index=False)
print("Done. Ready for the Bayesian pipeline.")