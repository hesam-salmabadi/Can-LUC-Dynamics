import xarray as xr
import pandas as pd
import dask
from dask.diagnostics import ProgressBar

# === Configuration ===
zarr_path = "/Volumes/Expansion/AGR_data/data/proc/canada_lulc_100m_v4.zarr"
chunk_size_pixels = 2048

# --- 1. Load Zarr with Chunks ---
print("Opening Zarr dataset with Dask chunks...")
ds = xr.open_zarr(zarr_path, chunks={'time': 1, 'y': chunk_size_pixels, 'x': chunk_size_pixels})

all_yearly_results = []

# --- 2. Loop Through Each Year ---
for current_year in ds.time.values:
    # If your time is a datetime object, you might want to format the print string
    print(f"\n==========================================")
    print(f"--- Processing Year: {current_year} ---")
    print(f"==========================================")
    
    # Isolate the data for just this specific year
    ds_year = ds.sel(time=current_year)
    
    # Convert ONLY this single year to a Dask DataFrame
    df = ds_year[['lulc_nrcan', 'province']].to_dask_dataframe()
    
    # Clean the data
    # df = df.dropna(subset=['lulc', 'province'])

    df['lulc_nrcan'] = df['lulc_nrcan'].fillna(6)  # or 6 if you want a positive class
    # df['province'] = df['province'].fillna(-1)  # optional, if province can be NaN
    
    # Group by province and LULC (Notice we removed 'time' from the groupby)
    pixel_counts = df.groupby(['province', 'lulc_nrcan']).size()
    
    # Compute this year's data
    with ProgressBar():
        counts_computed = pixel_counts.compute()
        
    # Format the output for this year
    area_hectares = counts_computed * 1  # 1 pixel = 1 hectare at 100m resolution
    year_df = area_hectares.reset_index(name='area_hectares')
    
    # Add the year column back in manually so we know what data this is
    year_df['time'] = current_year
    
    # Store this year's dataframe in our list
    all_yearly_results.append(year_df)

# --- 3. Combine and Save ---
print("\nCombining all years and saving...")
# Concatenate all the individual year DataFrames into one big Pandas DataFrame
final_results_df = pd.concat(all_yearly_results, ignore_index=True)

# Save to CSV
final_results_df.to_csv('lulc_area_by_province_year_nrcan.csv', index=False)
print("Saved successfully to lulc_area_by_province_year_nrcan.csv!")