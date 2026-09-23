import argparse
import xarray as xr
import pandas as pd
import dask.array as da
import numpy as np
import os
import sys
from dask.diagnostics import ProgressBar


# cd /Can-LUC-Dynamics/applications/trend_analysis/01_area_extraction/
# python extract_area_stats.py --resolution 30


etl_jobs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "etl_jobs"))

if etl_jobs_dir not in sys.path:
    sys.path.insert(0, etl_jobs_dir)

from CONFIG import ZARR_PATH, ZARR_PATH_30M


def process_variable(ds, var_name, valid_pruids, resolution):
    all_yearly_results = []
    
    import dask
    dask.config.set(scheduler='threads')

    # Hardcode the known valid years for each dataset so we don't waste 80 seconds computing empty space
    valid_years = {
        'lulc': [2000, 2005, 2010, 2015, 2020],
        'lulc_nrcan': [2010, 2015, 2020],
        'lulc_aci': list(range(2011, 2026)),
        'lulc_copernicus': list(range(2015, 2020)),
        # Left commented out previously, which silently made Esri the one
        # product scanned across all 18 cube years instead of its own 9 --
        # nine full-cube reads of empty space, at 30 m roughly 35 GB each.
        'lulc_esri': list(range(2017, 2026)),
    }



    for current_year in ds.time.values:
        if var_name in valid_years and int(current_year) not in valid_years[var_name]:
            print(f"\n   -> Skipping Year: {current_year} (No data for {var_name})")
            continue
            
        print(f"\n   -> Processing Year: {current_year}")
        
        # 1. Isolate the data lazily and extract the raw Dask arrays
        ds_year = ds.sel(time=current_year)
        da_lulc = ds_year[var_name].data 
        da_prov = ds_year['province'].data
        
        # 2. Remove negative nodata (-9999) because bincount only accepts positive integers.
        # We remap -9999 to 99 so it gets safely collected in a dummy bucket we can ignore.
        da_lulc_safe = da.where(da_lulc == -9999, 99, da_lulc)
        
        # 3. Combine Province and LULC into a single unique integer identifier
        # Example: Province 35 (Ontario), LULC class 3 -> 3503
        combined = (da_prov.astype(np.int32) * 100) + da_lulc_safe.astype(np.int32)
        
        # 4. Bincount automatically tallies occurrences instantly across all chunks
        # Max theoretical code is Nunavut(62) + dummy LULC(99) = 6299. Minlength 6500 covers it.
        with ProgressBar():
            counts = da.bincount(combined.ravel(), minlength=6500).compute()
            
        # 5. Decode the bincount array back into readable Pandas rows
        records = []
        for prov in valid_pruids:
            # Classes are 0-7. NOTE: class 6 (ACI greenhouses) is OTHER --
            # it is emitted here as its own row because that is what the cube
            # stores, but anything aggregating these rows must add class 6
            # into class 7. See the TODO in
            # etl_jobs/2_zarr_compilation/01_load_categorical_to_zarr.py.
            for lulc_class in range(8):
                code = (prov * 100) + lulc_class
                pixel_count = counts[code]
                if pixel_count > 0:
                    # Dynamic Hectare Conversion based on grid resolution
                    # 30m x 30m = 900 m^2 = 0.09 Hectares
                    # 100m x 100m = 10,000 m^2 = 1.0 Hectares
                    multiplier = 0.09 if resolution == 30 else 1.0
                    area_ha = pixel_count * multiplier
                    
                    records.append({
                        "Year": int(current_year),
                        "Province": prov,
                        "LULC_Product": var_name,
                        "LULC_Class": lulc_class,
                        "Pixel_Count": int(pixel_count),
                        "Area_Hectares": float(area_ha)
                    })
                    
        df_year = pd.DataFrame(records)
        all_yearly_results.append(df_year)
        
    return pd.concat(all_yearly_results, ignore_index=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract LULC Area Statistics")
    parser.add_argument("--resolution", type=int, choices=[100, 30], default=30)
    args = parser.parse_args()

    # Determine Zarr Path
    zarr_path = ZARR_PATH_30M if args.resolution == 30 else ZARR_PATH
    
    print(f"Opening Datacube: {zarr_path}")
    # mask_and_scale=False is CRITICAL for preventing out-of-memory float64 cast
    ds = xr.open_zarr(zarr_path, mask_and_scale=False)
    
    valid_pruids = [10, 11, 12, 13, 24, 35, 46, 47, 48, 59, 60, 61, 62]
    
    # We process all satellite variables sequentially in a single run!
    target_vars = ['lulc', 'lulc_aci', 'lulc_nrcan', 'lulc_copernicus', 'lulc_esri']

    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    
    for var in target_vars:
        if var in ds.data_vars:
            print(f"\n==========================================")
            print(f"--- Extracting Stats for: {var.upper()} ---")
            print(f"==========================================")
            
            df_var = process_variable(ds, var, valid_pruids, args.resolution)
            
            # Save results specifically for this variable
            out_file = os.path.join(output_dir, f"area_stats_{var}_{args.resolution}m.csv")
            df_var.to_csv(out_file, index=False)
            print(f"\n-> Saved {out_file} successfully!")
        else:
            print(f"Skipping {var} (Not found in DataCube).")
            
    print("\nAll Area Extractions Completed Successfully.")
