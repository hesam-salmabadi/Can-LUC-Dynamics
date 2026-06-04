import pandas as pd
import numpy as np
import arviz as az
import os

# === 1. Configuration ===
URBAN_TRACE_DIR = './data/posterior_traces_urban_aafc_province'
AG_TRACE_DIR = './data/posterior_traces_ag_census_province'

OUTPUT_URBAN_CSV = './data/urban_model_coefficients.csv'
OUTPUT_AG_CSV = './data/ag_model_coefficients_census.csv'

province_codes = {
    10: "Newfoundland & Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia"
}

urban_records = []
ag_records = []

print("Starting coefficient extraction...")

# === 2. Loop Through Provinces ===
for code, name in province_codes.items():
    print(f"Processing {name}...")

    # ---------------------------------------------------
    # A. URBAN TRACES (Linear & Logistic)
    # ---------------------------------------------------
    actual_code = code
    if not os.path.exists(f"{URBAN_TRACE_DIR}/linear_trace_province_{code}.nc"):
        actual_code = float(code)

    urb_lin_file = f"{URBAN_TRACE_DIR}/linear_trace_province_{actual_code}.nc"
    urb_log_file = f"{URBAN_TRACE_DIR}/logistic_trace_province_{actual_code}.nc"
    urb_loglin_file = f"{URBAN_TRACE_DIR}/loglinear_trace_province_{actual_code}.nc"

    if os.path.exists(urb_lin_file) and os.path.exists(urb_log_file) and os.path.exists(urb_loglin_file):
        urban_row = {'province_code': code, 'province_name': name}
        
        # Extract Urban Linear (y = a + bx)
        post_urb_lin = az.from_netcdf(urb_lin_file).posterior
        urban_row['linear_a_mean'] = float(post_urb_lin['a'].mean())
        urban_row['linear_a_sd'] = float(post_urb_lin['a'].std())
        urban_row['linear_b_mean'] = float(post_urb_lin['b'].mean())
        urban_row['linear_b_sd'] = float(post_urb_lin['b'].std())
        
        # Extract Urban Logistic
        post_urb_log = az.from_netcdf(urb_log_file).posterior
        urban_row['logistic_cap_mean'] = float(post_urb_log['cap'].mean())
        urban_row['logistic_cap_sd'] = float(post_urb_log['cap'].std())
        
        urban_row['logistic_L_frac_mean'] = float(post_urb_log['L_frac'].mean())
        urban_row['logistic_K_frac_mean'] = float(post_urb_log['K_frac'].mean())
        
        urban_row['logistic_r_mean'] = float(post_urb_log['r'].mean())
        urban_row['logistic_r_sd'] = float(post_urb_log['r'].std())
        
        urban_row['logistic_t_mid_mean'] = float(post_urb_log['t_mid'].mean())
        urban_row['logistic_t_mid_sd'] = float(post_urb_log['t_mid'].std())
        
        # Extract Urban Log-Linear
        post_urb_loglin = az.from_netcdf(urb_loglin_file).posterior
        urban_row['loglinear_a_mean'] = float(post_urb_loglin['a'].mean())
        urban_row['loglinear_a_sd'] = float(post_urb_loglin['a'].std())
        urban_row['loglinear_b_mean'] = float(post_urb_loglin['b'].mean())
        urban_row['loglinear_b_sd'] = float(post_urb_loglin['b'].std())

        urban_records.append(urban_row)
    else:
        print(f"  -> Skipping Urban for {name}: Missing files.")

    # ---------------------------------------------------
    # B. AGRICULTURE TRACES (Linear & Asymptotic)
    # ---------------------------------------------------
    actual_code_ag = code
    if not os.path.exists(f"{AG_TRACE_DIR}/linear_trace_province_{code}.nc"):
        actual_code_ag = float(code)

    ag_lin_file = f"{AG_TRACE_DIR}/linear_trace_province_{actual_code_ag}.nc"
    ag_asymp_file = f"{AG_TRACE_DIR}/asymp_trace_province_{actual_code_ag}.nc"
    ag_loglin_file = f"{AG_TRACE_DIR}/loglinear_trace_province_{actual_code_ag}.nc"

    if os.path.exists(ag_lin_file) and os.path.exists(ag_asymp_file) and os.path.exists(ag_loglin_file):
        ag_row = {'province_code': code, 'province_name': name}
        
        # Extract Ag Linear (y = a + bx)
        post_ag_lin = az.from_netcdf(ag_lin_file).posterior
        ag_row['linear_a_mean'] = float(post_ag_lin['a'].mean())
        ag_row['linear_a_sd'] = float(post_ag_lin['a'].std())
        ag_row['linear_b_mean'] = float(post_ag_lin['b'].mean())
        ag_row['linear_b_sd'] = float(post_ag_lin['b'].std())
        
        # Extract Ag Asymptotic
        post_ag_asymp = az.from_netcdf(ag_asymp_file).posterior
        ag_row['asymp_y_inf_mean'] = float(post_ag_asymp['y_inf'].mean())
        ag_row['asymp_y_inf_sd'] = float(post_ag_asymp['y_inf'].std())
        
        ag_row['asymp_delta_mean'] = float(post_ag_asymp['delta'].mean())
        ag_row['asymp_delta_sd'] = float(post_ag_asymp['delta'].std())
        
        ag_row['asymp_lambda_mean'] = float(post_ag_asymp['lambda'].mean())
        ag_row['asymp_lambda_sd'] = float(post_ag_asymp['lambda'].std())
        
        # Extract Ag Log-Linear
        post_ag_loglin = az.from_netcdf(ag_loglin_file).posterior
        ag_row['loglinear_a_mean'] = float(post_ag_loglin['a'].mean())
        ag_row['loglinear_a_sd'] = float(post_ag_loglin['a'].std())
        ag_row['loglinear_b_mean'] = float(post_ag_loglin['b'].mean())
        ag_row['loglinear_b_sd'] = float(post_ag_loglin['b'].std())

        ag_records.append(ag_row)
    else:
        print(f"  -> Skipping Agriculture for {name}: Missing files.")

# === 3. Export to CSV ===
if urban_records:
    df_urban = pd.DataFrame(urban_records)
    df_urban.to_csv(OUTPUT_URBAN_CSV, index=False)
    print(f"\nSaved Urban coefficients to {OUTPUT_URBAN_CSV}")

if ag_records:
    df_ag = pd.DataFrame(ag_records)
    df_ag.to_csv(OUTPUT_AG_CSV, index=False)
    print(f"Saved Agriculture coefficients to {OUTPUT_AG_CSV}")

print("Extraction complete!")