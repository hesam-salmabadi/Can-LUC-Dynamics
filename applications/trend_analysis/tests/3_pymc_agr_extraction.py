import pandas as pd
import numpy as np
import arviz as az
import os

# === 1. Configuration ===
START_YEAR = 2010         # MUST match the start year you used when training the PyMC model!
FORECAST_END_YEAR = 2075  # Set this to however far you want to predict
OUTPUT_CSV = './data/ag_area_predictions_master.csv'

province_codes = {
    10: "Newfoundland & Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia"
}

# Setup time variables
year_grid = np.arange(START_YEAR, FORECAST_END_YEAR + 1)
t0 = START_YEAR
x_pred = year_grid - t0
x_pred_2d = x_pred.reshape(1, -1)

# List to hold all rows before converting to a DataFrame
all_predictions = []

print(f"Extracting agricultural predictions from {START_YEAR} to {FORECAST_END_YEAR}...")

# === 2. Loop Through Provinces and Extract Data ===
for code, name in province_codes.items():
    actual_code = code
    if not os.path.exists(f"./data/posterior_traces_ag_aafc_province/linear_trace_province_{code}.nc"):
        actual_code = float(code)
        
    asymp_file = f"./data/posterior_traces_ag_aafc_province/asymp_trace_province_{actual_code}.nc"
    linear_file = f"./data/posterior_traces_ag_aafc_province/linear_trace_province_{actual_code}.nc"
    loglin_file = f"./data/posterior_traces_ag_aafc_province/loglinear_trace_province_{actual_code}.nc"
    
    # Check if traces exist
    if not os.path.exists(asymp_file) or not os.path.exists(linear_file) or not os.path.exists(loglin_file):
        print(f"  -> Skipping {name}: Missing trace files.")
        continue
        
    print(f"  -> Processing {name}...")

    # --- Extract Asymptotic Predictions ---
    idata_asymp = az.from_netcdf(asymp_file)
    post_asymp = idata_asymp.posterior
    
    y_inf_s = post_asymp['y_inf'].values.flatten()[:, None]
    delta_s = post_asymp['delta'].values.flatten()[:, None]
    lam_s = post_asymp['lambda'].values.flatten()[:, None]
    
    # Reconstruct the asymptotic curve
    mu_pred_asymp = y_inf_s + delta_s * np.exp(-lam_s * x_pred_2d)
    
    asymp_mean = np.mean(mu_pred_asymp, axis=0)
    asymp_lower, asymp_upper = np.percentile(mu_pred_asymp, [3, 97], axis=0)

    # --- Extract Linear Predictions ---
    idata_lin = az.from_netcdf(linear_file)
    post_lin = idata_lin.posterior
    
    a_s = post_lin['a'].values.flatten()[:, None]
    b_s = post_lin['b'].values.flatten()[:, None]
    
    # Reconstruct the linear curve
    mu_pred_lin = a_s + b_s * x_pred_2d
    
    lin_mean = np.mean(mu_pred_lin, axis=0)
    lin_lower, lin_upper = np.percentile(mu_pred_lin, [3, 97], axis=0)


    # --- Extract Log-Linear Predictions ---
    idata_loglin = az.from_netcdf(loglin_file)
    post_loglin = idata_loglin.posterior
    a_log_s = post_loglin['a'].values.flatten()[:, None]
    b_log_s = post_loglin['b'].values.flatten()[:, None]

    # Reconstruct the log-linear curve
    mu_pred_loglin = np.exp(a_log_s + b_log_s * x_pred_2d)
    loglin_mean = np.mean(mu_pred_loglin, axis=0)
    loglin_lower, loglin_upper = np.percentile(mu_pred_loglin, [3, 97], axis=0)


    # --- Store in Data Dictionary ---
    for idx, year in enumerate(year_grid):
        all_predictions.append({
            'province_code': code,
            'province_name': name,
            'year': year,
            'linear_mean': round(lin_mean[idx], 2),
            'linear_lower_94hdi': round(lin_lower[idx], 2),
            'linear_upper_94hdi': round(lin_upper[idx], 2),
            'asymptotic_mean': round(asymp_mean[idx], 2),
            'asymptotic_lower_94hdi': round(asymp_lower[idx], 2),
            'asymptotic_upper_94hdi': round(asymp_upper[idx], 2),
            'loglinear_mean': round(loglin_mean[idx], 2),
            'loglinear_lower_94hdi': round(loglin_lower[idx], 2),
            'loglinear_upper_94hdi': round(loglin_upper[idx], 2)

        })

# === 3. Export to CSV ===
df_results = pd.DataFrame(all_predictions)
df_results.to_csv(OUTPUT_CSV, index=False)
print(f"\nSuccess! Master predictions saved to {OUTPUT_CSV}")