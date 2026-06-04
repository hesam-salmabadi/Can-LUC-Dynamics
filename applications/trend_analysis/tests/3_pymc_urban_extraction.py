import pandas as pd
import numpy as np
import arviz as az
import os

# === 1. Configuration ===
START_YEAR = 2010
FORECAST_END_YEAR = 2075  # Set this to whichever future year you need
OUTPUT_CSV = './data/urban_area_predictions_master.csv'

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

print(f"Extracting predictions from {START_YEAR} to {FORECAST_END_YEAR}...")

# === 2. Loop Through Provinces and Extract Data ===
for code, name in province_codes.items():
    actual_code = code
    if not os.path.exists(f"./data/posterior_traces_urban_aafc_province/linear_trace_province_{code}.nc"):
        actual_code = float(code)

    logistic_file = f"./data/posterior_traces_urban_aafc_province/logistic_trace_province_{actual_code}.nc"
    linear_file = f"./data/posterior_traces_urban_aafc_province/linear_trace_province_{actual_code}.nc"
    loglin_file = f"./data/posterior_traces_urban_aafc_province/loglinear_trace_province_{actual_code}.nc"
    
    # Check if traces exist (handles skipping territories safely)
    if not os.path.exists(logistic_file) or not os.path.exists(linear_file) or not os.path.exists(loglin_file):
        print(f"  -> Skipping {name}: Missing trace files.")
        continue
        
    print(f"  -> Processing {name}...")

    # --- Extract Logistic Predictions ---
    idata_log = az.from_netcdf(logistic_file)
    post_log = idata_log.posterior
    
    L_s = post_log['L_frac'].values.flatten()[:, None]
    K_s = post_log['K_frac'].values.flatten()[:, None]
    r_s = post_log['r'].values.flatten()[:, None]
    tmid_s = post_log['t_mid'].values.flatten()[:, None]
    cap_s = post_log['cap'].values.flatten()[:, None]
    
    # Reconstruct the logistic curve
    mu_g_frac = L_s + (K_s - L_s) / (1.0 + np.exp(-r_s * (x_pred_2d - tmid_s)))
    mu_pred_log = mu_g_frac * cap_s
    
    log_mean = np.mean(mu_pred_log, axis=0)
    log_lower, log_upper = np.percentile(mu_pred_log, [3, 97], axis=0)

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
            'logistic_mean': round(log_mean[idx], 2),
            'logistic_lower_94hdi': round(log_lower[idx], 2),
            'logistic_upper_94hdi': round(log_upper[idx], 2),
            'loglinear_mean': round(loglin_mean[idx], 2),
            'loglinear_lower_94hdi': round(loglin_lower[idx], 2),
            'loglinear_upper_94hdi': round(loglin_upper[idx], 2)

        })

# === 3. Export to CSV ===
df_results = pd.DataFrame(all_predictions)
df_results.to_csv(OUTPUT_CSV, index=False)
print(f"\nSuccess! Master predictions saved to {OUTPUT_CSV}")