import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import warnings
import arviz as az
import os

# Create a directory to keep your workspace clean
os.makedirs("./data/posterior_traces", exist_ok=True)

# Suppress PyMC tuning warnings to keep the console clean
warnings.filterwarnings('ignore')

# === 1. Configuration ===
csv_path = './data/lulc_area_by_province_year.csv'
target_lulc_class = 1  # Urban

province_codes = {
    10: "Newfoundland and Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia", 
    60: "Yukon", 61: "Northwest Territories", 62: "Nunavut"
}

# --- 2. Load Data ---
print("Loading data...")
df = pd.read_csv(csv_path)
df['province_name'] = df['province'].map(province_codes)
df_urban = df[df['lulc'] == target_lulc_class].sort_values(by=['province_name', 'time'])
df_urban = df_urban[df_urban['time'] >= 2010]  # Filter out rows before 2010 for better modeling

print(df_urban.head())  # Quick check to ensure data loaded correctly
# --- 3. Prepare the Plot Grid ---
fig, axes = plt.subplots(nrows=4, ncols=4, figsize=(20, 16), sharex=True)
axes = axes.flatten()

year_grid = np.arange(2010, 2075) # Forecasting out to 2074
xg = year_grid - 2010

# --- 4. Main Loop: Fit and Plot per Province ---
for i, (code, name) in enumerate(province_codes.items()):
    ax = axes[i]
    print(f"\n[{i+1}/13] Processing {name}...")
    
    prov_data = df_urban[df_urban['province_name'] == name]
    
    # Check if the province actually has urban data to model
    if prov_data.empty or prov_data['area_hectares'].max() == 0:
        print(f"  -> Skipping {name}: No urban area data.")
        ax.text(0.5, 0.5, 'No Urban Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(name, fontweight='bold')
        continue

    # Prepare Data for PyMC
    y_raw = prov_data['area_hectares'].astype(float).values
    years = prov_data['time'].astype(int).values
    x = years - 2010
    span = max(1.0, y_raw.max() - y_raw.min())

    cap_mu = 1.5 * y_raw.max()
    cap_sd = 0.3 * cap_mu
    eps = 1e-6
    y_frac = np.clip(y_raw / cap_mu, eps, 1-eps)

    # --- LOGISTIC MODEL ---
    print("  -> Fitting Logistic Model...")
    with pm.Model() as logit_model:
        cap = pm.Normal("cap", mu=cap_mu, sigma=cap_sd)
        logit_L = pm.Normal("logit_L", mu=np.log(0.01/0.99), sigma=1.0)
        logit_K = pm.Normal("logit_K", mu=np.log(0.90/0.10), sigma=1.0)
        L = pm.Deterministic("L_frac", pm.math.sigmoid(logit_L))
        K = pm.Deterministic("K_frac", pm.math.sigmoid(logit_K))
        r = pm.HalfNormal("r", sigma=1.0)
        t_mid = pm.Normal("t_mid", mu=0.0, sigma=1.0)
        mu_frac = L + (K - L) / (1.0 + pm.math.exp(-r * (x - t_mid)))
        nu = pm.Exponential("nu", lam=1/30)
        sigma = pm.HalfNormal("sigma_frac", sigma=0.03)
        y_obs = pm.StudentT("y_obs", nu=nu, mu=mu_frac, sigma=sigma, observed=y_frac)
        
        idata_urban_logit = pm.sample(2000, tune=2500, chains=4, target_accept=0.97,
                                      random_seed=42, progressbar=False)
        
    # SAVE THE LOGISTIC POSTERIOR
    trace_path_log = f"./data/posterior_traces/logistic_trace_prov_{code}.nc"
    az.to_netcdf(idata_urban_logit, trace_path_log)
    print(f"     Saved {trace_path_log}")

    # Extract Posterior Samples & Forecast (Logistic)
    post_log = idata_urban_logit.posterior
    L_s = post_log["L_frac"].values.reshape(-1, 1)
    K_s = post_log["K_frac"].values.reshape(-1, 1)
    r_s = post_log["r"].values.reshape(-1, 1)
    tmid_s = post_log["t_mid"].values.reshape(-1, 1)
    cap_s = post_log["cap"].values.reshape(-1, 1)
    
    mu_g_frac = L_s + (K_s - L_s) / (1.0 + np.exp(-r_s * (xg.reshape(1, -1) - tmid_s)))
    mu_pred_logistic = mu_g_frac * cap_s
    
    # Calculate Mean and 94% HDI (Highest Density Interval) bounds
    log_mean = np.mean(mu_pred_logistic, axis=0)
    log_lower, log_upper = np.percentile(mu_pred_logistic, [3, 97], axis=0)



    # --- LINEAR MODEL ---
    print("  -> Fitting Linear Model...")
    with pm.Model() as lin_model:
        a = pm.Normal("a", mu=y_raw.mean(), sigma=2*span)
        b = pm.Normal("b", mu=0.0, sigma=span)
        sigma = pm.HalfNormal("sigma", sigma=span/5)
        # mu = a + b * x
        mu = pm.math.exp(a + b * x)
        y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_raw)
        
        idata_urban_linear = pm.sample(2000, tune=2000, chains=4, target_accept=0.97,
                                       random_seed=11, progressbar=False)
        
    # SAVE THE LINEAR POSTERIOR
    trace_path_lin = f"./data/posterior_traces/linear_trace_prov_{code}.nc"
    az.to_netcdf(idata_urban_linear, trace_path_lin)
    print(f"     Saved {trace_path_lin}")

    # Extract Posterior Samples & Forecast (Linear)
    post_lin = idata_urban_linear.posterior
    a_s = post_lin["a"].values.reshape(-1, 1)
    b_s = post_lin["b"].values.reshape(-1, 1)
    mu_pred_linear = a_s + b_s * xg
    
    # Calculate Mean and 94% HDI
    lin_mean = np.mean(mu_pred_linear, axis=0)
    lin_lower, lin_upper = np.percentile(mu_pred_linear, [3, 97], axis=0)





    # --- LOG-LINEAR MODEL ---
    print("  -> Fitting Log-Linear Model...")
    with pm.Model() as lin_model:
        a = pm.Normal("a", mu=np.log(y_raw.mean()), sigma=1.0)
        b = pm.Normal("b", mu=0.0, sigma=0.2)
        sigma = pm.HalfNormal("sigma", sigma=0.2)

        mu_log = a + b * x

        y_obs = pm.LogNormal("y_obs", mu=mu_log, sigma=sigma, observed=y_raw)
        
        idata_urban_log_linear = pm.sample(2000, tune=2000, chains=4, target_accept=0.97,
                                       random_seed=11, progressbar=False)
        
    # SAVE THE LOG-LINEAR POSTERIOR
    trace_path_lin = f"./data/posterior_traces/loglinear_trace_prov_{code}.nc"
    az.to_netcdf(idata_urban_log_linear, trace_path_lin)
    print(f"     Saved {trace_path_lin}")

    # Extract Posterior Samples & Forecast (Log-Linear)
    post_lin = idata_urban_log_linear.posterior
    a_s = post_lin["a"].values.reshape(-1, 1)
    b_s = post_lin["b"].values.reshape(-1, 1)
    mu_pred_log_linear = np.exp(a_s + b_s * xg.reshape(1, -1))
    
    # Calculate Mean and 94% HDI
    log_lin_mean = np.mean(mu_pred_log_linear, axis=0)
    log_lin_lower, log_lin_upper = np.percentile(mu_pred_log_linear, [3, 97], axis=0)






    # # --- PLOTTING FOR THIS PROVINCE ---
    # # 1. Plot Predictive Bounds (94% HDI)
    # ax.fill_between(year_grid, log_lower, log_upper, color='blue', alpha=0.2, label='Logistic 94% HDI')
    # ax.fill_between(year_grid, lin_lower, lin_upper, color='orange', alpha=0.2, label='Linear 94% HDI')
    
    # # 2. Plot Predictive Means
    # ax.plot(year_grid, log_mean, color='blue', linewidth=2, label='Logistic Mean')
    # ax.plot(year_grid, lin_mean, color='orange', linewidth=2, linestyle='--', label='Linear Mean')
    
    # # 3. Plot Actual Observed Data
    # ax.scatter(years, y_raw, color='black', zorder=5, s=20, label='Observed Data')

    # # Formatting
    # ax.set_title(name, fontsize=12, fontweight='bold')
    # ax.grid(True, linestyle='--', alpha=0.5)
    # if i % 4 == 0:
    #     ax.set_ylabel('Urban Area (Hectares)')
    
    # # Add legend only to the first plot to avoid clutter
    # if i == 0:
    #     ax.legend(loc='upper left', fontsize=9)





    # --- PLOTTING FOR THIS PROVINCE ---
    # 1. Plot Predictive Bounds (94% HDI)
    ax.fill_between(year_grid, log_lower, log_upper, color='blue', alpha=0.2, label='Logistic 94% HDI')
    ax.fill_between(year_grid, log_lin_lower, log_lin_upper, color='orange', alpha=0.2, label='Log-Linear 94% HDI')
    
    # 2. Plot Predictive Means
    ax.plot(year_grid, log_mean, color='blue', linewidth=2, label='Logistic Mean')
    ax.plot(year_grid, log_lin_mean, color='orange', linewidth=2, linestyle='--', label='Log-Linear Mean')
    
    # 3. Plot Actual Observed Data
    ax.scatter(years, y_raw, color='black', zorder=5, s=20, label='Observed Data')

    # Formatting
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    if i % 4 == 0:
        ax.set_ylabel('Urban Area (Hectares)')
    
    if i == 0:
        ax.legend(loc='upper left', fontsize=9)

# --- 5. Clean Up and Display ---
# Hide empty subplots
for j in range(13, 16):
    fig.delaxes(axes[j])

fig.suptitle('Bayesian Forecast of Urban Area Expansion by Province (Linear vs Logistic)', fontsize=18, y=0.98)
plt.tight_layout()

print("\nSaving final plot...")
plt.savefig('./figs/urban_bayesian_forecast_by_province.png', dpi=300, bbox_inches='tight')
print("Complete! Plot saved as 'urban_bayesian_forecast_by_province.png'.")
plt.show()