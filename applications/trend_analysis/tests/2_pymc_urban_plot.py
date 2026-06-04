import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import arviz as az
import os

# === 1. Publication Aesthetics Configuration ===
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 10,
    'axes.linewidth': 1.0,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']
})

# Colorblind-friendly palette
COLOR_OBS = '#222222'      # Almost black for data
COLOR_LOG = '#377eb8'      # Blue for logistic S-curve
COLOR_LIN = '#ff7f00'      # Orange for linear

# === 2. Data Setup ===
csv_path = './data/lulc_area_by_province_year.csv'
target_lulc_class = 1  # Urban

# Only the 10 provinces we want to plot
province_codes = {
    10: "Newfoundland & Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia"
}

print("Loading raw data...")
df = pd.read_csv(csv_path)
df['province_name'] = df['province'].map(province_codes)
df_urban = df[df['lulc'] == target_lulc_class]
df_urban = df_urban[df_urban['time']>=2010]

# Setup time variables (Centered on 2015 for the Logistic model)
year_grid = np.arange(2010, 2050)
t0 = 2010
x_pred = year_grid - t0
x_pred_2d = x_pred.reshape(1, -1)

# Function to format Y-axis cleanly (e.g., 1,500,000 -> 1.5M)
def format_hectares(x, pos):
    if x >= 1e6:
        return f'{x*1e-6:g}M'
    elif x >= 1e3:
        return f'{x*1e-3:g}k'
    return f'{x:g}'

# === 3. Create the Figure ===
# 2x5 grid for a wide, full-page landscape layout
fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(18, 7))
axes = axes.flatten()

print("Processing posterior traces and plotting...")

def get_trace_file(prefix, code):
    path_int = f"./data/posterior_traces_urban_affc_provinces/{prefix}_trace_prov_{code}.nc"
    path_float = f"./data/posterior_traces_urban_affc_provinces/{prefix}_trace_prov_{float(code)}.nc"
    return path_int if os.path.exists(path_int) else path_float

for i, (code, name) in enumerate(province_codes.items()):
    ax = axes[i]
    prov_data = df_urban[df_urban['province_name'] == name].sort_values('time')
    
    years = prov_data['time'].astype(float).values
    y_raw = prov_data['area_hectares'].astype(float).values
    
    # Define file paths for the saved traces (handling both integer and float formatted province codes)
    logistic_file = get_trace_file("logistic", code)
    linear_file = get_trace_file("linear", code)
    loglinear_file = get_trace_file("loglinear", code)
    
    if not os.path.exists(logistic_file) or not os.path.exists(linear_file):
        ax.text(0.5, 0.5, 'Missing Trace Data', ha='center', va='center')
        ax.set_title(name)
        continue

    # --- Extract Logistic Posterior ---
    idata_log = az.from_netcdf(logistic_file)
    post_log = idata_log.posterior
    
    # Flatten across chains and draws
    L_s = post_log['L_frac'].values.flatten()[:, None]
    K_s = post_log['K_frac'].values.flatten()[:, None]
    r_s = post_log['r'].values.flatten()[:, None]
    tmid_s = post_log['t_mid'].values.flatten()[:, None]
    cap_s = post_log['cap'].values.flatten()[:, None]
    
    # Reconstruct the logistic curve using the correct formula
    mu_g_frac = L_s + (K_s - L_s) / (1.0 + np.exp(-r_s * (x_pred_2d - tmid_s)))
    mu_pred_log = mu_g_frac * cap_s
    
    log_mean = np.mean(mu_pred_log, axis=0)
    log_lower, log_upper = np.percentile(mu_pred_log, [3, 97], axis=0)

    # --- Extract Linear Posterior ---
    idata_lin = az.from_netcdf(linear_file)
    post_lin = idata_lin.posterior
    
    a_s = post_lin['a'].values.flatten()[:, None]
    b_s = post_lin['b'].values.flatten()[:, None]
    
    mu_pred_lin = a_s + b_s * x_pred_2d
    lin_mean = np.mean(mu_pred_lin, axis=0)
    lin_lower, lin_upper = np.percentile(mu_pred_lin, [3, 97], axis=0)


    # --- Extract Log-Linear Posterior ---
    idata_loglin = az.from_netcdf(loglinear_file)
    post_loglin = idata_loglin.posterior
    a_log_s = post_loglin['a'].values.flatten()[:, None]
    b_log_s = post_loglin['b'].values.flatten()[:, None]
    mu_pred_loglin = np.exp(a_log_s + b_log_s * x_pred_2d)
    loglin_mean = np.mean(mu_pred_loglin, axis=0)
    loglin_lower, loglin_upper = np.percentile(mu_pred_loglin, [3, 97], axis=0)

    # --- Plotting ---
    # Uncertainty bounds
    ax.fill_between(year_grid, lin_lower, lin_upper, color=COLOR_LIN, alpha=0.15, edgecolor='none')
    # ax.fill_between(year_grid, log_lower, log_upper, color=COLOR_LOG, alpha=0.25, edgecolor='none')
    # ax.fill_between(year_grid, loglin_lower, loglin_upper, color='orange', alpha=0.15, edgecolor='none')
    
    # Mean lines
    ax.plot(year_grid, lin_mean, color=COLOR_LIN, linewidth=2, linestyle='--')
    # ax.plot(year_grid, log_mean, color=COLOR_LOG, linewidth=2)
    # ax.plot(year_grid, loglin_mean, color='orange', linewidth=2, linestyle='--')
    
    # Observed dots
    ax.scatter(years, y_raw, color=COLOR_OBS, s=25, zorder=5, edgecolors='white', linewidth=0.5)

    # --- Formatting for Publication ---
    ax.set_title(name, fontweight='bold', pad=10)
    
    # Clean up spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Subtle horizontal gridlines only
    ax.yaxis.grid(True, linestyle='-', alpha=0.3)
    ax.xaxis.grid(False)
    
    # Clean Y-axis formatting
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))
    
    # Only add 'Area (Hectares)' label to the far-left plots
    if i % 5 == 0:
        ax.set_ylabel('Area (Hectares)', fontweight='bold')
    
    # Limit x-axis ticks to keep it uncluttered
    ax.set_xticks([2000, 2020, 2040, 2060])

# === 4. Unified Legend and Final Output ===
custom_lines = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_OBS, markersize=8, label='Observed Area'),
    # plt.Line2D([0], [0], color=COLOR_LOG, lw=2, label='Logistic Model (Mean ± 94% HDI)'),
    # plt.Line2D([0], [0], color=COLOR_LIN, lw=2, linestyle='--', label='Linear Model (Mean ± 94% HDI)'),
    plt.Line2D([0], [0], color='orange', lw=2, linestyle='--', label='Log-Linear Model (Mean ± 94% HDI)')
]

# Place the legend at the very bottom center
fig.legend(handles=custom_lines, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=False)

plt.tight_layout()

print("\nSaving high-resolution outputs...")
plt.savefig('./figs/urban_bayesian_forecast_publication.pdf', dpi=300, bbox_inches='tight')
plt.savefig('./figs/urban_bayesian_forecast_publication.png', dpi=300, bbox_inches='tight')

print("Success! Saved as PDF and PNG.")
plt.show()