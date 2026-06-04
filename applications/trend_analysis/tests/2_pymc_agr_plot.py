import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import arviz as az
import os

# === 1. Publication Aesthetics Configuration ===
# Set font sizes and clean style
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

# Colorblind-friendly palette (Dark2)
COLOR_OBS = '#222222'      # Almost black for data
COLOR_ASYMP = '#1b9e77'    # Dark teal/green
COLOR_LIN = '#d95f02'      # Dark burnt orange

START_YEAR = 2005  # <--- NEW: Set the earliest year of data to include
END_YEAR = 2050    # Limit forecasts to 2030 for a cleaner plot

# === 2. Data Setup ===
csv_path = './data/lulc_area_by_province_year.csv'
target_lulc_class = 3  # Agriculture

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

# <--- NEW: Filter data by both target class AND the chosen start year
df_ag = df[(df['lulc'] == target_lulc_class) & (df['time'] >= START_YEAR)]

# <--- NEW: Dynamically update the time grid and scaling factor based on START_YEAR
year_grid = np.arange(START_YEAR, END_YEAR + 1)
t0 = START_YEAR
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

for i, (code, name) in enumerate(province_codes.items()):
    ax = axes[i]
    prov_data = df_ag[df_ag['province_name'] == name].sort_values('time')
    
    # Handle cases where a province might have no data after the START_YEAR filter
    if prov_data.empty:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(name, fontweight='bold', pad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        continue
    
    years = prov_data['time'].astype(float).values
    y_raw = prov_data['area_hectares'].astype(float).values
    
    # Define file paths for the saved traces
    asymp_file = f"./data/posterior_traces_ag/asymp_trace_prov_{code}.nc"
    linear_file = f"./data/posterior_traces_ag/linear_trace_prov_{code}.nc"
    loglinear_file = f"./data/posterior_traces_ag/loglinear_trace_prov_{code}.nc"
    
    if not os.path.exists(asymp_file) or not os.path.exists(linear_file):
        ax.text(0.5, 0.5, 'Missing Trace Data', ha='center', va='center')
        ax.set_title(name)
        continue

    # --- Extract Asymptotic Posterior ---
    idata_asymp = az.from_netcdf(asymp_file)
    post_asymp = idata_asymp.posterior
    
    y_inf_s = post_asymp['y_inf'].values.flatten()[:, None]
    delta_s = post_asymp['delta'].values.flatten()[:, None]
    lam_s = post_asymp['lambda'].values.flatten()[:, None]
    
    mu_pred_asymp = y_inf_s + delta_s * np.exp(-lam_s * x_pred_2d)
    asymp_mean = np.mean(mu_pred_asymp, axis=0)
    asymp_lower, asymp_upper = np.percentile(mu_pred_asymp, [3, 97], axis=0)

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
    # ax.fill_between(year_grid, asymp_lower, asymp_upper, color=COLOR_ASYMP, alpha=0.25, edgecolor='none')
    # ax.fill_between(year_grid, loglin_lower, loglin_upper, color='orange', alpha=0.15, edgecolor='none')

    # Mean lines
    ax.plot(year_grid, lin_mean, color=COLOR_LIN, linewidth=2, linestyle='--')
    # ax.plot(year_grid, asymp_mean, color=COLOR_ASYMP, linewidth=2)
    # ax.plot(year_grid, loglin_mean, color='orange', linewidth=2, linestyle='--')
    
    # Observed dots
    ax.scatter(years, y_raw, color=COLOR_OBS, s=25, zorder=5, edgecolors='white', linewidth=0.5)

    # --- Formatting for Publication ---
    ax.set_title(name, fontweight='bold', pad=10)
    
    # Clean up spines (remove top and right borders)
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
    
    # <--- NEW: Dynamically set x-axis ticks (Start, Middle, End) to avoid crowding
    mid_year = START_YEAR + ((END_YEAR - START_YEAR) // 2)
    ax.set_xticks([START_YEAR, mid_year, END_YEAR])

# === 4. Unified Legend and Final Output ===
# Create dummy plot lines to build a single, clean legend at the bottom
custom_lines = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_OBS, markersize=8, label='Observed Area'),
    # plt.Line2D([0], [0], color=COLOR_ASYMP, lw=2, label='Asymptotic Model (Mean ± 94% HDI)'),
    # plt.Line2D([0], [0], color=COLOR_LIN, lw=2, linestyle='--', label='Linear Model (Mean ± 94% HDI)'),
    plt.Line2D([0], [0], color='orange', lw=2, linestyle='--', label='Log-Linear Model (Mean ± 94% HDI)')
]

fig.legend(handles=custom_lines, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=False)

plt.tight_layout()

# Save as a high-res PDF (best for journals) and PNG
print("\nSaving high-resolution outputs...")
plt.savefig('./figs/ag_bayesian_forecast_publication.pdf', dpi=300, bbox_inches='tight')
plt.savefig('./figs/ag_bayesian_forecast_publication.png', dpi=300, bbox_inches='tight')

print("Success! Saved as PDF and PNG.")
plt.show()