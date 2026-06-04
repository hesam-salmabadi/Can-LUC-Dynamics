import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import arviz as az
import os

plt.rcParams.update({'font.size': 12, 'axes.linewidth': 1.0, 'font.family': 'sans-serif'})

START_YEAR = 2010
END_YEAR = 2035
target_lulc_class = 3  # Agriculture
trace_dir = "./data/posterior_traces_ag_aafc_province"
csv_path = "./data/lulc_area_by_province_year.csv"

province_codes = {10, 11, 12, 13, 24, 35, 46, 47, 48, 59}

year_grid = np.arange(START_YEAR, END_YEAR + 1)
x_pred_2d = (year_grid - START_YEAR).reshape(1, -1)

print("Loading historical data...")
df = pd.read_csv(csv_path)
df_ag = df[(df["lulc"] == target_lulc_class) & (df["time"] >= START_YEAR)]

# Aggregate historical data across all provinces
national_hist = df_ag.groupby('time')['area_hectares'].sum().reset_index()

national_mu_pred = None

print("Aggregating posterior traces...")
for code in province_codes:
    trace_file = os.path.join(trace_dir, f"linear_trace_province_{code}.nc")
    if not os.path.exists(trace_file):
        trace_file = os.path.join(trace_dir, f"linear_trace_province_{float(code)}.nc")
    if not os.path.exists(trace_file): 
        print(f"Missing trace for {code}")
        continue
        
    post = az.from_netcdf(trace_file).posterior
    a_s = post['a'].values.flatten()[:, None]
    b_s = post['b'].values.flatten()[:, None]
    
    mu_pred_prov = a_s + b_s * x_pred_2d
    
    if national_mu_pred is None:
        national_mu_pred = mu_pred_prov
    else:
        min_samples = min(national_mu_pred.shape[0], mu_pred_prov.shape[0])
        national_mu_pred = national_mu_pred[:min_samples] + mu_pred_prov[:min_samples]

lin_mean = np.mean(national_mu_pred, axis=0)
lin_lower, lin_upper = np.percentile(national_mu_pred, [3, 97], axis=0)

# Plotting
fig, ax = plt.subplots(figsize=(8, 5))

ax.fill_between(year_grid, lin_lower, lin_upper, color='#d95f02', alpha=0.2, edgecolor='none', label='94% HDI')
ax.plot(year_grid, lin_mean, color='#d95f02', lw=2, linestyle='--', label='Mean Forecast')
ax.scatter(national_hist['time'], national_hist['area_hectares'], color='black', zorder=5, label='Observed Data')

def format_hectares(x, pos):
    if x >= 1e6: return f'{x*1e-6:g}M'
    return f'{x:g}'

ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))
ax.set_ylabel('Total Area (Hectares)')
ax.set_title('Canada Total Agricultural Land Area Forecast (AAFC Data)')
ax.legend()
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
os.makedirs('./figs', exist_ok=True)
out_png = './figs/canada_total_ag_forecast.png'
plt.savefig(out_png, dpi=300)
print(f"Done! Saved {out_png}")
plt.show()
