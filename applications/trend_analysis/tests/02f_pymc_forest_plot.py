import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import arviz as az
import os

plt.rcParams.update({'font.size': 12, 'axes.linewidth': 1.0, 'font.family': 'sans-serif'})

START_YEAR = 2010
province_codes = {
    10: "NL", 11: "PEI", 12: "NS", 13: "NB",
    24: "QC", 35: "ON", 46: "MB", 47: "SK",
    48: "AB", 59: "BC"
}

def get_slopes(lulc_class, trace_dir):
    csv_path = "./data/lulc_area_by_province_year.csv"
    df = pd.read_csv(csv_path)
    df_target = df[(df["lulc"] == lulc_class) & (df["time"] >= START_YEAR)]
    
    slopes = {}
    for code, name in province_codes.items():
        group_data = df_target[df_target["province"] == code].sort_values("time")
        if group_data.empty: continue
        
        trace_file = os.path.join(trace_dir, f"loglinear_trace_province_{code}.nc")
        if not os.path.exists(trace_file):
            trace_file = os.path.join(trace_dir, f"loglinear_trace_province_{float(code)}.nc")
        if not os.path.exists(trace_file): continue
            
        post = az.from_netcdf(trace_file).posterior
        b_s = post['b'].values.flatten()
        norm_slope = b_s * 100 # % per year (loglinear b is fractional rate)
        slopes[name] = {
            'mean': np.mean(norm_slope),
            'lower': np.percentile(norm_slope, 3),
            'upper': np.percentile(norm_slope, 97)
        }
    return slopes

print("Extracting slopes from posterior traces...")
ag_slopes = get_slopes(3, "./data/posterior_traces_ag_aafc_province")
urban_slopes = get_slopes(1, "./data/posterior_traces_urban_aafc_province")

# Plot
fig, ax = plt.subplots(figsize=(8, 7))

names = list(ag_slopes.keys())
# Sort by ag slope for better presentation
names.sort(key=lambda n: ag_slopes[n]['mean'])

y_pos = np.arange(len(names))

for i, name in enumerate(names):
    if name in ag_slopes:
        ax.plot([ag_slopes[name]['lower'], ag_slopes[name]['upper']], [i - 0.15, i - 0.15], color='#d95f02', lw=2)
        ax.scatter(ag_slopes[name]['mean'], i - 0.15, color='#d95f02', zorder=3)
    if name in urban_slopes:
        ax.plot([urban_slopes[name]['lower'], urban_slopes[name]['upper']], [i + 0.15, i + 0.15], color='#377eb8', lw=2)
        ax.scatter(urban_slopes[name]['mean'], i + 0.15, color='#377eb8', zorder=3)

ax.axvline(0, color='gray', linestyle='--', lw=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(names)
ax.set_xlabel('Growth Rate (% per year)')
ax.set_title('Forest Plot: Annual Growth Rate by Province (AAFC Data)')
ax.grid(True, axis='x', linestyle=':', alpha=0.6)

from matplotlib.lines import Line2D
custom_lines = [Line2D([0], [0], color='#d95f02', lw=2, marker='o'),
                Line2D([0], [0], color='#377eb8', lw=2, marker='o')]
ax.legend(custom_lines, ['Agriculture', 'Urban'], loc='lower right')

plt.tight_layout()
os.makedirs('./figs', exist_ok=True)
out_png = './figs/forest_plot_growth_rates.png'
plt.savefig(out_png, dpi=300)
print(f"Done! Saved {out_png}")
plt.show()
