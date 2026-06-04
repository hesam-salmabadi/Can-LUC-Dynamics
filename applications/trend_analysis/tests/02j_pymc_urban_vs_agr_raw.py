import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import arviz as az
import os

plt.rcParams.update({'font.size': 12, 'axes.linewidth': 1.0, 'font.family': 'sans-serif'})

START_YEAR = 2010
province_codes = {
    10: "NL", 11: "PEI", 12: "NS", 13: "NB",
    24: "QC", 35: "ON", 46: "MB", 47: "SK",
    48: "AB", 59: "BC"
}

def get_raw_slopes(lulc_class, trace_dir):
    csv_path = "./data/lulc_area_by_province_year.csv"
    df = pd.read_csv(csv_path)
    df_target = df[(df["lulc"] == lulc_class) & (df["time"] >= START_YEAR)]
    
    slopes = {}
    for code, name in province_codes.items():
        group_data = df_target[df_target["province"] == code].sort_values("time")
        if group_data.empty: continue
        
        trace_file = os.path.join(trace_dir, f"linear_trace_province_{code}.nc")
        if not os.path.exists(trace_file):
            trace_file = os.path.join(trace_dir, f"linear_trace_province_{float(code)}.nc")
        if not os.path.exists(trace_file): continue
            
        post = az.from_netcdf(trace_file).posterior
        b_s = post['b'].values.flatten()
        
        # KEY DIFFERENCE: Do NOT normalize. Keep in raw hectares per year.
        slopes[name] = np.mean(b_s)
    return slopes

print("Extracting absolute raw slopes (hectares/year)...")
ag_slopes = get_raw_slopes(3, "./data/posterior_traces_ag_aafc_province")
urban_slopes = get_raw_slopes(1, "./data/posterior_traces_urban_aafc_province")

fig, ax = plt.subplots(figsize=(9, 8))

valid_x = []
valid_y = []

for name in province_codes.values():
    if name in ag_slopes and name in urban_slopes:
        x = urban_slopes[name]
        y = ag_slopes[name]
        valid_x.append(x)
        valid_y.append(y)
        ax.scatter(x, y, color='black', s=50, zorder=5)
        ax.annotate(name, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=10, fontweight='bold', zorder=6)

if len(valid_x) > 1:
    # 1. Plot the empirical trend line
    slope, intercept = np.polyfit(valid_x, valid_y, 1)
    
    x_min, x_max = min(valid_x), max(valid_x)
    x_range = x_max - x_min
    x_reg = np.array([x_min - x_range*0.1, x_max + x_range*0.1])
    
    r_val = np.corrcoef(valid_x, valid_y)[0, 1]
    
    label_text = f"Actual Trend (r = {r_val:.2f})"
    ax.plot(x_reg, slope * x_reg + intercept, color='darkblue', linestyle='-.', lw=2, zorder=4, alpha=0.8, label=label_text)
    
    # 2. Plot the Theoretical 1-to-1 Mass Balance Line
    # If Urban gains 1,000 ha, Agriculture loses exactly 1,000 ha (Y = -X)
    ax.plot(x_reg, -x_reg, color='#de2d26', linestyle='--', lw=2, zorder=3, alpha=0.6, label='Theoretical 1:1 Conversion (y = -x)')
    
    ax.legend(loc='lower left', framealpha=0.9)

xmin, xmax = ax.get_xlim()
ymin, ymax = ax.get_ylim()

# Top Right: Total Expansion
ax.fill_between([0, xmax], 0, ymax, color='#e5f5e0', alpha=0.5, zorder=0)
ax.text(xmax*0.95, ymax*0.95, 'Total Expansion\n(Urban ↑, Ag ↑)', ha='right', va='top', color='#31a354', fontsize=10, fontweight='bold', alpha=0.8)

# Bottom Right: Urban Sprawl
ax.fill_between([0, xmax], ymin, 0, color='#fee0d2', alpha=0.5, zorder=0)
ax.text(xmax*0.95, ymin*0.95, 'Urban Sprawl\n(Urban ↑, Ag ↓)', ha='right', va='bottom', color='#de2d26', fontsize=10, fontweight='bold', alpha=0.8)

# Bottom Left: Decline
ax.fill_between([xmin, 0], ymin, 0, color='#f0f0f0', alpha=0.5, zorder=0)
ax.text(xmin*0.95, ymin*0.95, 'Decline\n(Urban ↓, Ag ↓)', ha='left', va='bottom', color='#636363', fontsize=10, fontweight='bold', alpha=0.8)

# Top Left: Ag Expansion
ax.fill_between([xmin, 0], 0, ymax, color='#deebf7', alpha=0.5, zorder=0)
ax.text(xmin*0.95, ymax*0.95, 'Ag Expansion\n(Urban ↓, Ag ↑)', ha='left', va='top', color='#3182bd', fontsize=10, fontweight='bold', alpha=0.8)

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

# Format axes to cleanly show large hectare numbers (e.g., 5000 -> 5k)
def format_hectares(x, pos):
    if abs(x) >= 1e3: return f'{x*1e-3:g}k'
    return f'{x:g}'

ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))

ax.axhline(0, color='gray', linestyle='--', lw=1, zorder=1)
ax.axvline(0, color='gray', linestyle='--', lw=1, zorder=1)

ax.set_xlabel('Urban Expansion Rate (Raw Hectares / year)')
ax.set_ylabel('Agriculture Change Rate (Raw Hectares / year)')
ax.set_title('Absolute Area Transfer: Urban vs. Agriculture (AAFC Data)\nComparing raw hectares to test the 1:1 conversion hypothesis')
ax.grid(True, linestyle=':', alpha=0.4, zorder=0)

plt.tight_layout()
os.makedirs('./figs', exist_ok=True)
out_png = './figs/scatter_urban_vs_ag_raw.png'
plt.savefig(out_png, dpi=300)
print(f"Done! Saved {out_png}")
plt.show()
