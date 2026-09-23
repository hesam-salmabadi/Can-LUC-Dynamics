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

# === 2. Configuration ===
start_year = 2010
forecast_end = 2040

# --- General Settings ---
# Choose 'province' or 'zone'
GROUP_BY = "province"

# e.g., [0, 1] for Agriculture, or [6, 7] for Urban
TARGET_LULC_CLASSES = [0, 1]

# Dictates which trace directory to look in (e.g. "ag" or "urban")
THEME = "ag"

# --- Central Dataset Reference ---
# You do not need to modify this unless new CSV outputs are generated
DATASETS = {
    "census_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_census_agr.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "census_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_census_agr.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
    "aafc_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_30m.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "aafc_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_30m.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
    "nrcan_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_nrcan_30m.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "nrcan_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_nrcan_30m.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
    "aci_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_aci_30m.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "aci_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_aci_30m.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
}

# --- Comparison Setup ---
# Add as many items here as you like. They will all be overlaid on the same plot.
LINES_TO_PLOT = [
    {
        "dataset_key": "census_province" if GROUP_BY == "province" else "census_zone",
        "model": "linear",
        "color": "#1f77b4",          # Blue
        "plot_scatter": True,
        "label": "Census (Linear)"
    },
    {
        "dataset_key": "aafc_province" if GROUP_BY == "province" else "aafc_zone",
        "model": "asymp",
        "color": "#1b9e77",          # Teal
        "plot_scatter": False,
        "label": "AAFC (Asymptotic)"
    },
]

# === Data Setup & Formatting ===
province_codes = {
    10: "Newfoundland and Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia", 
    60: "Yukon", 61: "Northwest Territories", 62: "Nunavut"
}

zone_mapping = {
    10: "Maritimes", 11: "Maritimes", 12: "Maritimes", 13: "Maritimes",
    24: "Central Canada", 35: "Central Canada",
    46: "Prairies", 47: "Prairies", 48: "Prairies",
    59: "British Columbia",
    60: "North", 61: "North", 62: "North"
}

zone_order = [
    "Maritimes", "Central Canada", "Prairies", "British Columbia", "North"
]

year_grid = np.arange(start_year, forecast_end + 1)
t0 = start_year
x_pred_2d = (year_grid - t0).reshape(1, -1)

def format_hectares(x, pos):
    if x >= 1e6: return f'{x*1e-6:g}M'
    elif x >= 1e3: return f'{x*1e-3:g}k'
    return f'{x:g}'

def get_loaded_dataframe(dataset_key):
    """Helper to cleanly load, standardize, and group a dataset."""
    cfg = DATASETS[dataset_key]
    csv_path = cfg["csv_path"]
    group_col = cfg["group_col"]
    lulc_col = cfg["lulc_col"]
    
    df = pd.read_csv(csv_path)
    if group_col == "zone" and "zone" not in df.columns:
        prov_col = "Province" if "Province" in df.columns else "province"
        df["zone"] = df[prov_col].map(zone_mapping)
        
    rename_map = {lulc_col: "lulc"}
    if "Year" in df.columns: rename_map["Year"] = "time"
    if "Area_Hectares" in df.columns: rename_map["Area_Hectares"] = "area_hectares"
        
    df = df.rename(columns=rename_map)
    df = df.dropna(subset=["lulc", "time"])
    df["lulc"] = df["lulc"].astype(float).astype(int)
    df["time"] = df["time"].astype(float).astype(int)

    if group_col.lower() == "province":
        df["group_name"] = df[group_col].map(province_codes)
    else:
        df["group_name"] = df[group_col].astype(str)

    df_filtered = df[(df['lulc'].isin(TARGET_LULC_CLASSES)) & (df['time'] >= start_year)]
    df_grouped = df_filtered.groupby([group_col, 'group_name', 'time'], as_index=False)['area_hectares'].sum()
    return df_grouped, group_col

# === 3. Pre-load all required datasets to memory ===
print(f"Pre-loading data for {len(LINES_TO_PLOT)} requested lines...")
loaded_dfs = {}
for line in LINES_TO_PLOT:
    d_key = line["dataset_key"]
    if d_key not in loaded_dfs:
        loaded_dfs[d_key] = get_loaded_dataframe(d_key)

# Determine the grid layout
if GROUP_BY.lower() == "province":
    group_list = list(province_codes.keys())
    ncols = 4
else:
    group_list = zone_order
    ncols = 3

n_groups = len(group_list)
nrows = int(np.ceil(n_groups / ncols))

# === 4. Plotting ===
print("\nGenerating comparison plot...")
fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 3.5 * nrows), sharex=True)
axes = np.array(axes).reshape(-1)

for i, group_value in enumerate(group_list):
    ax = axes[i]
    if GROUP_BY.lower() == "province":
        name = province_codes.get(group_value, str(group_value))
    else:
        name = str(group_value)
    
    ax.set_title(name, fontweight='bold', pad=10)
    
    # Iterate over every configuration line requested
    for line in LINES_TO_PLOT:
        d_key = line["dataset_key"]
        model_type = line["model"]
        color = line["color"]
        plot_scatter = line["plot_scatter"]
        
        df_group, original_group_col = loaded_dfs[d_key]
        
        # Mask the data for the current subplot
        if original_group_col.lower() == "province":
            mask = df_group[original_group_col] == group_value
        else:
            mask = df_group[original_group_col].astype(str) == str(group_value)
            
        group_data = df_group[mask].sort_values('time')
        
        if group_data.empty:
            continue
            
        years = group_data['time'].astype(float).values
        y_raw = group_data['area_hectares'].astype(float).values
        
        if plot_scatter:
            ax.scatter(years, y_raw, color=color, s=20, zorder=5, edgecolors='white', linewidth=0.5)

        # Retrieve the trace file
        trace_dir = f"./traces/posterior_traces_{THEME}_{d_key}"
        trace_file = os.path.join(trace_dir, f"{model_type}_trace_{original_group_col}_{group_value}.nc")
        
        if not os.path.exists(trace_file) and original_group_col.lower() == "province":
            trace_file = os.path.join(trace_dir, f"{model_type}_trace_{original_group_col}_{float(group_value)}.nc")

        if not os.path.exists(trace_file):
            print(f"Warning: Trace missing for {d_key} | {model_type} | {name}")
            continue

        idata = az.from_netcdf(trace_file)
        post = idata.posterior

        # Extract predictions mathematically
        if model_type == "linear":
            a_s = post['a'].values.flatten()[:, None]
            b_s = post['b'].values.flatten()[:, None]
            mu_pred = a_s + b_s * x_pred_2d
            
        elif model_type == "loglinear":
            a_s = post['a'].values.flatten()[:, None]
            b_s = post['b'].values.flatten()[:, None]
            mu_pred = np.exp(a_s + b_s * x_pred_2d)

        elif model_type == "asymp":
            y_inf_s = post['y_inf'].values.flatten()[:, None]
            delta_s = post['delta'].values.flatten()[:, None]
            lam_s = post['lambda'].values.flatten()[:, None]
            mu_pred = y_inf_s + delta_s * np.exp(-lam_s * x_pred_2d)
            
        elif model_type == "logistic":
            L_s = post['L_frac'].values.flatten()[:, None]
            K_s = post['K_frac'].values.flatten()[:, None]
            r_s = post['r'].values.flatten()[:, None]
            tmid_s = post['t_mid'].values.flatten()[:, None]
            cap_s = post['cap'].values.flatten()[:, None]
            mu_g_frac = L_s + (K_s - L_s) / (1.0 + np.exp(-r_s * (x_pred_2d - tmid_s)))
            mu_pred = mu_g_frac * cap_s

        pred_mean = np.mean(mu_pred, axis=0)
        pred_lower, pred_upper = np.percentile(mu_pred, [3, 97], axis=0)

        # Plot the HDI and Mean
        ax.fill_between(year_grid, pred_lower, pred_upper, color=color, alpha=0.15, edgecolor='none')
        ax.plot(year_grid, pred_mean, color=color, linewidth=2, linestyle='--')

    # Formatting Subplot
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, linestyle='-', alpha=0.3)
    ax.xaxis.grid(False)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))

    if i % ncols == 0:
        ax.set_ylabel('Area (Hectares)', fontweight='bold')

    mid_year = start_year + ((forecast_end - start_year) // 2)
    ax.set_xticks([start_year, mid_year, forecast_end])

# Cleanup empty axes
for j in range(n_groups, len(axes)):
    fig.delaxes(axes[j])

# Compile Unified Legend
custom_lines = []
for line in LINES_TO_PLOT:
    marker = 'o' if line["plot_scatter"] else None
    label_str = line["label"]
    custom_lines.append(plt.Line2D([0], [0], marker=marker, color=line["color"], lw=2, linestyle='--', 
                                   markerfacecolor=line["color"], markersize=6, label=label_str))

fig.legend(handles=custom_lines, loc='lower center', ncol=max(2, len(LINES_TO_PLOT)//2), bbox_to_anchor=(0.5, -0.05), frameon=False)
plt.tight_layout()

# Save Result
out_png = f"./figs/comparison_forecast_{THEME}_{GROUP_BY}.png"
out_pdf = f"./figs/comparison_forecast_{THEME}_{GROUP_BY}.pdf"
os.makedirs("./figs", exist_ok=True)
plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
plt.savefig(out_png, dpi=300, bbox_inches='tight')
print(f"Success! Saved unified comparison to {out_pdf} and {out_png}.")
plt.close()
