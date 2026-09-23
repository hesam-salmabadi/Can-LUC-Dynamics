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

# Colorblind-friendly palette (Dark2)
COLOR_OBS = '#222222'      # Almost black for data
COLOR_ASYMP = '#1b9e77'    # Dark teal/green
COLOR_LIN = '#d95f02'      # Dark burnt orange
COLOR_LOGLIN = '#377eb8'   # Blue

# === 2. Configuration ===
target_lulc_classes = [6,7]  # Urban
start_year = 2010
forecast_end = 2040

# Select which model to plot: "linear", "loglinear", or "logistic"
MODEL_TO_PLOT = "linear"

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
    "Maritimes",
    "Central Canada",
    "Prairies",
    "British Columbia",
    "North"
]

year_grid = np.arange(start_year, forecast_end + 1)
t0 = start_year
x_pred = year_grid - t0
x_pred_2d = x_pred.reshape(1, -1)

def format_hectares(x, pos):
    if x >= 1e6:
        return f'{x*1e-6:g}M'
    elif x >= 1e3:
        return f'{x*1e-3:g}k'
    return f'{x:g}'

for dataset_key, cfg in DATASETS.items():
    csv_path = cfg["csv_path"]
    group_col = cfg["group_col"]
    lulc_col = cfg["lulc_col"]
    
    trace_dir = f"./traces/posterior_traces_urban_{dataset_key}"

    if group_col.lower() == "province":
        group_list = list(province_codes.keys())
    else:
        group_list = zone_order

    print(f"\nLoading raw data for {dataset_key}...")
    df = pd.read_csv(csv_path)
    
    if group_col == "zone" and "zone" not in df.columns:
        prov_col = "Province" if "Province" in df.columns else "province"
        df["zone"] = df[prov_col].map(zone_mapping)
        
    rename_map = {lulc_col: "lulc"}
    if "Year" in df.columns:
        rename_map["Year"] = "time"
    if "Area_Hectares" in df.columns:
        rename_map["Area_Hectares"] = "area_hectares"
        
    df = df.rename(columns=rename_map)
    df = df.dropna(subset=["lulc", "time"])
    df["lulc"] = df["lulc"].astype(float).astype(int)
    df["time"] = df["time"].astype(float).astype(int)

    if group_col.lower() == "province":
        df["group_name"] = df[group_col].map(province_codes)
    else:
        df["group_name"] = df[group_col].astype(str)

    df_urban = df[(df['lulc'].isin(target_lulc_classes)) & (df['time'] >= start_year)]
    df_urban = df_urban.groupby([group_col, 'group_name', 'time'], as_index=False)['area_hectares'].sum()

    n_groups = len(group_list)
    ncols = 4
    nrows = int(np.ceil(n_groups / ncols))
    
    # Handle case where there are no groups to plot
    if n_groups == 0:
        continue
        
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 3.5 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    print("Processing posterior traces and plotting...")

    for i, group_value in enumerate(group_list):
        ax = axes[i]
        if group_col.lower() == "province":
            name = province_codes.get(group_value, str(group_value))
            mask = df_urban[group_col] == group_value
        else:
            name = str(group_value)
            mask = df_urban[group_col].astype(str) == str(group_value)

        group_data = df_urban[mask].sort_values('time')

        if group_data.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(name, fontweight='bold', pad=10)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            continue

        years = group_data['time'].astype(float).values
        y_raw = group_data['area_hectares'].astype(float).values

        trace_file = os.path.join(trace_dir, f"{MODEL_TO_PLOT}_trace_{group_col}_{group_value}.nc")

        if not os.path.exists(trace_file) and group_col.lower() == "province":
            trace_file = os.path.join(trace_dir, f"{MODEL_TO_PLOT}_trace_{group_col}_{float(group_value)}.nc")

        if not os.path.exists(trace_file):
            ax.text(0.5, 0.5, f'Missing {MODEL_TO_PLOT} Trace Data', ha='center', va='center')
            ax.set_title(name)
            continue

        # --- Extract Posterior ---
        idata = az.from_netcdf(trace_file)
        post = idata.posterior

        if MODEL_TO_PLOT == "linear":
            a_s = post['a'].values.flatten()[:, None]
            b_s = post['b'].values.flatten()[:, None]
            mu_pred = a_s + b_s * x_pred_2d
            
            mean_slope = np.mean(b_s)
            slope_text = f"Slope: {mean_slope:+,.0f} ha/yr"
            color_to_use = COLOR_LIN

        elif MODEL_TO_PLOT == "loglinear":
            a_s = post['a'].values.flatten()[:, None]
            b_s = post['b'].values.flatten()[:, None]
            mu_pred = np.exp(a_s + b_s * x_pred_2d)
            
            mean_slope = np.mean(b_s) * 100
            slope_text = f"Growth: {mean_slope:+.2f}%/yr"
            color_to_use = COLOR_LOGLIN

        elif MODEL_TO_PLOT == "logistic":
            L_s = post['L_frac'].values.flatten()[:, None]
            K_s = post['K_frac'].values.flatten()[:, None]
            r_s = post['r'].values.flatten()[:, None]
            tmid_s = post['t_mid'].values.flatten()[:, None]
            cap_s = post['cap'].values.flatten()[:, None]
            
            mu_g_frac = L_s + (K_s - L_s) / (1.0 + np.exp(-r_s * (x_pred_2d - tmid_s)))
            mu_pred = mu_g_frac * cap_s
            
            mean_r = np.mean(r_s)
            slope_text = f"Rate (r): {mean_r:.4f}"
            color_to_use = COLOR_ASYMP

        # --- Calculate Mean and HDI ---
        pred_mean = np.mean(mu_pred, axis=0)
        pred_lower, pred_upper = np.percentile(mu_pred, [3, 97], axis=0)

        # --- Plotting ---
        ax.text(0.05, 0.95, slope_text, transform=ax.transAxes,
                fontsize=9, color=color_to_use, fontweight='bold',
                ha='left', va='top', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))

        ax.fill_between(year_grid, pred_lower, pred_upper, color=color_to_use, alpha=0.15, edgecolor='none')
        ax.plot(year_grid, pred_mean, color=color_to_use, linewidth=2, linestyle='--')
        ax.scatter(years, y_raw, color=COLOR_OBS, s=25, zorder=5, edgecolors='white', linewidth=0.5)

        ax.set_title(name, fontweight='bold', pad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.grid(True, linestyle='-', alpha=0.3)
        ax.xaxis.grid(False)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))

        if i % ncols == 0:
            ax.set_ylabel('Area (Hectares)', fontweight='bold')

        mid_year = start_year + ((forecast_end - start_year) // 2)
        ax.set_xticks([start_year, mid_year, forecast_end])

    for j in range(n_groups, len(axes)):
        fig.delaxes(axes[j])

    custom_lines = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_OBS, markersize=8, label='Observed Area'),
        plt.Line2D([0], [0], color=color_to_use, lw=2, linestyle='--', label=f'{MODEL_TO_PLOT.capitalize()} Model (Mean ± 94% HDI)'),
    ]

    fig.legend(handles=custom_lines, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.05), frameon=False)
    plt.tight_layout()

    out_png = f"./figs/urban_bayesian_forecast_{dataset_key}_{MODEL_TO_PLOT}.png"
    out_pdf = f"./figs/urban_bayesian_forecast_{dataset_key}_{MODEL_TO_PLOT}.pdf"
    os.makedirs("./figs", exist_ok=True)
    print(f"\nSaving high-resolution outputs for {dataset_key}...")
    plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    print(f"Success! Saved {out_pdf} and {out_png}.")
    plt.close()
