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

START_YEAR = 2010  # <--- NEW: Set the earliest year of data to include
END_YEAR = 2050    # Limit forecasts to 2030 for a cleaner plot

# === 2. Data Setup ===
target_lulc_class = 3  # Agriculture

province_codes = {
    10: "Newfoundland & Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia"
}

zone_order = [
    "Maritimes",
    "Quebec",
    "Ontario",
    "Prairies",
    "British Columbia",
]

PLOT_RUNS = [
    {
        "label": "census_province",
        "csv_path": "./data/census_area_by_province_year_sum_of_cropland_summerfallow_tame.csv",
        "trace_dir": "./data/posterior_traces_ag_census_province",
        "group_col": "province",
        "lulc_col": "lulc",
        "group_list": list(province_codes.keys()),
    },
    {
        "label": "census_zone",
        "csv_path": "./data/census_area_by_zone_year_sum_of_cropland_summerfallow_tame.csv",
        "trace_dir": "./data/posterior_traces_ag_census_zone",
        "group_col": "zone",
        "lulc_col": "lulc",
        "group_list": zone_order,
    },
    {
        "label": "aafc_province",
        "csv_path": "./data/lulc_area_by_province_year.csv",
        "trace_dir": "./data/posterior_traces_ag_aafc_province",
        "group_col": "province",
        "lulc_col": "lulc",
        "group_list": list(province_codes.keys()),
    },
    {
        "label": "aafc_zone",
        "csv_path": "./data/lulc_area_by_zone_year.csv",
        "trace_dir": "./data/posterior_traces_ag_aafc_zone",
        "group_col": "zone",
        "lulc_col": "lulc",
        "group_list": zone_order,
    },
    {
        "label": "nrcan_province",
        "csv_path": "./data/lulc_area_by_province_year_nrcan.csv",
        "trace_dir": "./data/posterior_traces_ag_nrcan_province",
        "group_col": "province",
        "lulc_col": "lulc_nrcan",
        "group_list": list(province_codes.keys()),
    },
    {
        "label": "nrcan_zone",
        "csv_path": "./data/lulc_area_by_zone_year_nrcan.csv",
        "trace_dir": "./data/posterior_traces_ag_nrcan_zone",
        "group_col": "zone",
        "lulc_col": "lulc_nrcan",
        "group_list": zone_order,
    },
]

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

for run in PLOT_RUNS:
    csv_path = run["csv_path"]
    trace_dir = run["trace_dir"]
    group_col = run["group_col"]
    lulc_col = run["lulc_col"]
    group_list = run["group_list"]

    print(f"\nLoading raw data for {run['label']}...")
    df = pd.read_csv(csv_path)
    df = df.rename(columns={lulc_col: "lulc"})
    df["lulc"] = df["lulc"].astype(float).astype(int)
    df["time"] = df["time"].astype(int)

    if group_col == "province":
        df["group_name"] = df["province"].map(province_codes)
    else:
        df["group_name"] = df[group_col].astype(str)

    df_ag = df[(df["lulc"] == target_lulc_class) & (df["time"] >= START_YEAR)]

    n_groups = len(group_list)
    ncols = 5 if group_col == "province" else 5
    nrows = int(np.ceil(n_groups / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = np.array(axes).reshape(-1)

    print("Processing posterior traces and plotting...")

    for i, group_value in enumerate(group_list):
        ax = axes[i]
        if group_col == "province":
            name = province_codes.get(group_value, str(group_value))
            mask = df_ag[group_col] == group_value
        else:
            name = str(group_value)
            mask = df_ag[group_col].astype(str) == str(group_value)

        group_data = df_ag[mask].sort_values('time')

        if group_data.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(name, fontweight='bold', pad=10)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            continue

        years = group_data['time'].astype(float).values
        y_raw = group_data['area_hectares'].astype(float).values

        linear_file = os.path.join(trace_dir, f"linear_trace_{group_col}_{group_value}.nc")

        if not os.path.exists(linear_file) and group_col == "province":
            linear_file = os.path.join(trace_dir, f"linear_trace_{group_col}_{float(group_value)}.nc")

        if not os.path.exists(linear_file):
            ax.text(0.5, 0.5, 'Missing Trace Data', ha='center', va='center')
            ax.set_title(name)
            continue

        # --- Extract Linear Posterior ---
        idata_lin = az.from_netcdf(linear_file)
        post_lin = idata_lin.posterior

        a_s = post_lin['a'].values.flatten()[:, None]
        b_s = post_lin['b'].values.flatten()[:, None]

        mu_pred_lin = a_s + b_s * x_pred_2d
        lin_mean = np.mean(mu_pred_lin, axis=0)
        lin_lower, lin_upper = np.percentile(mu_pred_lin, [3, 97], axis=0)

        # --- Plotting ---
        mean_slope = np.mean(b_s)
        slope_text = f"Slope: {mean_slope:+,.0f} ha / yr"
        ax.text(0.05, 0.95, slope_text, transform=ax.transAxes,
                fontsize=9, color=COLOR_LIN, fontweight='bold',
                ha='left', va='top', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))

        ax.fill_between(year_grid, lin_lower, lin_upper, color=COLOR_LIN, alpha=0.15, edgecolor='none')
        ax.plot(year_grid, lin_mean, color=COLOR_LIN, linewidth=2, linestyle='--')
        ax.scatter(years, y_raw, color=COLOR_OBS, s=25, zorder=5, edgecolors='white', linewidth=0.5)

        ax.set_title(name, fontweight='bold', pad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.grid(True, linestyle='-', alpha=0.3)
        ax.xaxis.grid(False)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))

        if i % ncols == 0:
            ax.set_ylabel('Area (Hectares)', fontweight='bold')

        mid_year = START_YEAR + ((END_YEAR - START_YEAR) // 2)
        ax.set_xticks([START_YEAR, mid_year, END_YEAR])

    for j in range(n_groups, len(axes)):
        fig.delaxes(axes[j])

    custom_lines = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_OBS, markersize=8, label='Observed Area'),
        plt.Line2D([0], [0], color=COLOR_LIN, lw=2, linestyle='--', label='Linear Model (Mean ± 94% HDI)'),
    ]

    fig.legend(handles=custom_lines, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.05), frameon=False)
    plt.tight_layout()

    out_png = f"./figs/ag_bayesian_forecast_{run['label']}.png"
    out_pdf = f"./figs/ag_bayesian_forecast_{run['label']}.pdf"
    print(f"\nSaving high-resolution outputs for {run['label']}...")
    plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    print(f"Success! Saved {out_pdf} and {out_png}.")
    plt.show()
