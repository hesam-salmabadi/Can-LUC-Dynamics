import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
from scipy.stats import theilslopes

# === Publication Aesthetics Configuration ===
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

COLOR_OBS = '#222222'      # Almost black for data
COLOR_LIN = '#d95f02'      # Dark burnt orange

def format_hectares(x, pos):
    if x >= 1e6:
        return f'{x*1e-6:g}M'
    elif x >= 1e3:
        return f'{x*1e-3:g}k'
    return f'{x:g}'

def main():
    data_dir = "../01_area_extraction/outputs"
    figs_dir = "./figs"
    os.makedirs(figs_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "area_stats_lulc_aci_30m.csv")
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    
    # Filter to Class 7 (Greenhouses) from ACI and Year >= 2016
    df = df[(df['LULC_Class'] == 7) & (df['Year'] >= 2016)].copy()
    
    if df.empty:
        print("No greenhouse data found.")
        return

    # Dictionary of Southern Provinces (excluding Territories)
    province_names = {
        10: "Newfoundland and Lab.", 11: "Prince Edward Island",
        12: "Nova Scotia", 13: "New Brunswick",
        24: "Quebec", 35: "Ontario",
        46: "Manitoba", 47: "Saskatchewan",
        48: "Alberta", 59: "British Columbia",
    }

    # Filter to Southern Provinces only
    df = df[df['Province'].isin(province_names.keys())].copy()
    df['Province_Name'] = df['Province'].map(province_names)

    # We will plot a 2x5 grid of small multiples for each province
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), sharex=True)
    axes = axes.flatten()
    
    provinces = list(province_names.values())
    
    for i, prov in enumerate(provinces):
        ax = axes[i]
        prov_data = df[df['Province_Name'] == prov].sort_values('Year')
        
        if prov_data.empty or len(prov_data) < 2:
            ax.set_title(prov, fontweight='bold', pad=10)
            ax.text(0.5, 0.5, "Insufficient Data", ha='center', va='center', transform=ax.transAxes, color='grey')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            continue
            
        x = prov_data['Year'].values
        y = prov_data['Area_Hectares'].values
        
        # Plot raw data
        ax.scatter(x, y, color=COLOR_OBS, s=25, zorder=5, edgecolors='white', linewidth=0.5)
        
        # Robust Linear Regression (Theil-Sen estimator)
        res = theilslopes(y, x)
        slope = res[0]
        intercept = res[1]
        y_pred = intercept + slope * x
        
        # Draw regression line
        ax.plot(x, y_pred, color=COLOR_LIN, linewidth=2, linestyle='--')
        
        # Slope Text Box
        sign = "+" if slope > 0 else ""
        slope_text = f"Slope: {sign}{slope:.1f} ha / yr"
        ax.text(0.05, 0.95, slope_text, transform=ax.transAxes,
                fontsize=9, color=COLOR_LIN, fontweight='bold',
                ha='left', va='top', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))
        
        ax.set_title(prov, fontweight='bold', pad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.grid(True, linestyle='-', alpha=0.3)
        ax.xaxis.grid(False)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_hectares))
        
        if i % 5 == 0:
            ax.set_ylabel('Area (Hectares)', fontweight='bold')
            
        ax.set_xticks([2016, 2020, int(x.max())])
        
        y_max = y.max()
        if y_max > 0:
            ax.set_ylim(0, y_max * 1.35) # Give headroom for text box
            
    custom_lines = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_OBS, markersize=8, label='Observed Area (Green House Classes in Annual Crop Inventory Product)'),
        plt.Line2D([0], [0], color=COLOR_LIN, lw=2, linestyle='--', label='Robust Trend (Theil-Sen)'),
    ]

    fig.legend(handles=custom_lines, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.05), frameon=False)
    
    fig.suptitle("Greenhouse Area Trends (2016-2024)", fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    out_path = os.path.join(figs_dir, "05_greenhouses_trend_publication.png")
    out_pdf = os.path.join(figs_dir, "05_greenhouses_trend_publication.pdf")
    
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Saved publication-ready greenhouse trend plot to: {out_path} and {out_pdf}")

if __name__ == "__main__":
    main()
