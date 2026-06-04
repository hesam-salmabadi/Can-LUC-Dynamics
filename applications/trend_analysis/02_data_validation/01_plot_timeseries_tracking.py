import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import math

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

def load_and_aggregate(csv_path, source_name, target_classes):
    """Loads a standardized CSV, filters for target_classes, and sums them."""
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found. Returning empty dataframe.")
        return pd.DataFrame()
        
    df = pd.read_csv(csv_path)
    
    # We only care about the target classes
    df = df[df['LULC_Class'].isin(target_classes)]
    
    if df.empty:
        return pd.DataFrame()
    
    # Sum the Area_Hectares across the classes for each Province and Year
    agg = df.groupby(['Year', 'Province'])['Area_Hectares'].sum().reset_index()
    agg['Source'] = source_name
    agg['Area_Mha'] = agg['Area_Hectares'] / 1e6
    return agg

def generate_plot(combined, title, filename, figs_dir, province_names):
    if combined.empty:
        return
        
    provinces = [p for p in province_names.values() if p in combined["Province_Name"].unique()]
    
    valid_provinces = []
    for prov in provinces:
        if combined[combined["Province_Name"] == prov]['Area_Mha'].max() > 0:
            valid_provinces.append(prov)

    if not valid_provinces:
        return

    cols = 3
    rows = math.ceil(len(valid_provinces) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.5 * rows), sharex=True)
    axes = axes.flatten()

    for i, prov in enumerate(valid_provinces):
        ax = axes[i]
        prov_data = combined[combined["Province_Name"] == prov]
        pivot_df = prov_data.pivot(index="Year", columns="Source", values="Area_Mha")
        
        colors = {"AAFC": "#D55E00", "ACI": "#E69F00", "Census (Ground Truth)": "#009E73", "Census": "#009E73"}
        
        # Plot AAFC
        if "AAFC" in pivot_df.columns:
            pivot_df["AAFC"].dropna().plot(
                ax=ax, style='o--', color=colors["AAFC"], linewidth=2, markersize=8, label="AAFC (30m)"
            )
            
        # Plot ACI
        if "ACI" in pivot_df.columns:
            pivot_df["ACI"].dropna().plot(
                ax=ax, style='s-', color=colors["ACI"], linewidth=2, markersize=8, label="ACI (30m)"
            )
            
        # Plot Census (Ground Truth)
        if "Census" in pivot_df.columns:
            pivot_df["Census"].dropna().plot(
                ax=ax, style='D-', color=colors["Census"], linewidth=3, markersize=10, 
                label="Census (Ground Truth)", zorder=5
            )
        
        ax.set_title(prov, fontweight="bold", pad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.grid(True, linestyle="-", alpha=0.3)
        ax.xaxis.grid(False)
        
        y_max = prov_data["Area_Mha"].max()
        if not np.isnan(y_max) and y_max > 0:
            ax.set_ylim(0, y_max * 1.2)
            
        if i % cols == 0:
            ax.set_ylabel('Area (Mha)', fontweight='bold')

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    # Add single legend
    handles, labels = ax.get_legend_handles_labels()
    
    # Remove duplicate labels
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=len(by_label), frameon=False)

    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)
    
    plt.tight_layout()
    fig_path = os.path.join(figs_dir, filename)
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Saved provincial timeseries plot to: {fig_path}")

def main():
    data_dir = "../01_area_extraction/outputs"
    figs_dir = "./figs"
    os.makedirs(figs_dir, exist_ok=True)

    province_names = {
        10: "Newfoundland and Labrador", 11: "Prince Edward Island",
        12: "Nova Scotia", 13: "New Brunswick",
        24: "Quebec", 35: "Ontario",
        46: "Manitoba", 47: "Saskatchewan",
        48: "Alberta", 59: "British Columbia"
    }

    print("Loading standardized CSV datasets...")
    
    # --- Agriculture (Class 0 + 1) ---
    aafc_agr = load_and_aggregate(os.path.join(data_dir, "area_stats_lulc_30m.csv"), "AAFC", [0, 1])
    aci_agr = load_and_aggregate(os.path.join(data_dir, "area_stats_lulc_aci_30m.csv"), "ACI", [0, 1])
    census_agr = load_and_aggregate(os.path.join(data_dir, "area_stats_census_agr_30m.csv"), "Census", [0, 1])

    combined_agr = pd.concat([aafc_agr, aci_agr, census_agr], ignore_index=True)
    if not combined_agr.empty:
        combined_agr["Province_Name"] = combined_agr["Province"].map(province_names)
        combined_agr = combined_agr[(combined_agr['Year'] >= 2000) & (combined_agr['Year'] <= 2024)]
        print("Generating agriculture timeseries plots...")
        generate_plot(combined_agr, "Satellite vs Census Ground Truth Over Time (Class 0 + Class 1)", "01_tracking_timeseries.png", figs_dir, province_names)

    # --- Urban Development (Class 6) ---
    aafc_urb = load_and_aggregate(os.path.join(data_dir, "area_stats_lulc_30m.csv"), "AAFC", [6])
    aci_urb = load_and_aggregate(os.path.join(data_dir, "area_stats_lulc_aci_30m.csv"), "ACI", [6])

    combined_urb = pd.concat([aafc_urb, aci_urb], ignore_index=True)
    if not combined_urb.empty:
        combined_urb["Province_Name"] = combined_urb["Province"].map(province_names)
        combined_urb = combined_urb[(combined_urb['Year'] >= 2000) & (combined_urb['Year'] <= 2024)]
        print("Generating urban timeseries plots...")
        generate_plot(combined_urb, "Satellite EO Data Over Time (Urban Development, Class 6)", "01_tracking_timeseries_urban.png", figs_dir, province_names)

if __name__ == "__main__":
    main()
