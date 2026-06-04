import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import os

def load_data(csv_path, source_name):
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df = df[df['LULC_Class'].isin([0, 1])]
    agg = df.groupby(['Province', 'Year', 'LULC_Class'])['Area_Hectares'].sum().reset_index()
    agg['Source'] = source_name
    agg['Area_Mha'] = agg['Area_Hectares'] / 1e6
    return agg

def get_pivots(df):
    stats = df.groupby(["Province_Name", "Source"], as_index=False).agg(
        mean_area=("Area_Mha", "mean"),
        std_area=("Area_Mha", "std")
    )
    stats['std_area'] = stats['std_area'].fillna(0)
    mean_p = stats.pivot(index="Province_Name", columns="Source", values="mean_area").fillna(0)
    std_p = stats.pivot(index="Province_Name", columns="Source", values="std_area").fillna(0)
    cols = ["AAFC", "ACI", "Census (Ground Truth)"]
    for c in cols:
        if c not in mean_p.columns:
            mean_p[c] = 0
            std_p[c] = 0
    return mean_p[cols], std_p[cols]

def plot_scatter(mean_p, std_p, title, filename_suffix, figs_dir, colors):
    province_land_area_ha = {
        "Newfoundland and Lab.": 37_274_100,
        "Prince Edward Island":     566_000,
        "Nova Scotia":            5_519_000,
        "New Brunswick":          7_145_000,
        "Quebec":               135_186_700,
        "Ontario":               91_765_000,
        "Manitoba":              55_346_100,
        "Saskatchewan":          59_182_400,
        "Alberta":               66_184_800,
        "British Columbia":      92_527_000,
    }

    prov_abbr = {
        "Newfoundland and Lab.": "NL", "Prince Edward Island": "PEI",
        "Nova Scotia": "NS", "New Brunswick": "NB", "Quebec": "QC",
        "Ontario": "ON", "Manitoba": "MB", "Saskatchewan": "SK",
        "Alberta": "AB", "British Columbia": "BC"
    }

    # Ensure we only process provinces that exist in the dictionary
    valid_provs = [p for p in mean_p.index if p in province_land_area_ha]
    mean_p = mean_p.loc[valid_provs]
    std_p = std_p.loc[valid_provs]

    prov_land_mha = pd.Series({
        prov: province_land_area_ha[prov] / 1e6
        for prov in mean_p.index
    })

    cen_pct = (mean_p["Census (Ground Truth)"] / prov_land_mha) * 100
    cen_std_pct = (std_p["Census (Ground Truth)"] / prov_land_mha) * 100

    fig_scatter, ax_sc = plt.subplots(figsize=(9, 9))
    stroke = [pe.withStroke(linewidth=3, foreground='white')]

    max_val = 0

    # Draw 1:1 line first so it sits behind the scatter points
    max_theoretical = 100.0 # Will dynamically scale it later

    for source in ["AAFC", "ACI"]:
        if source not in mean_p.columns: continue
        
        y_pct = (mean_p[source] / prov_land_mha) * 100
        y_std_pct = (std_p[source] / prov_land_mha) * 100
        
        c = colors[source]
        marker = 'o' if source == 'AAFC' else 's'
        
        # Error bars
        ax_sc.errorbar(
            cen_pct, y_pct,
            xerr=cen_std_pct, yerr=y_std_pct,
            fmt='none', ecolor=c, elinewidth=1.5, alpha=0.5, capsize=0, zorder=1
        )
        
        # Scatter dots
        ax_sc.scatter(
            cen_pct, y_pct,
            s=120, color=c, edgecolor='white', linewidth=1.5, zorder=3, label=f"{source} EO Data", marker=marker
        )

        current_max = max(cen_pct.max() + cen_std_pct.max(), y_pct.max() + y_std_pct.max())
        if current_max > max_val: max_val = current_max
        
        # Pearson r
        valid = (cen_pct > 0) | (y_pct > 0)
        if valid.sum() > 2:
            # Drop perfectly identical rows before correlation (e.g., zeros) if they skew too much, but standard is fine
            r_val = cen_pct[valid].corr(y_pct[valid])
            if pd.isna(r_val): r_val = 0.0
            
            offset = 0.94 if source == 'AAFC' else 0.88
            ax_sc.text(
                0.04, offset,
                f"{source} Pearson's $r$ = {r_val:.3f}",
                transform=ax_sc.transAxes, fontsize=14, fontweight='bold', color=c,
                verticalalignment='top', horizontalalignment='left',
                path_effects=stroke, zorder=5
            )
            
    max_val *= 1.15 # Add 15% padding
    ax_sc.plot([0, max_val], [0, max_val], color='#333333', linestyle='--',
               linewidth=2, zorder=2, label="1:1 Perfect Agreement")

    for prov in mean_p.index:
        x_val = cen_pct[prov]
        abbr = prov_abbr.get(prov, prov)
        
        # Place label near the highest dot for that province
        y_vals = []
        if "ACI" in mean_p.columns: y_vals.append((mean_p["ACI"][prov] / prov_land_mha[prov]) * 100)
        if "AAFC" in mean_p.columns: y_vals.append((mean_p["AAFC"][prov] / prov_land_mha[prov]) * 100)
        
        y_val = max(y_vals) if y_vals else 0
            
        ax_sc.text(
            x_val + (max_val * 0.015), y_val + (max_val * 0.015), abbr,
            fontsize=12, fontweight='bold', color='#34495e',
            va='bottom', ha='left', path_effects=stroke, zorder=4
        )

    ax_sc.set_xlim(0, max_val)
    ax_sc.set_ylim(0, max_val)
    
    ax_sc.set_xlabel("Census Area (% of Province Land Area)", fontsize=14, fontweight='bold', labelpad=12)
    ax_sc.set_ylabel("Satellite EO Area (% of Province Land Area)", fontsize=14, fontweight='bold', labelpad=12)
    ax_sc.set_title(title, fontsize=14, fontweight='bold', pad=20)

    ax_sc.spines['top'].set_visible(False)
    ax_sc.spines['right'].set_visible(False)
    ax_sc.spines['left'].set_color('#333333')
    ax_sc.spines['bottom'].set_color('#333333')

    ax_sc.legend(loc='lower right', frameon=False, fontsize=12)
    ax_sc.grid(True, linestyle='-', color='#ecf0f1', linewidth=1, zorder=0)

    plt.tight_layout()
    scatter_path = os.path.join(figs_dir, f"04_scatter_{filename_suffix}.png")
    plt.savefig(scatter_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved scatter plot to: {scatter_path}")

def main():
    data_dir = "../01_area_extraction/outputs"
    figs_dir = "./figs"
    os.makedirs(figs_dir, exist_ok=True)

    province_names = {
        10: "Newfoundland and Lab.", 11: "Prince Edward Island",
        12: "Nova Scotia", 13: "New Brunswick",
        24: "Quebec", 35: "Ontario",
        46: "Manitoba", 47: "Saskatchewan",
        48: "Alberta", 59: "British Columbia",
    }

    print("Loading datasets for scatter plot generation...")
    aafc = load_data(os.path.join(data_dir, "area_stats_lulc_30m.csv"), "AAFC")
    aci = load_data(os.path.join(data_dir, "area_stats_lulc_aci_30m.csv"), "ACI")
    census = load_data(os.path.join(data_dir, "area_stats_census_agr_30m.csv"), "Census (Ground Truth)")

    if census.empty:
        print("No census data found!")
        return

    aafc = aafc[aafc['Year'].isin([2015, 2020])]
    aci = aci[(aci['Year'] >= 2015) & (aci['Year'] <= 2020)]
    census = census[census['Year'].isin([2016, 2021])]

    combined = pd.concat([aafc, aci, census], ignore_index=True)
    combined = combined[combined["Province"].isin(province_names.keys())].copy()
    combined["Province_Name"] = combined["Province"].map(province_names)
    
    # 1. Cropland
    df_c0 = combined[combined['LULC_Class'] == 0].copy()
    mean_c0, std_c0 = get_pivots(df_c0)
    
    # 2. Managed Grassland
    df_c1 = combined[combined['LULC_Class'] == 1].copy()
    mean_c1, std_c1 = get_pivots(df_c1)
    
    # 3. Total Agriculture (Class 0 + Class 1)
    df_tot = combined.groupby(['Province', 'Source', 'Year'])['Area_Mha'].sum().reset_index()
    
    # Add province names back for total
    province_names = {
        10: "Newfoundland and Lab.", 11: "Prince Edward Island",
        12: "Nova Scotia", 13: "New Brunswick",
        24: "Quebec", 35: "Ontario",
        46: "Manitoba", 47: "Saskatchewan",
        48: "Alberta", 59: "British Columbia",
    }
    df_tot["Province_Name"] = df_tot["Province"].map(province_names)
    df_tot = df_tot.dropna(subset=['Province_Name'])

    tot_stats = df_tot.groupby(["Province_Name", "Source"], as_index=False).agg(
        mean_area=("Area_Mha", "mean"), std_area=("Area_Mha", "std")
    )
    tot_stats['std_area'] = tot_stats['std_area'].fillna(0)
    mean_tot = tot_stats.pivot(index="Province_Name", columns="Source", values="mean_area").fillna(0)
    std_tot = tot_stats.pivot(index="Province_Name", columns="Source", values="std_area").fillna(0)
    
    cols = ["AAFC", "ACI", "Census (Ground Truth)"]
    for c in cols:
        if c not in mean_tot.columns:
            mean_tot[c] = 0; std_tot[c] = 0
    mean_tot = mean_tot[cols]
    std_tot = std_tot[cols]

    # Okabe-Ito EO colors
    colors = {"AAFC": "#D55E00", "ACI": "#E69F00"}

    plot_scatter(mean_c0, std_c0, "Agreement in Mean Cropland Area (2015-2021 Epoch)\n(Normalized by Province Total Land Area)", "class_0_cropland", figs_dir, colors)
    plot_scatter(mean_c1, std_c1, "Agreement in Mean Managed Grassland Area (2015-2021 Epoch)\n(Normalized by Province Total Land Area)", "class_1_grassland", figs_dir, colors)
    plot_scatter(mean_tot, std_tot, "Agreement in Total Agricultural Area (2015-2021 Epoch)\n(Normalized by Province Total Land Area)", "total_agriculture", figs_dir, colors)

if __name__ == "__main__":
    main()
