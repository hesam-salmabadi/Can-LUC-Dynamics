import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Patch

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

def get_can_pivots(df):
    yearly = df.groupby(["Year", "Source"], as_index=False).agg(Area_Mha=("Area_Mha", "sum"))
    stats = yearly.groupby("Source", as_index=False).agg(
        mean_area=("Area_Mha", "mean"), std_area=("Area_Mha", "std")
    )
    stats["Province_Name"] = "Canada Total"
    stats['std_area'] = stats['std_area'].fillna(0)
    mean_p = stats.pivot(index="Province_Name", columns="Source", values="mean_area").fillna(0)
    std_p = stats.pivot(index="Province_Name", columns="Source", values="std_area").fillna(0)
    cols = ["AAFC", "ACI", "Census (Ground Truth)"]
    for c in cols:
        if c not in mean_p.columns:
            mean_p[c] = 0
            std_p[c] = 0
    return mean_p[cols], std_p[cols]

def plot_standard_bar(mean_p, std_p, can_mean_p, can_std_p, title, filename_suffix, plot_colors, figs_dir):
    fig, (ax_can, ax_prov) = plt.subplots(
        2, 1, 
        figsize=(14, 12), 
        gridspec_kw={'height_ratios': [1.5, 8], 'hspace': 0.25}
    )
    
    # Draw Canada Top
    can_mean_p.plot(
        kind="barh", ax=ax_can, xerr=can_std_p, color=plot_colors, width=0.7,
        edgecolor="black", linewidth=1.0, error_kw=dict(ecolor='black', lw=1.5, capsize=4, capthick=1.5),
        legend=False
    )
    
    # Annotate Canada Top
    cen_val = can_mean_p.loc["Canada Total", "Census (Ground Truth)"]
    max_extent = (can_mean_p + can_std_p).values.max()
    if cen_val > 0:
        diff_texts = []
        for src in ["AAFC", "ACI"]:
            val = can_mean_p.loc["Canada Total", src]
            diff = val - cen_val
            pct = (diff / cen_val) * 100
            sign = "+" if diff > 0 else ""
            diff_texts.append(f"{src} Δ: {sign}{diff:.2f} Mha ({sign}{pct:.1f}%)")
        ax_can.text(
            max_extent + (max_extent * 0.02), 0, " | ".join(diff_texts), 
            va="center", fontsize=11, color="#34495e", fontstyle="italic", fontweight="bold"
        )
        
    ax_can.set_title(title, fontsize=16, fontweight="bold", pad=20)
    ax_can.set_ylabel("", fontsize=14)
    ax_can.set_xlabel("Canada Total Area (Million hectares)", fontsize=12)
    ax_can.spines['top'].set_visible(False)
    ax_can.spines['right'].set_visible(False)
    ax_can.grid(True, axis="x", linestyle="--", alpha=0.6, color="#bdc3c7")
    ax_can.set_xlim(0, max_extent * 1.5)
    ax_can.set_yticklabels(ax_can.get_yticklabels(), fontweight="bold", fontsize=13)
    
    # Draw Provinces Bottom
    mean_p.plot(
        kind="barh", ax=ax_prov, xerr=std_p, color=plot_colors, width=0.8,
        edgecolor="black", linewidth=1.0, error_kw=dict(ecolor='black', lw=1.5, capsize=4, capthick=1.5),
        legend=False
    )
    
    ax_prov.set_xlabel("Provincial Area (Million hectares)", fontsize=14, labelpad=10)
    ax_prov.set_ylabel("", fontsize=14)
    ax_prov.spines['top'].set_visible(False)
    ax_prov.spines['right'].set_visible(False)
    ax_prov.grid(True, axis="x", linestyle="--", alpha=0.6, color="#bdc3c7")
    ax_prov.tick_params(axis='both', which='major', labelsize=12)
    ax_prov.legend(title="", loc="lower right", fontsize=12, frameon=False)
    
    # Annotate Provinces Bottom
    max_prov_extent = (mean_p + std_p).values.max()
    x_offset = max_prov_extent * 0.02
    for idx, prov in enumerate(mean_p.index):
        cen_val_p = mean_p.loc[prov, "Census (Ground Truth)"]
        if cen_val_p > 0:
            diff_texts = []
            for src in ["AAFC", "ACI"]:
                val = mean_p.loc[prov, src]
                diff = val - cen_val_p
                pct = (diff / cen_val_p) * 100
                sign = "+" if diff > 0 else ""
                fmt_diff = f"{abs(diff):.3f}" if abs(diff) < 0.1 else f"{abs(diff):.2f}"
                diff_texts.append(f"{src} Δ: {sign}{fmt_diff} Mha ({sign}{pct:.1f}%)")
                
            local_max = (mean_p.loc[prov] + std_p.loc[prov]).max()
            ax_prov.text(
                local_max + x_offset, idx, " | ".join(diff_texts), 
                va="center", fontsize=10, color="#34495e", fontstyle="italic", fontweight="medium"
            )
            
    xmin, xmax = ax_prov.get_xlim()
    ax_prov.set_xlim(xmin, xmax + (max_prov_extent * 0.8))
    fig.align_ylabels([ax_can, ax_prov])
    plt.tight_layout()
    
    fig_path = os.path.join(figs_dir, f"02_compare_{filename_suffix}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename_suffix} to: {fig_path}")

def plot_stacked_bar(mean_c0, std_c0, mean_c1, std_c1, can_mean_c0, can_std_c0, can_mean_c1, can_std_c1, plot_colors, figs_dir):
    fig, (ax_can, ax_prov) = plt.subplots(
        2, 1, 
        figsize=(16, 14), 
        gridspec_kw={'height_ratios': [1.5, 8], 'hspace': 0.25}
    )

    def draw_stacked_bar(ax, m_c0, s_c0, m_c1, s_c1, is_top=False):
        m_c0.plot(
            kind="barh", ax=ax, xerr=s_c0, color=plot_colors, width=0.8,
            edgecolor="black", linewidth=1.0, error_kw=dict(ecolor='black', lw=1.5, capsize=4, capthick=1.5),
            legend=False
        )
        
        bar_containers = [c for c in ax.containers if type(c).__name__ == "BarContainer"]
        for i, source in enumerate(m_c0.columns):
            container = bar_containers[i] 
            y_positions, valid_widths, valid_lefts, valid_xerrs = [], [], [], []
            for j, rect in enumerate(container):
                if rect is not None:
                    y_positions.append(rect.get_y() + rect.get_height()/2.0)
                    valid_widths.append(m_c1[source].iloc[j])
                    valid_lefts.append(m_c0[source].iloc[j])
                    valid_xerrs.append(s_c1[source].iloc[j])
            if y_positions:
                ax.barh(
                    y=y_positions, width=valid_widths, left=valid_lefts, 
                    height=container[0].get_height(), color="#e0e0e0", 
                    edgecolor="black", linewidth=1.0, xerr=valid_xerrs,
                    error_kw=dict(ecolor='black', lw=1.5, capsize=4, capthick=1.5)
                )

        max_prov_extent = (m_c0 + s_c0 + m_c1 + s_c1).values.max()
        x_offset = max_prov_extent * 0.02
        for idx, prov in enumerate(m_c0.index):
            cen_c0 = m_c0.loc[prov, "Census (Ground Truth)"]
            cen_c1 = m_c1.loc[prov, "Census (Ground Truth)"]
            diff_texts = []
            for source in ["AAFC", "ACI"]:
                val_c0, val_c1 = m_c0.loc[prov, source], m_c1.loc[prov, source]
                tot_cen = cen_c0 + cen_c1
                tot_val = val_c0 + val_c1
                
                if tot_cen > 0:
                    diff_tot = tot_val - tot_cen
                    pct_tot = (diff_tot / tot_cen) * 100
                    sign_tot = "+" if diff_tot > 0 else ""
                    diff_texts.append(f"{source} Δ Total: {sign_tot}{abs(diff_tot):.2f} Mha ({sign_tot}{pct_tot:.1f}%)")

            local_max = 0
            for source in m_c0.columns:
                ext = m_c0.loc[prov, source] + s_c0.loc[prov, source] + m_c1.loc[prov, source] + s_c1.loc[prov, source]
                if ext > local_max: local_max = ext
                
            if diff_texts:
                ax.text(
                    local_max + x_offset, idx, "\n".join(diff_texts), 
                    va="center", fontsize=10 if not is_top else 11, 
                    color="#34495e", fontstyle="italic", fontweight="bold" if is_top else "medium"
                )
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin, xmax + (max_prov_extent * 0.6))

    draw_stacked_bar(ax_can, can_mean_c0, can_std_c0, can_mean_c1, can_std_c1, is_top=True)
    draw_stacked_bar(ax_prov, mean_c0, std_c0, mean_c1, std_c1, is_top=False)

    ax_can.set_title("Total Agricultural Area: Cropland (Base) + Managed Grassland (Stacked)", fontsize=16, fontweight="bold", pad=20)
    ax_can.set_ylabel("")
    ax_can.set_xlabel("Canada Total Area (Million hectares)", fontsize=12)
    ax_can.spines['top'].set_visible(False)
    ax_can.spines['right'].set_visible(False)
    ax_can.grid(True, axis="x", linestyle="--", alpha=0.6, color="#bdc3c7")
    ax_can.set_yticklabels(ax_can.get_yticklabels(), fontweight="bold", fontsize=13)

    ax_prov.set_xlabel("Provincial Area (Million hectares)", fontsize=14, labelpad=10)
    ax_prov.set_ylabel("")
    ax_prov.spines['top'].set_visible(False)
    ax_prov.spines['right'].set_visible(False)
    ax_prov.grid(True, axis="x", linestyle="--", alpha=0.6, color="#bdc3c7")
    ax_prov.tick_params(axis='both', which='major', labelsize=12)

    legend_elements = [
        Patch(facecolor=plot_colors[0], edgecolor='black', label='AAFC (Cropland Base)'),
        Patch(facecolor=plot_colors[1], edgecolor='black', label='ACI (Cropland Base)'),
        Patch(facecolor=plot_colors[2], edgecolor='black', label='Census (Cropland Base)'),
        Patch(facecolor="#e0e0e0", edgecolor='black', label='Managed Grassland (Stacked)')
    ]
    ax_prov.legend(handles=legend_elements, loc="lower right", fontsize=12, frameon=False)

    fig.align_ylabels([ax_can, ax_prov])
    plt.tight_layout()
    fig_path = os.path.join(figs_dir, "02_compare_classes_stacked_bar.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved stacked publication-ready bar chart to: {fig_path}")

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

    print("Loading datasets...")
    aafc = load_data(os.path.join(data_dir, "area_stats_lulc_30m.csv"), "AAFC")
    aci = load_data(os.path.join(data_dir, "area_stats_lulc_aci_30m.csv"), "ACI")
    census = load_data(os.path.join(data_dir, "area_stats_census_agr_30m.csv"), "Census (Ground Truth)")

    if census.empty:
        print("No valid data found.")
        return

    aafc = aafc[aafc['Year'].isin([2015, 2020])]
    aci = aci[(aci['Year'] >= 2015) & (aci['Year'] <= 2020)]
    census = census[census['Year'].isin([2016, 2021])]

    combined = pd.concat([aafc, aci, census], ignore_index=True)
    combined = combined[combined["Province"].isin(province_names.keys())].copy()
    combined["Province_Name"] = combined["Province"].map(province_names)

    df_c0 = combined[combined['LULC_Class'] == 0].copy()
    df_c1 = combined[combined['LULC_Class'] == 1].copy()

    mean_c0, std_c0 = get_pivots(df_c0)
    mean_c1, std_c1 = get_pivots(df_c1)
    
    all_provs = set(mean_c0.index).union(set(mean_c1.index))
    mean_c0 = mean_c0.reindex(all_provs).fillna(0)
    mean_c1 = mean_c1.reindex(all_provs).fillna(0)
    std_c0 = std_c0.reindex(all_provs).fillna(0)
    std_c1 = std_c1.reindex(all_provs).fillna(0)
    
    total_census = mean_c0.get("Census (Ground Truth)", 0) + mean_c1.get("Census (Ground Truth)", 0)
    sorted_provs = total_census.sort_values(ascending=True).index
    
    mean_c0 = mean_c0.reindex(sorted_provs)
    mean_c1 = mean_c1.reindex(sorted_provs)
    std_c0 = std_c0.reindex(sorted_provs)
    std_c1 = std_c1.reindex(sorted_provs)
    
    valid_idx = (mean_c0.sum(axis=1) + mean_c1.sum(axis=1)) > 0
    mean_c0 = mean_c0[valid_idx]
    mean_c1 = mean_c1[valid_idx]
    std_c0 = std_c0[valid_idx]
    std_c1 = std_c1[valid_idx]

    can_mean_c0, can_std_c0 = get_can_pivots(df_c0)
    can_mean_c1, can_std_c1 = get_can_pivots(df_c1)

    # ---------------------------------------------------------
    # COLOR PALETTE (Okabe-Ito Publication Standard)
    # AAFC: Vermilion, ACI: Golden Orange, Census: Sea Green
    # ---------------------------------------------------------
    plot_colors = ["#D55E00", "#E69F00", "#009E73"]

    # Plot 1: Cropland Only
    plot_standard_bar(
        mean_c0, std_c0, can_mean_c0, can_std_c0, 
        title="Mean Cropland Area (2015-2021 Epoch): Satellites vs Census",
        filename_suffix="class_0_cropland",
        plot_colors=plot_colors, figs_dir=figs_dir
    )

    # Plot 2: Grassland Only
    plot_standard_bar(
        mean_c1, std_c1, can_mean_c1, can_std_c1, 
        title="Mean Managed Grassland Area (2015-2021 Epoch): Satellites vs Census",
        filename_suffix="class_1_grassland",
        plot_colors=plot_colors, figs_dir=figs_dir
    )

    # Plot 3: Stacked
    plot_stacked_bar(
        mean_c0, std_c0, mean_c1, std_c1, 
        can_mean_c0, can_std_c0, can_mean_c1, can_std_c1, 
        plot_colors=plot_colors, figs_dir=figs_dir
    )

if __name__ == "__main__":
    main()
