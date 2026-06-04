import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def load_census_ag(cropland_path, summerfallow_path, tame_path, start_year):
    cropland = pd.read_csv(cropland_path)
    summer = pd.read_csv(summerfallow_path)
    tame = pd.read_csv(tame_path)

    for df in (cropland, summer, tame):
        df["province"] = df["province"].astype(float).astype(int)
        df["time"] = df["time"].astype(int)

    cropland = cropland.rename(columns={"area_hectares": "area_cropland"})
    summer = summer.rename(columns={"area_hectares": "area_summer"})
    tame = tame.rename(columns={"area_hectares": "area_tame"})

    merged = pd.merge(
        cropland[["province", "time", "area_cropland"]],
        summer[["province", "time", "area_summer"]],
        on=["province", "time"],
        how="outer",
    )

    merged = pd.merge(
        merged,
        tame[["province", "time", "area_tame"]],
        on=["province", "time"],
        how="outer",
    )

    merged["area_cropland"] = merged["area_cropland"].fillna(0.0)
    merged["area_summer"] = merged["area_summer"].fillna(0.0)
    merged["area_tame"] = merged["area_tame"].fillna(0.0)
    merged["area_hectares"] = merged["area_cropland"] + merged["area_summer"] + merged["area_tame"]
    merged = merged[merged["time"] >= start_year]
    merged["source"] = "Census (Ground Truth)"
    return merged[["province", "time", "area_hectares", "source"]]


def load_satellite_ag(csv_path, lulc_col, area_col, start_year, source_name):
    df = pd.read_csv(csv_path)
    df = df.rename(columns={lulc_col: "lulc_class", area_col: "area_hectares"})
    df["lulc_class"] = df["lulc_class"].astype(float).astype(int)
    df["province"] = df["province"].astype(float).astype(int)
    df["time"] = df["time"].astype(int)

    df = df[(df["lulc_class"] == 3) & (df["time"] >= start_year)]
    df["source"] = source_name
    return df[["province", "time", "area_hectares", "source"]]


def main():
    start_year = 2010
    data_dir = "./data"
    figs_dir = "./figs"
    os.makedirs(figs_dir, exist_ok=True)

    # Filter to only southern provinces (Removed Nunavut, NWT, Yukon)
    province_names = {
        10: "Newfoundland and Lab.",
        11: "Prince Edward Island",
        12: "Nova Scotia",
        13: "New Brunswick",
        24: "Quebec",
        35: "Ontario",
        46: "Manitoba",
        47: "Saskatchewan",
        48: "Alberta",
        59: "British Columbia",
    }

    # Load Census Data
    census = load_census_ag(
        os.path.join(data_dir, "census_area_by_province_year_cropland.csv"),
        os.path.join(data_dir, "census_area_by_province_year_summerfallow.csv"),
        os.path.join(data_dir, "census_area_by_province_year_tame.csv"),
        start_year,
    )

    # Load AAFC Data
    aafc = load_satellite_ag(
        os.path.join(data_dir, "lulc_area_by_province_year.csv"),
        lulc_col="lulc",
        area_col="area_hectares",
        start_year=start_year,
        source_name="AAFC",
    )

    combined = pd.concat([census, aafc], ignore_index=True)
    combined["area_mha"] = combined["area_hectares"] / 1e6
    
    # Filter only the specified southern provinces
    combined = combined[combined["province"].isin(province_names.keys())].copy()

    # ---------------------------------------------------------
    # 1. Provincial Stats
    # ---------------------------------------------------------
    stats_df = combined.groupby(["province", "source"], as_index=False).agg(
        mean_area=("area_mha", "mean"),
        std_area=("area_mha", "std")
    )
    stats_df["province_name"] = stats_df["province"].map(province_names)

    mean_pivot = stats_df.pivot(index="province_name", columns="source", values="mean_area")
    std_pivot = stats_df.pivot(index="province_name", columns="source", values="std_area").fillna(0)

    # Sort provinces by their true Census area for better visual organization
    mean_pivot = mean_pivot.sort_values(by="Census (Ground Truth)", ascending=True)
    std_pivot = std_pivot.reindex(mean_pivot.index)

    # ---------------------------------------------------------
    # 2. Canada Total Stats
    # ---------------------------------------------------------
    # First sum across provinces for each year, then take mean/std across years
    canada_yearly = combined.groupby(["time", "source"], as_index=False).agg(
        area_mha=("area_mha", "sum")
    )
    canada_stats = canada_yearly.groupby("source", as_index=False).agg(
        mean_area=("area_mha", "mean"),
        std_area=("area_mha", "std")
    )
    canada_stats["province_name"] = "Canada Total"
    
    can_mean_pivot = canada_stats.pivot(index="province_name", columns="source", values="mean_area")
    can_std_pivot = canada_stats.pivot(index="province_name", columns="source", values="std_area").fillna(0)

    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    colors = ["#D55E00", "#0072B2"] # Vermilion (AAFC), Blue (Census)
    
    fig, (ax_can, ax_prov) = plt.subplots(
        2, 1, 
        figsize=(12, 11), 
        gridspec_kw={'height_ratios': [1.2, 8], 'hspace': 0.25}
    )

    # --- Top Subplot: Canada Total ---
    can_mean_pivot.plot(
        kind="barh", ax=ax_can, xerr=can_std_pivot, color=colors, width=0.6,
        edgecolor="black", linewidth=1.0, error_kw=dict(ecolor='black', lw=1.5, capsize=4, capthick=1.5),
        legend=False # Suppress default pandas legend
    )
    
    can_val_aafc = can_mean_pivot.loc["Canada Total", "AAFC"]
    can_val_census = can_mean_pivot.loc["Canada Total", "Census (Ground Truth)"]
    can_std_aafc = can_std_pivot.loc["Canada Total", "AAFC"]
    can_std_census = can_std_pivot.loc["Canada Total", "Census (Ground Truth)"]
    
    can_max_bar = max(can_val_aafc + can_std_aafc, can_val_census + can_std_census)
    
    # Calculate directional difference
    can_diff = can_val_aafc - can_val_census
    can_pct = (can_diff / can_val_census) * 100 if can_val_census > 0 else 0
    can_sign = "+" if can_diff > 0 else ""
    
    # Annotate Canada bar
    ax_can.text(
        can_max_bar + (can_mean_pivot.values.max() * 0.015), 
        0, 
        f"Δ = {can_sign}{can_diff:.2f} Mha ({can_sign}{can_pct:.1f}%)", 
        va="center", fontsize=13, color="#34495e", fontstyle="italic", fontweight="bold"
    )
    
    ax_can.set_title("Mean Agricultural Area (2010+): AAFC vs Census Ground Truth", fontsize=16, fontweight="bold", pad=20)
    ax_can.set_ylabel("", fontsize=14)
    ax_can.set_xlabel("Canada Total Area (Million hectares)", fontsize=12)
    ax_can.spines['top'].set_visible(False)
    ax_can.spines['right'].set_visible(False)
    ax_can.grid(True, axis="x", linestyle="--", alpha=0.6, color="#bdc3c7")
    ax_can.set_xlim(0, can_max_bar * 1.35)
    ax_can.set_yticklabels(ax_can.get_yticklabels(), fontweight="bold", fontsize=13)

    # --- Bottom Subplot: Provincial Breakdown ---
    mean_pivot.plot(
        kind="barh", ax=ax_prov, xerr=std_pivot, color=colors, width=0.75,
        edgecolor="black", linewidth=1.0, error_kw=dict(ecolor='black', lw=1.5, capsize=4, capthick=1.5),
        legend=False # We will manually place it below
    )

    ax_prov.set_xlabel("Provincial Area (Million hectares)", fontsize=14, labelpad=10)
    ax_prov.set_ylabel("", fontsize=14)
    ax_prov.spines['top'].set_visible(False)
    ax_prov.spines['right'].set_visible(False)
    ax_prov.grid(True, axis="x", linestyle="--", alpha=0.6, color="#bdc3c7")
    ax_prov.tick_params(axis='both', which='major', labelsize=12)
    ax_prov.legend(title="", loc="lower right", fontsize=12, frameon=False)

    max_plot_val = mean_pivot.values.max()
    x_offset = max_plot_val * 0.015 

    for idx, prov in enumerate(mean_pivot.index):
        val_aafc = mean_pivot.loc[prov, "AAFC"]
        val_census = mean_pivot.loc[prov, "Census (Ground Truth)"]
        std_aafc = std_pivot.loc[prov, "AAFC"]
        std_census = std_pivot.loc[prov, "Census (Ground Truth)"]
        
        max_bar_extent = max(val_aafc + std_aafc, val_census + std_census)
        
        # Calculate directional difference
        diff = val_aafc - val_census
        pct_diff = (diff / val_census) * 100 if val_census > 0 else 0
        sign = "+" if diff > 0 else ""
        
        fmt_diff = f"{abs(diff):.3f}" if abs(diff) < 0.1 else f"{abs(diff):.2f}"
        
        # Annotate Province bars
        ax_prov.text(
            max_bar_extent + x_offset, 
            idx, 
            f"Δ = {sign}{fmt_diff} Mha ({sign}{pct_diff:.1f}%)", 
            va="center", fontsize=11, color="#34495e", fontstyle="italic", fontweight="medium"
        )
    
    xmin, xmax = ax_prov.get_xlim()
    ax_prov.set_xlim(xmin, xmax + (max_plot_val * 0.28))

    # Align the y-axis labels to look perfectly neat
    fig.align_ylabels([ax_can, ax_prov])

    plt.tight_layout()
    
    fig_path = os.path.join(figs_dir, "00g_ag_compare_bar.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight") # 300 DPI for publication
    plt.savefig(fig_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------
    # 3. Export Scatter Plot (Agreement) — normalized by province land area
    # ---------------------------------------------------------
    import matplotlib.patheffects as pe

    # Statistics Canada province total land areas (hectares)
    # Source: Statistics Canada, Land and freshwater area, by province and territory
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

    # Convert Mha → % of province total land area
    # mean_pivot values are already in Mha; convert province areas to Mha for consistency
    prov_land_mha = pd.Series({
        prov: province_land_area_ha[prov] / 1e6
        for prov in mean_pivot.index
    })

    cen_pct = (mean_pivot["Census (Ground Truth)"] / prov_land_mha) * 100
    aafc_pct = (mean_pivot["AAFC"] / prov_land_mha) * 100
    cen_std_pct = (std_pivot["Census (Ground Truth)"] / prov_land_mha) * 100
    aafc_std_pct = (std_pivot["AAFC"] / prov_land_mha) * 100

    fig_scatter, ax_sc = plt.subplots(figsize=(8.5, 8.5))

    stroke = [pe.withStroke(linewidth=3, foreground='white')]

    # Error bars
    ax_sc.errorbar(
        cen_pct, aafc_pct,
        xerr=cen_std_pct, yerr=aafc_std_pct,
        fmt='none', ecolor='#b0bec5', elinewidth=1.5, capsize=0, zorder=1
    )

    # Scatter dots
    ax_sc.scatter(
        cen_pct, aafc_pct,
        s=120, color='#2c3e50', edgecolor='white', linewidth=1.5, zorder=3
    )

    # 1:1 Line
    max_val = max(cen_pct.max() + cen_std_pct.max(),
                  aafc_pct.max() + aafc_std_pct.max()) * 1.1
    ax_sc.plot([0, max_val], [0, max_val], color='#e67e22', linestyle='--',
               linewidth=2, zorder=2, label="1:1 Perfect Agreement")

    # Province labels
    for prov in mean_pivot.index:
        x_val = cen_pct[prov]
        y_val = aafc_pct[prov]
        abbr = prov_abbr.get(prov, prov)
        ax_sc.text(
            x_val + (max_val * 0.015), y_val, abbr,
            fontsize=12, fontweight='bold', color='#34495e',
            va='center', ha='left', path_effects=stroke, zorder=4
        )

    ax_sc.set_xlim(0, max_val)
    ax_sc.set_ylim(0, max_val)

    # Pearson r across all 10 provinces (normalization already accounts for size differences)
    r_all = cen_pct.corr(aafc_pct)

    ax_sc.text(
        0.04, 0.96,
        f"Pearson's $r$ = {r_all:.3f}",
        transform=ax_sc.transAxes, fontsize=15, fontweight='bold', color='#2c3e50',
        verticalalignment='top', horizontalalignment='left',
        path_effects=stroke, zorder=5
    )

    ax_sc.set_xlabel("Census Agricultural Area (% of Province Land Area)", fontsize=14, fontweight='bold', labelpad=12)
    ax_sc.set_ylabel("AAFC Agricultural Area (% of Province Land Area)", fontsize=14, fontweight='bold', labelpad=12)
    ax_sc.set_title("Agreement in Mean Agricultural Area: AAFC vs. Census\n(Normalized by Province Total Land Area)", fontsize=14, fontweight='bold', pad=20)

    ax_sc.spines['top'].set_visible(False)
    ax_sc.spines['right'].set_visible(False)
    ax_sc.spines['left'].set_color('#333333')
    ax_sc.spines['bottom'].set_color('#333333')

    ax_sc.legend(loc='lower right', frameon=False, fontsize=12)
    ax_sc.grid(True, linestyle='-', color='#ecf0f1', linewidth=1, zorder=0)

    plt.tight_layout()
    scatter_path = os.path.join(figs_dir, "00g_ag_compare_scatter.png")
    plt.savefig(scatter_path, dpi=300, bbox_inches="tight")
    plt.savefig(scatter_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------
    # 4. Export LaTeX Table
    # ---------------------------------------------------------
    latex_lines = []
    latex_lines.append("\\begin{table}[h]")
    latex_lines.append("    \\centering")
    latex_lines.append("    \\caption{Comparison of Mean Agricultural Area (2010+) (Mha)}")
    latex_lines.append("    \\begin{tabular}{lcccc}")
    latex_lines.append("        \\hline")
    latex_lines.append("        \\textbf{Region} & \\textbf{Census Area [Mean $\\pm$ SD]} & \\textbf{AAFC Area [Mean $\\pm$ SD]} & \\textbf{Difference (Mha)} & \\textbf{Difference (\\%)} \\\\")
    latex_lines.append("        \\hline")

    # Add Canada Total first
    can_val_aafc = can_mean_pivot.loc["Canada Total", "AAFC"]
    can_val_census = can_mean_pivot.loc["Canada Total", "Census (Ground Truth)"]
    can_std_aafc = can_std_pivot.loc["Canada Total", "AAFC"]
    can_std_census = can_std_pivot.loc["Canada Total", "Census (Ground Truth)"]
    
    can_diff = can_val_aafc - can_val_census
    can_pct = (can_diff / can_val_census) * 100 if can_val_census > 0 else 0
    can_sign = "+" if can_diff > 0 else ""
    
    cen_str = f"{can_val_census:.2f} $\\pm$ {can_std_census:.2f}"
    aafc_str = f"{can_val_aafc:.2f} $\\pm$ {can_std_aafc:.2f}"
    diff_str = f"{can_sign}{abs(can_diff):.2f}"
    pct_str = f"{can_sign}{abs(can_pct):.1f}\\%"
    
    latex_lines.append(f"        \\textbf{{Canada Total}} & \\textbf{{{cen_str}}} & \\textbf{{{aafc_str}}} & \\textbf{{{diff_str}}} & \\textbf{{{pct_str}}} \\\\")
    latex_lines.append("        \\hline")

    # Add Provinces
    for prov in mean_pivot.index:
        val_aafc = mean_pivot.loc[prov, "AAFC"]
        val_census = mean_pivot.loc[prov, "Census (Ground Truth)"]
        std_aafc = std_pivot.loc[prov, "AAFC"]
        std_census = std_pivot.loc[prov, "Census (Ground Truth)"]
        
        diff = val_aafc - val_census
        pct_diff = (diff / val_census) * 100 if val_census > 0 else 0
        sign = "+" if diff > 0 else ""
        
        fmt_diff = f"{abs(diff):.3f}" if abs(diff) < 0.1 else f"{abs(diff):.2f}"
        
        cen_str = f"{val_census:.3f} $\\pm$ {std_census:.3f}" if val_census < 0.1 else f"{val_census:.2f} $\\pm$ {std_census:.2f}"
        aafc_str = f"{val_aafc:.3f} $\\pm$ {std_aafc:.3f}" if val_aafc < 0.1 else f"{val_aafc:.2f} $\\pm$ {std_aafc:.2f}"
        diff_str = f"{sign}{fmt_diff}"
        pct_str = f"{sign}{abs(pct_diff):.1f}\\%"
        
        latex_lines.append(f"        {prov} & {cen_str} & {aafc_str} & {diff_str} & {pct_str} \\\\")
        
    latex_lines.append("        \\hline")
    latex_lines.append("    \\end{tabular}")
    latex_lines.append("\\end{table}")
    
    latex_text = "\n".join(latex_lines)
    
    table_path = os.path.join(figs_dir, "00g_ag_compare_table.txt")
    with open(table_path, "w") as f:
        f.write(latex_text)

    print(f"Saved publication-ready grouped bar chart to: {fig_path}")
    print(f"Saved LaTeX summary table to: {table_path}")

if __name__ == "__main__":
    main()
