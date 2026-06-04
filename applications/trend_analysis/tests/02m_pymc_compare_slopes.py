import pandas as pd
import numpy as np
import arviz as az
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patheffects as pe
import os

def set_publication_style():
    """Sets a global professional, high-impact aesthetic for matplotlib."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 1.5,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.frameon": False,
        "figure.dpi": 300,
        "figure.autolayout": False,
    })

def main():
    set_publication_style()
    
    AG_CENSUS_DIR = './data/posterior_traces_ag_census_province'
    AG_AAFC_DIR = './data/posterior_traces_ag_aafc_province'
    FIGS_DIR = './figs'
    DATA_DIR = './data'
    
    os.makedirs(FIGS_DIR, exist_ok=True)
    
    # Filter to only southern provinces and use standard abbreviations
    province_codes = {
        10: "NL", 11: "PEI", 12: "NS", 13: "NB",
        24: "QC", 35: "ON", 46: "MB", 47: "SK",
        48: "AB", 59: "BC",
    }
    
    results = []

    print("Extracting slope parameters from Bayesian traces...")
    for code, name in province_codes.items():
        census_file = f"{AG_CENSUS_DIR}/linear_trace_province_{code}.nc"
        aafc_file = f"{AG_AAFC_DIR}/linear_trace_province_{code}.nc"
        
        # Handle cases where trace was saved with a float string
        if not os.path.exists(census_file):
            census_file = f"{AG_CENSUS_DIR}/linear_trace_province_{float(code)}.nc"
        if not os.path.exists(aafc_file):
            aafc_file = f"{AG_AAFC_DIR}/linear_trace_province_{float(code)}.nc"
            
        if os.path.exists(census_file) and os.path.exists(aafc_file):
            post_cen = az.from_netcdf(census_file).posterior['b'].values.flatten()
            post_aafc = az.from_netcdf(aafc_file).posterior['b'].values.flatten()
            
            cen_hdi = az.hdi(post_cen, hdi_prob=0.94)
            aafc_hdi = az.hdi(post_aafc, hdi_prob=0.94)
            
            # Convert values to Millions of Hectares (Mha) per year
            SCALE = 1e6

            results.append({
                'province_code': code,
                'province_name': name,
                'cen_mean': float(post_cen.mean()) / SCALE,
                'cen_hdi_lower': float(cen_hdi[0]) / SCALE,
                'cen_hdi_upper': float(cen_hdi[1]) / SCALE,
                'aafc_mean': float(post_aafc.mean()) / SCALE,
                'aafc_hdi_lower': float(aafc_hdi[0]) / SCALE,
                'aafc_hdi_upper': float(aafc_hdi[1]) / SCALE
            })
        else:
            print(f"  -> Skipping {name}: Missing trace files.")

    df = pd.DataFrame(results)
    
    if df.empty:
        print("No data extracted. Ensure the trace directories are correct. Exiting.")
        return
        
    df = df.sort_values(by='cen_mean', ascending=True).reset_index(drop=True)
    
    # Path effect to add a stark white border around text (highly readable)
    stroke = [pe.withStroke(linewidth=3, foreground='white')]
    
    # -----------------------------------------------------------------
    # 1. Grouped Forest Plot (Publication Ready)
    # -----------------------------------------------------------------
    print("Generating Grouped Forest Plot...")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    
    y_pos = np.arange(len(df))
    height = 0.22 # Tighter vertical offset
    
    # Zebra striping for ultra-clean readability across rows
    for i in range(len(df)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color='#f4f6f8', alpha=0.8, zorder=0)

    # Plot Census (Deep Blue)
    ax.errorbar(
        df['cen_mean'], y_pos - height, 
        xerr=[df['cen_mean'] - df['cen_hdi_lower'], df['cen_hdi_upper'] - df['cen_mean']], 
        fmt='o', color='#005b96', ecolor='#005b96', label='Census (Ground Truth)',
        markersize=9, markeredgecolor='white', markeredgewidth=1.2,
        linewidth=2.5, capsize=5, capthick=2, zorder=3
    )
    
    # Plot AAFC (Vermilion/Red)
    ax.errorbar(
        df['aafc_mean'], y_pos + height, 
        xerr=[df['aafc_mean'] - df['aafc_hdi_lower'], df['aafc_hdi_upper'] - df['aafc_mean']], 
        fmt='s', color='#d9534f', ecolor='#d9534f', label='AAFC',
        markersize=9, markeredgecolor='white', markeredgewidth=1.2,
        linewidth=2.5, capsize=5, capthick=2, zorder=3
    )
    
    # Zero-line
    ax.axvline(0, color='#2c3e50', linestyle='--', linewidth=1.5, zorder=1)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['province_name'], fontweight='bold')
    ax.set_xlabel("Rate of Change (Million hectares / year)", labelpad=12)
    ax.set_title("Annual Rate of Change in Agricultural Area\nMean and 94% HDI", pad=20, linespacing=1.5)
    
    # Clean up spines and colors
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#333333')
    ax.spines['bottom'].set_color('#333333')
    ax.tick_params(axis='x', colors='#333333')
    ax.tick_params(axis='y', colors='#333333')
    
    ax.legend(loc='lower right', frameon=False)
    ax.grid(True, axis='x', linestyle='-', color='#e0e0e0', linewidth=0.8, zorder=0)
    
    plt.tight_layout()
    forest_path = os.path.join(FIGS_DIR, "02m_slope_compare_forest.png")
    plt.savefig(forest_path, bbox_inches="tight")
    plt.close()
    
    # -----------------------------------------------------------------
    # 2. 1:1 Scatter Plot (Publication Ready)
    # -----------------------------------------------------------------
    print("Generating 1:1 Scatter Plot...")

    # Define distorted provinces (2011 flood artefact) and split the dataframe
    DISTORTED = {"SK", "MB"}
    df_clean = df[~df['province_name'].isin(DISTORTED)]
    df_distorted = df[df['province_name'].isin(DISTORTED)]

    # Correlation: all provinces vs. flood-distorted excluded
    r_all = df['cen_mean'].corr(df['aafc_mean'])
    r_clean = df_clean['cen_mean'].corr(df_clean['aafc_mean'])

    print(f"  Pearson's r (all 10 provinces):          {r_all:.2f}")
    print(f"  Pearson's r (excl. SK & MB flood years): {r_clean:.2f}")

    fig, ax = plt.subplots(figsize=(8.5, 8.5))

    sym_limit = 0.04

    # --- Error bars: distorted provinces (muted) ---
    ax.errorbar(
        df_distorted['cen_mean'], df_distorted['aafc_mean'],
        xerr=[df_distorted['cen_mean'] - df_distorted['cen_hdi_lower'],
              df_distorted['cen_hdi_upper'] - df_distorted['cen_mean']],
        yerr=[df_distorted['aafc_mean'] - df_distorted['aafc_hdi_lower'],
              df_distorted['aafc_hdi_upper'] - df_distorted['aafc_mean']],
        fmt='none', ecolor='#d0d0d0', elinewidth=1.2, capsize=0, zorder=1
    )

    # --- Error bars: clean provinces (standard) ---
    ax.errorbar(
        df_clean['cen_mean'], df_clean['aafc_mean'],
        xerr=[df_clean['cen_mean'] - df_clean['cen_hdi_lower'],
              df_clean['cen_hdi_upper'] - df_clean['cen_mean']],
        yerr=[df_clean['aafc_mean'] - df_clean['aafc_hdi_lower'],
              df_clean['aafc_hdi_upper'] - df_clean['aafc_mean']],
        fmt='none', ecolor='#b0bec5', elinewidth=1.5, capsize=0, zorder=1
    )

    # --- Markers: distorted provinces (hollow/grey, excluded from filtered r) ---
    ax.scatter(
        df_distorted['cen_mean'], df_distorted['aafc_mean'],
        s=120, color='white', edgecolor='#aaaaaa', linewidth=2,
        zorder=3, label="SK & MB (2011 flood distortion)"
    )

    # --- Markers: clean provinces (filled, used for filtered r) ---
    ax.scatter(
        df_clean['cen_mean'], df_clean['aafc_mean'],
        s=120, color='#2c3e50', edgecolor='white', linewidth=1.5,
        zorder=3, label="All other provinces"
    )

    # 1:1 Perfect Agreement line
    ax.plot(
        [-sym_limit, sym_limit], [-sym_limit, sym_limit],
        color='#e67e22', linestyle='--', linewidth=2, zorder=2, label="1:1 Perfect Agreement"
    )

    # Reference zero-axes
    ax.axhline(0, color='#95a5a6', linewidth=1.2, linestyle='-', zorder=1)
    ax.axvline(0, color='#95a5a6', linewidth=1.2, linestyle='-', zorder=1)

    # Province labels
    for i, row in df.iterrows():
        label_color = '#aaaaaa' if row['province_name'] in DISTORTED else '#34495e'
        ax.text(
            row['cen_mean'] + 0.0012, row['aafc_mean'], row['province_name'],
            fontsize=12, fontweight='bold', color=label_color,
            va='center', ha='left', path_effects=stroke, zorder=4
        )

    # Annotation box: both r values
    r_text = (
        f"All provinces:      $r$ = {r_all:.2f}\n"
        f"Excl. SK & MB:  $r$ = {r_clean:.2f}"
    )
    ax.text(
        0.04, 0.96, r_text,
        transform=ax.transAxes, fontsize=13, fontweight='bold', color='#2c3e50',
        verticalalignment='top', horizontalalignment='left',
        path_effects=stroke, zorder=5,
        linespacing=1.6
    )

    ax.set_xlim(-sym_limit, sym_limit)
    ax.set_ylim(-sym_limit, sym_limit)

    ax.set_xlabel("Census Estimated Rate of Change (Mha / year)", labelpad=12)
    ax.set_ylabel("AAFC Estimated Rate of Change (Mha / year)", labelpad=12)
    ax.set_title("Agreement in Growth Rates: AAFC vs. Census", pad=20)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#333333')
    ax.spines['bottom'].set_color('#333333')

    ax.legend(loc='lower right', frameon=False)
    ax.grid(True, linestyle='-', color='#ecf0f1', linewidth=1, zorder=0)

    plt.tight_layout()
    scatter_path = os.path.join(FIGS_DIR, "02m_slope_compare_scatter.png")
    plt.savefig(scatter_path, bbox_inches="tight")
    plt.close()
    
    # -----------------------------------------------------------------
    # 3. LaTeX Table
    # -----------------------------------------------------------------
    print("Generating LaTeX Summary Table...")
    
    latex_lines = []
    latex_lines.append("\\begin{table}[h]")
    latex_lines.append("    \\centering")
    latex_lines.append("    \\caption{Comparison of Annual Agricultural Area Change Rates (Mha/year)}")
    latex_lines.append("    \\begin{tabular}{lccc}")
    latex_lines.append("        \\hline")
    latex_lines.append("        \\textbf{Province} & \\textbf{Census Trend [94\\% HDI]} & \\textbf{AAFC Trend [94\\% HDI]} & \\textbf{Difference (AAFC - Census)} \\\\")
    latex_lines.append("        \\hline")
    
    for i, row in df.iterrows():
        cen_str = f"{row['cen_mean']:.4f} [{row['cen_hdi_lower']:.4f}, {row['cen_hdi_upper']:.4f}]"
        aafc_str = f"{row['aafc_mean']:.4f} [{row['aafc_hdi_lower']:.4f}, {row['aafc_hdi_upper']:.4f}]"
        diff = row['aafc_mean'] - row['cen_mean']
        diff_str = f"{diff:+.4f}"
        latex_lines.append(f"        {row['province_name']} & {cen_str} & {aafc_str} & {diff_str} \\\\")
        
    latex_lines.append("        \\hline")
    latex_lines.append("    \\end{tabular}")
    latex_lines.append("\\end{table}")
    
    latex_text = "\n".join(latex_lines)
    
    table_path = os.path.join(FIGS_DIR, "02m_slope_compare_table.txt")
    with open(table_path, "w") as f:
        f.write(latex_text)
        
    print(f"\nAll outputs successfully created!")
    print(f" -> Forest Plot:   {forest_path}")
    print(f" -> Scatter Plot:  {scatter_path}")
    print(f" -> LaTeX Table:   {table_path}")

if __name__ == "__main__":
    main()
