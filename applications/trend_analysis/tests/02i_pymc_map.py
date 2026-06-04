import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
import arviz as az
import os
import sys
import warnings
warnings.filterwarnings("ignore")

try:
    import geopandas as gpd
except ImportError:
    print("-------------------------------------------------------------------")
    print("Error: 'geopandas' is not installed.")
    print("Please install it using 'pip install geopandas' to generate the map.")
    print("-------------------------------------------------------------------")
    sys.exit(1)

def set_publication_style():
    """Sets a global professional, high-impact aesthetic for matplotlib."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "figure.dpi": 300,
    })

START_YEAR = 2010

# Map our province codes to standard names in the geojson
province_mapping = {
    10: "Newfoundland and Labrador", 
    11: "Prince Edward Island", 
    12: "Nova Scotia", 
    13: "New Brunswick",
    24: "Quebec", 
    35: "Ontario", 
    46: "Manitoba", 
    47: "Saskatchewan",
    48: "Alberta", 
    59: "British Columbia"
}

def get_slopes(lulc_class, trace_dir):
    csv_path = "./data/lulc_area_by_province_year.csv"
    df = pd.read_csv(csv_path)
    df_target = df[(df["lulc"] == lulc_class) & (df["time"] >= START_YEAR)]
    
    slopes = {}
    for code, full_name in province_mapping.items():
        group_data = df_target[df_target["province"] == code].sort_values("time")
        if group_data.empty: continue
        
        trace_file = os.path.join(trace_dir, f"loglinear_trace_province_{code}.nc")
        if not os.path.exists(trace_file):
            trace_file = os.path.join(trace_dir, f"loglinear_trace_province_{float(code)}.nc")
        if not os.path.exists(trace_file): continue
            
        post = az.from_netcdf(trace_file).posterior
        b_s = post['b'].values.flatten()
        norm_slope = b_s * 100
        slopes[full_name] = np.mean(norm_slope)
    return slopes

def main():
    set_publication_style()
    print("Extracting slopes...")
    ag_slopes = get_slopes(3, "./data/posterior_traces_ag_aafc_province")

    print("Downloading Canada boundaries...")
    url = "https://raw.githubusercontent.com/codeforamerica/click_that_hood/master/public/data/canada.geojson"
    gdf = gpd.read_file(url)

    # -------------------------------------------------------------
    # Re-project to a standard Canadian CRS
    # EPSG:3347 (Statistics Canada Lambert) fixes the "flat" distortion
    # -------------------------------------------------------------
    print("Reprojecting to standard Canadian CRS (EPSG:3347)...")
    gdf = gdf.to_crs("EPSG:3347")

    # Add slopes to geodataframe
    gdf['ag_slope'] = gdf['name'].map(ag_slopes)

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))

    # Plot missing/northern provinces as a soft background gray (zorder=1)
    gdf.plot(ax=ax, color='#f4f6f8', edgecolor='#cccccc', linewidth=0.8, zorder=1)

    valid_gdf = gdf.dropna(subset=['ag_slope'])
    if not valid_gdf.empty:
        # Guarantee that 0 is exactly the center of the colormap (pure white)
        max_abs = max(abs(valid_gdf['ag_slope'].min()), abs(valid_gdf['ag_slope'].max()))
        norm = mcolors.TwoSlopeNorm(vcenter=0, vmin=-max_abs, vmax=max_abs)
        
        # Restore 'BrBG': Brown = negative (loss), Blue-Green = positive (growth)
        cmap = mpl.colormaps['BrBG']
        
        valid_gdf.plot(
            column='ag_slope', ax=ax, legend=False, 
            cmap=cmap, norm=norm,
            edgecolor='#555555', linewidth=1.0, zorder=2
        )
        
        # Create a beautiful, shrunken horizontal colorbar at the bottom
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        # shrink=0.5 makes the colorbar exactly half as wide, fixing the "too big" issue
        cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.03, pad=0.02, aspect=30, shrink=0.5)
        cbar.set_label("Agriculture Area Growth Rate (% / yr)", fontweight='bold', fontsize=13, labelpad=10)
        cbar.ax.tick_params(labelsize=12)

    ax.set_title("Projected Agricultural Land Transition in Canada", fontsize=20, fontweight='bold', pad=15)
    
    # Hide axis completely
    ax.axis('off')

    plt.tight_layout()
    os.makedirs('./figs', exist_ok=True)
    
    # Save both PNG and PDF with the new clear prefix '02i'
    out_png = './figs/02i_map_canada_ag_growth.png'
    out_pdf = './figs/02i_map_canada_ag_growth.pdf'
    
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor='white')
    plt.savefig(out_pdf, bbox_inches="tight", facecolor='white')
    print(f"Done! Saved:\n - {out_png}\n - {out_pdf}")

if __name__ == "__main__":
    main()
