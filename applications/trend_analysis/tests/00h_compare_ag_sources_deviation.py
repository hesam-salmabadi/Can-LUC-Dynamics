import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import math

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

    province_names = {
        10: "Newfoundland and Labrador",
        11: "Prince Edward Island",
        12: "Nova Scotia",
        13: "New Brunswick",
        24: "Quebec",
        35: "Ontario",
        46: "Manitoba",
        47: "Saskatchewan",
        48: "Alberta",
        59: "British Columbia",
        60: "Yukon",
        61: "Northwest Territories",
        62: "Nunavut",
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
    combined["province_name"] = combined["province"].map(province_names)

    # 1. Plot small multiples (time series) for each province
    # Since Census and AAFC do not share the same years, we plot them together 
    # instead of subtracting them to avoid empty datasets.
    provinces = [p for p in province_names.values() if p in combined["province_name"].unique()]
    num_plots = len(provinces)
    cols = 3
    rows = math.ceil(num_plots / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.5 * rows), sharex=True)
    axes = axes.flatten()

    for i, prov in enumerate(provinces):
        ax = axes[i]
        prov_data = combined[combined["province_name"] == prov]
        
        # Plot Census
        c_data = prov_data[prov_data["source"] == "Census (Ground Truth)"].sort_values("time")
        if not c_data.empty:
            ax.plot(c_data["time"], c_data["area_mha"], marker="o", color="#27ae60", linewidth=2, label="Census")
        
        # Plot AAFC
        a_data = prov_data[prov_data["source"] == "AAFC"].sort_values("time")
        if not a_data.empty:
            ax.plot(a_data["time"], a_data["area_mha"], marker="s", color="#e67e22", linewidth=2, label="AAFC")
        
        ax.set_title(prov, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        
        y_max = prov_data["area_mha"].max()
        if not np.isnan(y_max) and y_max > 0:
            ax.set_ylim(0, y_max * 1.2)
        else:
            ax.set_ylim(0, 1)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    # Add single legend
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=2, fontsize=12)

    fig.supylabel("Agricultural Area (Million hectares)", x=0.08, fontsize=14, fontweight="bold")
    fig.supxlabel("Year", y=0.05, fontsize=14, fontweight="bold")
    fig.suptitle("AAFC vs Census Ground Truth Over Time (Province breakdown)", fontsize=18, fontweight="bold", y=1.1)
    
    plt.tight_layout()
    fig_path = os.path.join(figs_dir, "00h_ag_compare_timeseries.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved provincial timeseries plot to: {fig_path}")

    # 2. Plot overall Canada total over time
    canada_totals = combined.groupby(["time", "source"], as_index=False)["area_mha"].sum()
    
    plt.figure(figsize=(8, 5))
    
    c_tot = canada_totals[canada_totals["source"] == "Census (Ground Truth)"].sort_values("time")
    plt.plot(c_tot["time"], c_tot["area_mha"], marker="o", color="#27ae60", linewidth=2, label="Census")
    
    a_tot = canada_totals[canada_totals["source"] == "AAFC"].sort_values("time")
    plt.plot(a_tot["time"], a_tot["area_mha"], marker="s", color="#e67e22", linewidth=2, label="AAFC")
    
    plt.title("Canada Total: AAFC vs Census Area Over Time", fontsize=14, fontweight="bold")
    plt.xlabel("Year", fontsize=12)
    plt.ylabel("Area (Million hectares)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    
    fig_path_canada = os.path.join(figs_dir, "00h_ag_compare_timeseries_canada.png")
    plt.savefig(fig_path_canada, dpi=200, bbox_inches="tight")
    plt.close()
    
    print(f"Saved Canada total timeseries plot to: {fig_path_canada}")

if __name__ == "__main__":
    main()
