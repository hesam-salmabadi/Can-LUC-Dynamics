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
    merged["source"] = "Census (cropland + summerfallow + tame)"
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


def trend_stats(df):
    x = df["time"].values.astype(float)
    y = df["area_hectares"].values.astype(float)
    if len(x) < 2:
        return np.nan, np.nan
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept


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

    census = load_census_ag(
        os.path.join(data_dir, "census_area_by_province_year_cropland.csv"),
        os.path.join(data_dir, "census_area_by_province_year_summerfallow.csv"),
        os.path.join(data_dir, "census_area_by_province_year_tame.csv"),
        start_year,
    )

    aafc = load_satellite_ag(
        os.path.join(data_dir, "lulc_area_by_province_year.csv"),
        lulc_col="lulc",
        area_col="area_hectares",
        start_year=start_year,
        source_name="AAFC (LULC class 3)",
    )

    nrcan = load_satellite_ag(
        os.path.join(data_dir, "lulc_area_by_province_year_nrcan.csv"),
        lulc_col="lulc_nrcan",
        area_col="area_hectares",
        start_year=start_year,
        source_name="NRCAN (LULC class 3)",
    )

    combined = pd.concat([census, aafc, nrcan], ignore_index=True)
    combined["area_mha"] = combined["area_hectares"] / 1e6

    canada_ts = combined.groupby(["time", "source"], as_index=False)["area_mha"].sum()
    canada_pivot = canada_ts.pivot_table(
        index="time",
        columns="source",
        values="area_mha",
        aggfunc="mean",
    ).sort_index()

    summary_rows = []
    for source, g in combined.groupby("source"):
        slope, intercept = trend_stats(g)
        summary_rows.append({
            "source": source,
            "years": f"{g['time'].min()}-{g['time'].max()}",
            "mean_area_mha": g["area_mha"].mean(),
            "trend_mha_per_year": slope / 1e6 if not np.isnan(slope) else np.nan,
        })

    summary = pd.DataFrame(summary_rows).sort_values("source")
    summary_path = os.path.join(data_dir, "ag_compare_2010_onward_summary.csv")
    summary.to_csv(summary_path, index=False)

    corr = canada_pivot.corr()

    print("\nMean area (Mha) and trend (Mha/year) from 2010 onward:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nCorrelation of annual time series (Mha):")
    print(corr.to_string(float_format=lambda x: f"{x:.3f}"))


    plt.figure(figsize=(10, 5.8))
    for source in canada_pivot.columns:
        plt.plot(canada_pivot.index, canada_pivot[source], marker="o", linewidth=2, label=source)
    plt.title("Agricultural Area Comparison (Canada total, 2010+)")
    plt.xlabel("Year")
    plt.ylabel("Area (Mha)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(figs_dir, "ag_compare_2010_onward.png")
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"\nSaved summary → {summary_path}")
    print(f"Saved plot → {fig_path}")

    years_by_source = {
        source: sorted(g["time"].unique().tolist())
        for source, g in combined.groupby("source")
    }
    print("\nYears available by source (2010+):")
    for source, years in years_by_source.items():
        print(f"- {source}: {years}")

    canada_means = canada_ts.groupby("source")["area_mha"].mean().sort_index()

    province_means = (
        combined.groupby(["province", "source"], as_index=False)["area_mha"].mean()
        .pivot_table(index="province", columns="source", values="area_mha")
        .sort_index()
    )

    sources = list(canada_means.index)
    latex_lines = []
    latex_lines.append("\\begin{tabular}{l" + "c" * len(sources) + "}")
    latex_lines.append("\\hline")
    latex_lines.append("Region & " + " & ".join(sources) + " \\")
    latex_lines.append("\\hline")
    canada_vals = " & ".join(f"{canada_means[src]:.2f}" for src in sources)
    latex_lines.append(f"Canada mean & {canada_vals} \\")
    latex_lines.append("\\hline")
    for prov, row in province_means.iterrows():
        prov_name = province_names.get(int(prov), str(prov))
        vals = [row.get(src, np.nan) for src in sources]
        val_str = " & ".join(f"{v:.2f}" if not np.isnan(v) else "" for v in vals)
        latex_lines.append(f"{prov_name} & {val_str} \\")
    latex_lines.append("\\hline")
    latex_lines.append("\\end{tabular}")

    print("\nLaTeX table (Mha, mean over available years since 2010):")
    print("\n".join(latex_lines))


if __name__ == "__main__":
    main()
