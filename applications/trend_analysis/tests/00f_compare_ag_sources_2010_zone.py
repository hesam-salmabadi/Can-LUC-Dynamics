import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def load_census_zone(csv_path, start_year):
    df = pd.read_csv(csv_path)
    df["time"] = df["time"].astype(int)
    df["zone"] = df["zone"].astype(str)
    df = df[(df["time"] >= start_year) & (df["lulc"] == 3.0)]
    df["source"] = "Census (cropland + summerfallow + tame)"
    return df[["zone", "time", "area_hectares", "source"]]


def load_lulc_zone(csv_path, lulc_col, start_year, source_name):
    df = pd.read_csv(csv_path)
    df = df.rename(columns={lulc_col: "lulc"})
    df["lulc"] = df["lulc"].astype(float).astype(int)
    df["time"] = df["time"].astype(int)
    df["zone"] = df["zone"].astype(str)
    df = df[(df["time"] >= start_year) & (df["lulc"] == 3)]
    df["source"] = source_name
    return df[["zone", "time", "area_hectares", "source"]]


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

    census = load_census_zone(
        os.path.join(data_dir, "census_area_by_zone_year_sum_of_cropland_summerfallow_tame.csv"),
        start_year,
    )

    aafc = load_lulc_zone(
        os.path.join(data_dir, "lulc_area_by_zone_year.csv"),
        lulc_col="lulc",
        start_year=start_year,
        source_name="AAFC (LULC class 3)",
    )

    nrcan = load_lulc_zone(
        os.path.join(data_dir, "lulc_area_by_zone_year_nrcan.csv"),
        lulc_col="lulc_nrcan",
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
    corr = canada_pivot.corr()

    summary_rows = []
    for source, g in combined.groupby("source"):
        slope, _ = trend_stats(g.groupby("time", as_index=False)["area_hectares"].sum())
        summary_rows.append({
            "source": source,
            "years": f"{g['time'].min()}-{g['time'].max()}",
            "mean_area_mha": g.groupby("time")["area_mha"].sum().mean(),
            "trend_mha_per_year": slope / 1e6 if not np.isnan(slope) else np.nan,
        })

    summary = pd.DataFrame(summary_rows).sort_values("source")
    summary_path = os.path.join(data_dir, "ag_compare_2010_onward_zone_summary.csv")
    summary.to_csv(summary_path, index=False)

    plt.figure(figsize=(10, 5.8))
    for source in canada_pivot.columns:
        plt.plot(canada_pivot.index, canada_pivot[source], marker="o", linewidth=2, label=source)
    plt.title("Agricultural Area Comparison (Zones total, 2010+)")
    plt.xlabel("Year")
    plt.ylabel("Area (Mha)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(figs_dir, "ag_compare_2010_onward_zone.png")
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close()

    years_by_source = {
        source: sorted(g["time"].unique().tolist())
        for source, g in combined.groupby("source")
    }

    print("\nMean area (Mha) and trend (Mha/year) from 2010 onward:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nCorrelation of annual time series (Mha):")
    print(corr.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nYears available by source (2010+):")
    for source, years in years_by_source.items():
        print(f"- {source}: {years}")

    zone_means = (
        combined.groupby(["zone", "source"], as_index=False)["area_mha"].mean()
        .pivot_table(index="zone", columns="source", values="area_mha")
        .sort_index()
    )
    canada_means = canada_ts.groupby("source")["area_mha"].mean().sort_index()

    sources = list(canada_means.index)
    latex_lines = []
    latex_lines.append("\\begin{tabular}{l" + "c" * len(sources) + "}")
    latex_lines.append("\\hline")
    latex_lines.append("Region & " + " & ".join(sources) + " \\")
    latex_lines.append("\\hline")
    canada_vals = " & ".join(f"{canada_means[src]:.2f}" for src in sources)
    latex_lines.append(f"Canada mean & {canada_vals} \\")
    latex_lines.append("\\hline")
    for zone, row in zone_means.iterrows():
        vals = [row.get(src, np.nan) for src in sources]
        val_str = " & ".join(f"{v:.2f}" if not np.isnan(v) else "" for v in vals)
        latex_lines.append(f"{zone} & {val_str} \\")
    latex_lines.append("\\hline")
    latex_lines.append("\\end{tabular}")

    print("\nLaTeX table (Mha, mean over available years since 2010):")
    print("\n".join(latex_lines))

    print(f"\nSaved summary → {summary_path}")
    print(f"Saved plot → {fig_path}")


if __name__ == "__main__":
    main()
