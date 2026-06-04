import pandas as pd
import os


def main():
    data_dir = "./data"
    out_name = "census_area_by_province_year_sum_of_cropland_summerfallow_tame.csv"

    cropland_path = os.path.join(data_dir, "census_area_by_province_year_cropland.csv")
    summerfallow_path = os.path.join(data_dir, "census_area_by_province_year_summerfallow.csv")
    tame_path = os.path.join(data_dir, "census_area_by_province_year_tame.csv")

    cropland = pd.read_csv(cropland_path)
    summer = pd.read_csv(summerfallow_path)
    tame = pd.read_csv(tame_path)

    for df in (cropland, summer, tame):
        df["province"] = df["province"].astype(float).astype(int)
        df["time"] = df["time"].astype(int)

    cropland = cropland.rename(columns={"area_hectares": "area_cropland"})
    summer = summer.rename(columns={"area_hectares": "area_summerfallow"})
    tame = tame.rename(columns={"area_hectares": "area_tame"})

    merged = pd.merge(
        cropland[["province", "time", "area_cropland"]],
        summer[["province", "time", "area_summerfallow"]],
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
    merged["area_summerfallow"] = merged["area_summerfallow"].fillna(0.0)
    merged["area_tame"] = merged["area_tame"].fillna(0.0)

    merged["area_hectares"] = (
        merged["area_cropland"] + merged["area_summerfallow"] + merged["area_tame"]
    )

    out_cols = ["province", "lulc", "area_hectares", "time"]
    merged["lulc"] = 3.0
    merged = merged[out_cols].sort_values(["province", "time"]).reset_index(drop=True)

    out_path = os.path.join(data_dir, out_name)
    merged.to_csv(out_path, index=False)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
