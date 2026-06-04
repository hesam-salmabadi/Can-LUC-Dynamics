import pandas as pd
import os


ZONE_MAP = {
    10: "Maritimes",
    11: "Maritimes",
    12: "Maritimes",
    13: "Maritimes",
    24: "Quebec",
    35: "Ontario",
    46: "Prairies",
    47: "Prairies",
    48: "Prairies",
    59: "British Columbia",
}


def add_zone(df):
    df = df.copy()
    df["province"] = df["province"].astype(float).astype(int)
    df["zone"] = df["province"].map(ZONE_MAP)
    return df[df["zone"].notna()]


def aggregate_census(in_path, out_path):
    df = pd.read_csv(in_path)
    df = add_zone(df)
    df["time"] = df["time"].astype(int)

    grouped = (
        df.groupby(["zone", "time", "lulc"], as_index=False)["area_hectares"]
        .sum()
        .sort_values(["zone", "time"])
    )

    grouped.to_csv(out_path, index=False)


def aggregate_lulc(in_path, lulc_col, out_path):
    df = pd.read_csv(in_path)
    df = add_zone(df)
    df["time"] = df["time"].astype(int)
    df = df.rename(columns={lulc_col: "lulc"})
    df["lulc"] = df["lulc"].astype(float).astype(int)

    grouped = (
        df.groupby(["zone", "time", "lulc"], as_index=False)["area_hectares"]
        .sum()
        .sort_values(["zone", "time", "lulc"])
    )

    grouped.to_csv(out_path, index=False)


def main():
    data_dir = "./data"

    census_in = os.path.join(
        data_dir,
        "census_area_by_province_year_sum_of_cropland_summerfallow_tame.csv",
    )
    census_out = os.path.join(
        data_dir,
        "census_area_by_zone_year_sum_of_cropland_summerfallow_tame.csv",
    )

    aafc_in = os.path.join(data_dir, "lulc_area_by_province_year.csv")
    aafc_out = os.path.join(data_dir, "lulc_area_by_zone_year.csv")

    nrcan_in = os.path.join(data_dir, "lulc_area_by_province_year_nrcan.csv")
    nrcan_out = os.path.join(data_dir, "lulc_area_by_zone_year_nrcan.csv")

    aggregate_census(census_in, census_out)
    aggregate_lulc(aafc_in, "lulc", aafc_out)
    aggregate_lulc(nrcan_in, "lulc_nrcan", nrcan_out)

    print(f"Saved → {census_out}")
    print(f"Saved → {aafc_out}")
    print(f"Saved → {nrcan_out}")


if __name__ == "__main__":
    main()
