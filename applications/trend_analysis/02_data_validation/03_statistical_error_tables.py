import pandas as pd
import numpy as np
import os

def load_data(csv_path, source_name):
    if not os.path.exists(csv_path):
        return pd.DataFrame()
        
    df = pd.read_csv(csv_path)
    # Total Agriculture Area = Cropland (0) alone. Class 1 (Grassland) is
    # unmanaged/native land cover, not agriculture -- do not sum it in.
    # (Pasture/Forage, ACI code 122, already lives inside class 0.)
    df = df[df['LULC_Class'] == 0]
    agg = df.groupby(['Province', 'Year'])['Area_Hectares'].sum().reset_index()
    agg['Source'] = source_name
    agg['Area_Mha'] = agg['Area_Hectares'] / 1e6
    return agg

def main():
    data_dir = "../01_area_extraction/outputs"
    figs_dir = "./figs"
    os.makedirs(figs_dir, exist_ok=True)

    macro_zones = {
        "Atlantic": [10, 11, 12, 13],
        "Eastern Canada": [24, 35],
        "Prairies": [46, 47, 48],
        "British Columbia": [59]
    }
    
    # Reverse mapping for easy lookup
    prov_to_zone = {}
    for zone, provs in macro_zones.items():
        for p in provs:
            prov_to_zone[p] = zone

    print("Loading datasets...")
    aafc = load_data(os.path.join(data_dir, "area_stats_lulc_30m.csv"), "AAFC")
    aci = load_data(os.path.join(data_dir, "area_stats_lulc_aci_30m.csv"), "ACI")
    census = load_data(os.path.join(data_dir, "area_stats_census_agr_30m.csv"), "Census")

    if census.empty:
        print("No census data found.")
        return

    # Calculate the average area for the 2015-2021 Epoch to smooth out single-year anomalies
    aafc_avg = aafc[aafc['Year'].isin([2015, 2020])].groupby('Province')['Area_Mha'].mean().reset_index()
    aci_avg = aci[(aci['Year'] >= 2015) & (aci['Year'] <= 2020)].groupby('Province')['Area_Mha'].mean().reset_index()
    census_avg = census[census['Year'].isin([2016, 2021])].groupby('Province')['Area_Mha'].mean().reset_index()

    # Rename columns for merging
    aafc_avg.rename(columns={'Area_Mha': 'Area_Mha_Sat'}, inplace=True)
    aci_avg.rename(columns={'Area_Mha': 'Area_Mha_Sat'}, inplace=True)
    census_avg.rename(columns={'Area_Mha': 'Area_Mha_Census'}, inplace=True)

    # Now merge AAFC and ACI with the Census averages to calculate absolute errors
    def calculate_errors(sat_avg, sat_name):
        if sat_avg.empty:
            return pd.DataFrame()
            
        merged = pd.merge(sat_avg, census_avg, on='Province')
        
        merged['Zone'] = merged['Province'].map(prov_to_zone)
        # Absolute difference (error)
        merged['Absolute_Error'] = abs(merged['Area_Mha_Sat'] - merged['Area_Mha_Census'])
        # Percentage difference
        merged['Percentage_Error'] = (merged['Absolute_Error'] / merged['Area_Mha_Census']) * 100
        
        # Calculate Mean Absolute Error (MAE) and Mean Absolute Percentage Error (MAPE) per Zone
        zone_errors = merged.groupby('Zone').agg({
            'Area_Mha_Census': 'sum',
            'Absolute_Error': 'mean',
            'Percentage_Error': 'mean'
        }).reset_index()
        
        zone_errors.rename(columns={
            'Area_Mha_Census': 'Census Area (Mha)',
            'Absolute_Error': f'{sat_name} MAE (Mha)',
            'Percentage_Error': f'{sat_name} MAPE (%)'
        }, inplace=True)
        
        return zone_errors

    aafc_errors = calculate_errors(aafc_avg, "AAFC")
    aci_errors = calculate_errors(aci_avg, "ACI")

    if aafc_errors.empty and aci_errors.empty:
        print("No error metrics could be calculated.")
        return
        
    if not aafc_errors.empty and not aci_errors.empty:
        final_errors = pd.merge(aafc_errors, aci_errors, on=['Zone', 'Census Area (Mha)'], how='outer')
    elif not aafc_errors.empty:
        final_errors = aafc_errors
    else:
        final_errors = aci_errors

    final_errors = final_errors.fillna("N/A")

    # Generate LaTeX Table for Publication
    latex_lines = []
    latex_lines.append("\\begin{table}[h]")
    latex_lines.append("    \\centering")
    latex_lines.append("    \\caption{Validation Error Metrics by Geographical Zone for Total Agricultural Area. Ground truth Census data represents the sum of Cropland, Summerfallow, and Tame/Seeded Pasture. Satellite Earth Observation data (AAFC and ACI) represents Class 0 (Cropland, which includes forage/pasture). Error metrics are averaged across the 2015-2021 epoch.}")
    
    cols = len(final_errors.columns)
    col_def = "l" + "c" * (cols - 1)
    latex_lines.append(f"    \\begin{{tabular}}{{{col_def}}}")
    latex_lines.append("        \\hline")
    
    headers = " & ".join([str(c) for c in final_errors.columns])
    latex_lines.append(f"        {headers} \\\\")
    latex_lines.append("        \\hline")
    
    for _, row in final_errors.iterrows():
        row_str = " & ".join([
            str(row[c]) if isinstance(row[c], str) else f"{row[c]:.2f}" 
            for c in final_errors.columns
        ])
        latex_lines.append(f"        {row_str} \\\\")
        
    latex_lines.append("        \\hline")
    latex_lines.append("    \\end{tabular}")
    latex_lines.append("\\end{table}")

    latex_text = "\n".join(latex_lines)
    
    table_path = os.path.join(figs_dir, "03_publication_table.txt")
    with open(table_path, "w") as f:
        f.write(latex_text)

    print(f"\nCalculated Error Metrics by Zone:")
    print("-" * 60)
    print(final_errors.to_string(index=False))
    print("-" * 60)
    print(f"\nSaved LaTeX summary table to: {table_path}")

if __name__ == "__main__":
    main()
