import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
import os
import warnings

# Suppress PyMC warnings for a clean console
warnings.filterwarnings('ignore')

# === 1. Configuration ===
target_lulc_classes = [0,1]  # List of classes to combine (e.g., [0, 1] or just [3])
start_year = 2010      # <--- NEW: Set the earliest year of data you want to include
forecast_end = 2040    # <--- NEW: Set how far into the future to predict

DATASETS = {
    ########## Census Area Statistics ##########
    "census_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_census_agr.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "census_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_census_agr.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
    ########## AAFC Area Statistics ##########
    "aafc_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_30m.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "aafc_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_30m.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
    ########## NRCAN Area Statistics ##########
    "nrcan_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_nrcan_30m.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "nrcan_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_nrcan_30m.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
    ########## ACI Area Statistics ##########
    "aci_province": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_aci_30m.csv",
        "group_col": "Province",
        "lulc_col": "LULC_Class",
    },
    "aci_zone": {
        "csv_path": "../01_area_extraction/outputs/area_stats_lulc_aci_30m.csv",
        "group_col": "zone",
        "lulc_col": "LULC_Class",
    },
}

province_codes = {
    10: "Newfoundland and Labrador", 11: "Prince Edward Island", 
    12: "Nova Scotia", 13: "New Brunswick", 
    24: "Quebec", 35: "Ontario", 
    46: "Manitoba", 47: "Saskatchewan", 
    48: "Alberta", 59: "British Columbia", 
    60: "Yukon", 61: "Northwest Territories", 62: "Nunavut"
}

zone_mapping = {
    10: "Maritimes", 11: "Maritimes", 12: "Maritimes", 13: "Maritimes",
    24: "Central Canada", 35: "Central Canada",
    46: "Prairies", 47: "Prairies", 48: "Prairies",
    59: "British Columbia",
    60: "North", 61: "North", 62: "North"
}

for dataset_key, cfg in DATASETS.items():
    csv_path = cfg["csv_path"]
    group_col = cfg["group_col"]
    lulc_col = cfg["lulc_col"]

    out_dir = f"./traces/posterior_traces_ag_{dataset_key}"
    plot_path = f"./figs/ag_bayesian_forecast_{dataset_key}.png"
    os.makedirs(out_dir, exist_ok=True)

    # --- 2. Load Data ---
    print(f"\nLoading agricultural data: {dataset_key}...")
    df = pd.read_csv(csv_path)
    
    # If we need zones but the CSV only has provinces, create the zone column dynamically
    if group_col == "zone" and "zone" not in df.columns:
        prov_col = "Province" if "Province" in df.columns else "province"
        df["zone"] = df[prov_col].map(zone_mapping)
        
    rename_map = {lulc_col: "lulc"}
    if "Year" in df.columns:
        rename_map["Year"] = "time"
    if "Area_Hectares" in df.columns:
        rename_map["Area_Hectares"] = "area_hectares"
        
    df = df.rename(columns=rename_map)
    df = df.dropna(subset=["lulc", "time"])
    df["lulc"] = df["lulc"].astype(float).astype(int)
    df["time"] = df["time"].astype(float).astype(int)

    if group_col.lower() == "province":
        df["group_name"] = df[group_col].map(province_codes)
    else:
        df["group_name"] = df[group_col].astype(str)

    # Filter for target classes AND filter out data older than your start_year
    df_ag = df[(df['lulc'].isin(target_lulc_classes)) & (df['time'] >= start_year)]
    
    # Aggregate (sum) area_hectares across all selected classes for each group and year
    df_ag = df_ag.groupby([group_col, 'group_name', 'time'], as_index=False)['area_hectares'].sum()
    df_ag = df_ag.sort_values(by=['group_name', 'time'])

    groups = (
        df_ag[[group_col, "group_name"]]
        .dropna()
        .drop_duplicates()
        .sort_values("group_name")
        .reset_index(drop=True)
    )

    n_groups = len(groups)
    if n_groups == 0:
        print(f"  -> Skipping {dataset_key}: No data matches classes {target_lulc_classes} and year >= {start_year}.")
        continue

    ncols = 4
    nrows = int(np.ceil(n_groups / ncols))

    # --- 3. Prepare the Plot Grid ---
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 4 * nrows), sharex=True)
    axes = np.array(axes).reshape(-1)

    # Dynamically set the grid based on your chosen start year
    year_grid = np.arange(start_year, forecast_end + 1)
    t0 = start_year  # Base year for scaling (sets x=0 at your start_year)
    x_pred = year_grid - t0

    # --- 4. Main Loop: Fit and Plot per Group ---
    for i, row in groups.iterrows():
        group_value = row[group_col]
        name = row["group_name"]
        ax = axes[i]
        print(f"\n[{i+1}/{n_groups}] Processing {name}...")

        prov_data = df_ag[df_ag[group_col] == group_value]

        # Check if the province has agricultural data (e.g., Nunavut likely has ~0)
        if prov_data.empty or prov_data['area_hectares'].max() == 0:
            print(f"  -> Skipping {name}: No agriculture data.")
            ax.text(0.5, 0.5, 'No Ag Data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(name, fontweight='bold')
            continue

        # Prepare Data for PyMC
        y_raw = prov_data['area_hectares'].astype(float).values
        years = prov_data['time'].astype(float).values
        x = years - t0
        span = max(1.0, y_raw.max() - y_raw.min())

        # --- ASYMPTOTIC (GROWTH/DECAY) MODEL ---
        print("  -> Fitting Asymptotic Model...")
        with pm.Model() as m_asymp:
            # y_inf must be positive. softplus is a great trick for this.
            y_inf_raw = pm.Normal("y_inf_raw", mu=y_raw[-1], sigma=0.5 * max(y_raw[-1], span))

            # FIXED LINE
            y_inf = pm.Deterministic("y_inf", np.log1p(np.exp(y_inf_raw)))  # ensures positivity

            # Delta can naturally be negative (growth) or positive (decay)
            delta = pm.Normal("delta", mu=0.0, sigma=2 * span)
            lam = pm.HalfNormal("lambda", sigma=1.0)

            mu_asymp = y_inf + delta * pm.math.exp(-lam * x)

            nu = pm.Exponential("nu", 1/30)
            sigma = pm.HalfNormal("sigma", sigma=0.2 * span)

            y_obs = pm.StudentT("y_obs", nu=nu, mu=mu_asymp, sigma=sigma, observed=y_raw)

            idata_asymp = pm.sample(2000, tune=2500, chains=4, target_accept=0.97,
                                    random_seed=42, progressbar=False, idata_kwargs={"log_likelihood": True})

        az.to_netcdf(idata_asymp, os.path.join(out_dir, f"asymp_trace_{group_col}_{group_value}.nc"))

        # Extract Asymptotic Posterior
        post_asymp = idata_asymp.posterior
        y_inf_s = post_asymp['y_inf'].values.reshape(-1, 1)
        delta_s = post_asymp['delta'].values.reshape(-1, 1)
        lam_s = post_asymp['lambda'].values.reshape(-1, 1)

        mu_pred_asymp = y_inf_s + delta_s * np.exp(-lam_s * x_pred.reshape(1, -1))
        asymp_mean = np.mean(mu_pred_asymp, axis=0)
        asymp_lower, asymp_upper = np.percentile(mu_pred_asymp, [3, 97], axis=0)

        # --- LINEAR MODEL ---
        print("  -> Fitting Linear Model...")
        with pm.Model() as m_linear:
            a = pm.Normal("a", mu=y_raw.mean(), sigma=2 * span)
            b = pm.Normal("b", mu=0.0, sigma=span)
            sigma_l = pm.HalfNormal("sigma", sigma=0.2 * span)

            mu_linear = a + b * x

            y_obs = pm.StudentT("y_obs", nu=30, mu=mu_linear, sigma=sigma_l, observed=y_raw)

            idata_linear = pm.sample(2000, tune=2000, chains=4, target_accept=0.97,
                                     random_seed=11, progressbar=False, idata_kwargs={"log_likelihood": True})
        az.to_netcdf(idata_linear, os.path.join(out_dir, f"linear_trace_{group_col}_{group_value}.nc"))

        # Extract Linear Posterior
        post_lin = idata_linear.posterior
        a_s = post_lin['a'].values.reshape(-1, 1)
        b_s = post_lin['b'].values.reshape(-1, 1)

        mu_pred_linear = a_s + b_s * x_pred.reshape(1, -1)
        lin_mean = np.mean(mu_pred_linear, axis=0)
        lin_lower, lin_upper = np.percentile(mu_pred_linear, [3, 97], axis=0)

        # --- LOG-LINEAR MODEL ---
        print("  -> Fitting Log-Linear Model...")
        with pm.Model() as m_loglinear:

            # a is now on the LOG scale → prior centred at log(mean area)
            a = pm.Normal("a", mu=np.log(y_raw.mean()), sigma=1.0)

            # b is a fractional annual rate (e.g. -0.02 = -2%/yr)
            # sigma=0.2 keeps it within ±40% per year — wide but not crazy
            b = pm.Normal("b", mu=0.0, sigma=0.2)

            # sigma is log-scale noise (dimensionless coefficient of variation)
            sigma = pm.HalfNormal("sigma", sigma=0.2)

            mu_log = a + b * x   # linear on log scale

            # LogNormal likelihood — mathematically impossible to predict < 0
            y_obs = pm.LogNormal("y_obs", mu=mu_log, sigma=sigma, observed=y_raw)

            idata_loglin = pm.sample(2000, tune=2000, chains=4, target_accept=0.97,
                                     random_seed=11, progressbar=False)

        az.to_netcdf(idata_loglin, os.path.join(out_dir, f"loglinear_trace_{group_col}_{group_value}.nc"))

        a_s = idata_loglin.posterior["a"].values.reshape(-1, 1)
        b_s = idata_loglin.posterior["b"].values.reshape(-1, 1)

        mu_pred_loglin = np.exp(a_s + b_s * x_pred.reshape(1, -1))
        loglin_mean = np.mean(mu_pred_loglin, axis=0)
        loglin_lower, loglin_upper = np.percentile(mu_pred_loglin, [3, 97], axis=0)

        # --- PLOTTING FOR THIS PROVINCE ---
        # Plot bounds (94% HDI)
        ax.fill_between(year_grid, asymp_lower, asymp_upper, color='green', alpha=0.2, label='Asymptotic 94% HDI')
        ax.fill_between(year_grid, loglin_lower, loglin_upper, color='orange', alpha=0.2, label='Log-Linear 94% HDI')
        ax.fill_between(year_grid, lin_lower, lin_upper, color='blue', alpha=0.2, label='Linear 94% HDI')

        # Plot means
        ax.plot(year_grid, asymp_mean, color='green', linewidth=2, label='Asymptotic Mean')
        ax.plot(year_grid, loglin_mean, color='orange', linewidth=2, linestyle='--', label='Log-Linear Mean')
        ax.plot(year_grid, lin_mean, color='blue', linewidth=2, linestyle=':', label='Linear Mean')

        # Plot observations
        ax.scatter(years, y_raw, color='black', zorder=5, s=20, label='Observed Data')

        # Formatting
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.5)
        if i % 4 == 0:
            ax.set_ylabel('Ag Area (Hectares)')

        if i == 0:
            ax.legend(loc='upper left', fontsize=9)

    # # --- 5. Clean Up and Display ---
    # for j in range(n_groups, len(axes)):
    #     fig.delaxes(axes[j])

    # fig.suptitle(
    #     f"Bayesian Forecast of Agricultural Land by {group_col} ({start_year}-{forecast_end})",
    #     fontsize=18,
    #     y=0.98,
    # )
    # plt.tight_layout()

    # print("\nSaving final plot...")
    # plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    # print(f"Complete! Plot saved as '{plot_path}'.")
    # plt.show()
