"""
trend_agr_urban.py
------------------
Canada-wide linear regression trends for Agriculture (class 3) and Urban (class 1)
from both AgCan (AAFC) and NRCAN LULC sources.

Uses all 11 common provinces (no territories unique to one source).

Outputs:
  figs/trend_agriculture.png
  figs/trend_urban.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("./figs", exist_ok=True)

# ── Load & prep ───────────────────────────────────────────────────────────────
df_ag = pd.read_csv("./data/lulc_area_by_province_year.csv")
df_nr = pd.read_csv("./data/lulc_area_by_province_year_nrcan.csv")

df_ag = df_ag.rename(columns={"lulc": "lulc_class", "area_hectares": "area_agcan"})
df_nr = df_nr.rename(columns={"lulc_nrcan": "lulc_class", "area_hectares": "area_nrcan"})
for df in [df_ag, df_nr]:
    df["province"]   = df["province"].astype(float).astype(int)
    df["lulc_class"] = df["lulc_class"].astype(float).astype(int)

common_provs = sorted(set(df_ag.province) & set(df_nr.province))

C_AGCAN = "#2980B9"
C_NRCAN = "#27AE60"


def get_canada_ts(lulc_id):
    """Return Canada-wide annual totals (Mha) for a given LULC class."""
    ag = (df_ag[(df_ag.province.isin(common_provs)) & (df_ag.lulc_class == lulc_id)]
          .groupby("time")["area_agcan"].sum() / 1e6)
    nr = (df_nr[(df_nr.province.isin(common_provs)) & (df_nr.lulc_class == lulc_id)]
          .groupby("time")["area_nrcan"].sum() / 1e6)
    return ag, nr


def fit_trend(years, values):
    """OLS linear regression via numpy; returns slope, intercept, r², p-value, fit line."""
    n = len(years)
    x = years.astype(float)
    y = values.astype(float)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = intercept + slope * x
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    # t-statistic for slope (n=3 → df=1)
    if n > 2 and ss_res > 0:
        x_bar = x.mean()
        se_slope = np.sqrt(ss_res / (n - 2) / np.sum((x - x_bar) ** 2))
        t = slope / se_slope
        # two-tailed p via normal approximation (adequate for reporting)
        p = 2 * (1 - min(abs(t) / (abs(t) + n - 2), 1))
    else:
        p = np.nan
    return slope, intercept, r2, p, y_hat


def make_trend_figure(lulc_id, class_name, out_path):
    ag_ts, nr_ts = get_canada_ts(lulc_id)
    years = np.array(sorted(set(ag_ts.index) & set(nr_ts.index)))
    ag_v  = ag_ts.loc[years].values
    nr_v  = nr_ts.loc[years].values

    ag_slope, ag_int, ag_r2, ag_p, ag_fit = fit_trend(years, ag_v)
    nr_slope, nr_int, nr_r2, nr_p, nr_fit = fit_trend(years, nr_v)

    # Extend trend line slightly past last point for visual clarity
    x_ext = np.array([years[0] - 1, *years, years[-1] + 1])
    ag_ext = ag_int + ag_slope * x_ext
    nr_ext = nr_int + nr_slope * x_ext

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#f8f9fa")

    # Trend lines (behind data)
    ax.plot(x_ext, ag_ext, color=C_AGCAN, lw=1.8, linestyle="--", alpha=0.6)
    ax.plot(x_ext, nr_ext, color=C_NRCAN, lw=1.8, linestyle="--", alpha=0.6)

    # Data points
    ax.scatter(years, ag_v, color=C_AGCAN, s=110, zorder=5, marker="D",
               label=f"AgCan (AAFC)  slope={ag_slope*10:+.3f} Mha/decade  "
                     f"R²={ag_r2:.2f}  p={ag_p:.3f}")
    ax.scatter(years, nr_v, color=C_NRCAN, s=110, zorder=5, marker="^",
               label=f"NRCAN           slope={nr_slope*10:+.3f} Mha/decade  "
                     f"R²={nr_r2:.2f}  p={nr_p:.3f}")

    # Annotate each point with its value
    for yr, av, nv in zip(years, ag_v, nr_v):
        ax.text(yr, av + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.012,
                f"{av:.2f}", ha="center", fontsize=8.5, color=C_AGCAN, fontweight="bold")
        ax.text(yr, nv - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.025,
                f"{nv:.2f}", ha="center", fontsize=8.5, color=C_NRCAN, fontweight="bold",
                va="top")

    ax.set_xticks(years)
    ax.set_xticklabels(years, fontsize=11)
    ax.set_ylabel(f"{class_name} Area — Canada-wide (Mha)\n(11 common provinces)", fontsize=10)
    ax.set_xlabel("Year", fontsize=10)
    ax.set_title(f"Canada-wide {class_name} Area: Linear Trend  |  AgCan vs. NRCAN",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="best",
              framealpha=0.9, edgecolor="#cccccc")
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {out_path}")
    plt.close()


make_trend_figure(3, "Agriculture", "./figs/trend_agriculture.png")
make_trend_figure(1, "Urban",       "./figs/trend_urban.png")
