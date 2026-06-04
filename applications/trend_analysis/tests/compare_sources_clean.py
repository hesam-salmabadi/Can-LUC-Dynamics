"""
compare_sources_clean.py
------------------------
Two focused panels:
  A — AgCan vs. NRCAN: average Canada-wide area per LULC class (11 common provinces)
  B — Agriculture only: Census long-run trend + AgCan & NRCAN satellite snapshots
      (10 census provinces; census 2011/2016/2021 matched to satellite 2010/2015/2020)

Output: figs/source_comparison_clean.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs("./figs", exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
df_ag  = pd.read_csv("./data/lulc_area_by_province_year.csv")
df_nr  = pd.read_csv("./data/lulc_area_by_province_year_nrcan.csv")
df_cen = pd.read_csv("./data/census_area_by_province_year.csv")

df_ag  = df_ag.rename(columns={"lulc": "lulc_class", "area_hectares": "area_agcan"})
df_nr  = df_nr.rename(columns={"lulc_nrcan": "lulc_class", "area_hectares": "area_nrcan"})
df_cen = df_cen.rename(columns={"area_hectares": "area_census"})

for df in [df_ag, df_nr]:
    df["province"]   = df["province"].astype(float).astype(int)
    df["lulc_class"] = df["lulc_class"].astype(float).astype(int)

df_cen["province"]   = df_cen["province"].astype(float).astype(int)
df_cen["lulc_class"] = df_cen["lulc"].astype(float).astype(int)

LULC_NAMES = {0: "Water", 1: "Urban", 2: "Forest", 3: "Agriculture", 4: "Wetland"}

# ── Panel A data: AgCan vs NRCAN, Canada-wide avg across years (11 provinces) ─
common_provs  = sorted(set(df_ag.province) & set(df_nr.province))
census_provs  = sorted(df_cen.province.unique())

merged = pd.merge(
    df_ag[df_ag.province.isin(common_provs)][["province","lulc_class","time","area_agcan"]],
    df_nr[df_nr.province.isin(common_provs)][["province","lulc_class","time","area_nrcan"]],
    on=["province","lulc_class","time"], how="inner"
)

# Sum across provinces, then average across years → one number per class per source
canada = (
    merged.groupby(["time","lulc_class"])[["area_agcan","area_nrcan"]].sum() / 1e6
).reset_index()
avg_by_class = canada.groupby("lulc_class")[["area_agcan","area_nrcan"]].mean()
avg_by_class["diff_Mha"] = avg_by_class["area_nrcan"] - avg_by_class["area_agcan"]
avg_by_class["diff_pct"]  = avg_by_class["diff_Mha"] / avg_by_class["area_agcan"] * 100
avg_by_class["label"]     = avg_by_class.index.map(LULC_NAMES)

# ── Panel B data: agriculture time-series ─────────────────────────────────────
MATCH = {2010: 2011, 2015: 2016, 2020: 2021}

ag3  = df_ag[(df_ag.province.isin(census_provs)) & (df_ag.lulc_class == 3)]
nr3  = df_nr[(df_nr.province.isin(census_provs)) & (df_nr.lulc_class == 3)]
cen3 = df_cen[df_cen.lulc_class == 3]

ag_ts  = ag3.groupby("time")["area_agcan"].sum()  / 1e6
nr_ts  = nr3.groupby("time")["area_nrcan"].sum()  / 1e6
cen_ts = cen3.groupby("time")["area_census"].sum() / 1e6

# ── Figure ────────────────────────────────────────────────────────────────────
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor("#f8f9fa")

C_AGCAN  = "#2980B9"
C_NRCAN  = "#27AE60"
C_CENSUS = "#E67E22"

# ════════════════════════════════════════════════════════
# Panel A — AgCan vs NRCAN per LULC class
# ════════════════════════════════════════════════════════
classes = [LULC_NAMES[i] for i in range(5)]
x       = np.arange(len(classes))
w       = 0.32

bars_ag = ax_a.bar(x - w/2, avg_by_class.loc[[i for i in range(5)], "area_agcan"],
                   w, color=C_AGCAN, alpha=0.85, label="AgCan", edgecolor="white")
bars_nr = ax_a.bar(x + w/2, avg_by_class.loc[[i for i in range(5)], "area_nrcan"],
                   w, color=C_NRCAN, alpha=0.85, label="NRCAN", edgecolor="white")

# Annotate the difference above each pair
for i, cls_idx in enumerate(range(5)):
    row  = avg_by_class.loc[cls_idx]
    ymax = max(row["area_agcan"], row["area_nrcan"])
    sign = "+" if row["diff_Mha"] >= 0 else ""
    ax_a.text(i, ymax + 1.5,
              f"{sign}{row['diff_Mha']:.0f} Mha\n({sign}{row['diff_pct']:.0f}%)",
              ha="center", va="bottom", fontsize=8, color="#444444",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.8))

ax_a.set_xticks(x)
ax_a.set_xticklabels(classes, fontsize=10)
ax_a.set_ylabel("Canada-wide Area (Mha)\naveraged across 2010 / 2015 / 2020", fontsize=9)
ax_a.set_title("A  |  AgCan vs. NRCAN — All LULC Classes\n(11 common provinces)",
               fontsize=11, fontweight="bold", loc="left")
ax_a.legend(fontsize=10)
ax_a.yaxis.grid(True, linestyle="--", alpha=0.4)
ax_a.set_axisbelow(True)
ax_a.set_ylim(0, ax_a.get_ylim()[1] * 1.18)

# ════════════════════════════════════════════════════════
# Panel B — Agriculture: Census history + satellite dots
# ════════════════════════════════════════════════════════
ax_b.plot(cen_ts.index, cen_ts.values,
          color=C_CENSUS, linewidth=2.2, marker="o", markersize=5,
          label="Census", zorder=3)

ax_b.scatter(ag_ts.index, ag_ts.values,
             color=C_AGCAN, s=100, zorder=5, marker="D", label="AgCan (satellite)")
ax_b.scatter(nr_ts.index, nr_ts.values,
             color=C_NRCAN, s=100, zorder=5, marker="^", label="NRCAN (satellite)")

# Connector lines from census matched year to satellite year
for sy, cy in MATCH.items():
    if sy in ag_ts.index and cy in cen_ts.index:
        mid_x = (cy + sy) / 2
        ax_b.annotate("", xy=(sy, ag_ts[sy]), xytext=(cy, cen_ts[cy]),
                      arrowprops=dict(arrowstyle="-", color=C_AGCAN,
                                      linestyle="dotted", lw=1.2, alpha=0.7))
    if sy in nr_ts.index and cy in cen_ts.index:
        ax_b.annotate("", xy=(sy, nr_ts[sy]), xytext=(cy, cen_ts[cy]),
                      arrowprops=dict(arrowstyle="-", color=C_NRCAN,
                                      linestyle="dotted", lw=1.2, alpha=0.7))

# Label the gap at the rightmost overlap point (2020 ↔ 2021)
sy, cy = 2020, 2021
for val, col, name, offset in [
    (ag_ts[sy], C_AGCAN, "AgCan", -1.2),
    (nr_ts[sy], C_NRCAN, "NRCAN", -2.5),
]:
    gap = val - cen_ts[cy]
    ax_b.annotate(
        f"{name}: {gap:+.1f} Mha vs Census",
        xy=(sy, val), xytext=(sy + 1, val + offset),
        fontsize=7.5, color=col,
        arrowprops=dict(arrowstyle="->", color=col, lw=0.8),
    )

ax_b.set_xlabel("Year", fontsize=10)
ax_b.set_ylabel("Agricultural Area (Mha)", fontsize=10)
ax_b.set_title("B  |  Agriculture: Census History vs. Satellite Sources\n"
               "(10 provinces; dotted lines link matched years)",
               fontsize=11, fontweight="bold", loc="left")
ax_b.legend(fontsize=10, loc="upper right")
ax_b.yaxis.grid(True, linestyle="--", alpha=0.4)
ax_b.set_axisbelow(True)

# ── Save ──────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=2.5)
out = "./figs/source_comparison_clean.png"
plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved → {out}")
plt.close()
