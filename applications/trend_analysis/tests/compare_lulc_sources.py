"""
compare_lulc_sources.py
-----------------------
Figure 1  — AgCan vs. NRCAN: all LULC classes, 11 common provinces
            Panel A: grouped bar chart (absolute Mha, avg 2010/2015/2020)
            Panel B: summary table with Total row

Figure 2  — Agriculture three-way: AgCan vs. NRCAN vs. Census
            Panel A: full Census time series + satellite snapshots
            Panel B: Canada-wide bars at overlap years
            Panel C: province-level horizontal bars (absolute Mha)
            Panel D: summary table — differences expressed as Census − satellite

Figure 3  — Province-level deep dive (absolute Mha + Census − satellite diff)

Outputs:
  figs/lulc_source_comparison.png
  figs/agriculture_3source_comparison.png
  figs/agriculture_province_absolute.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

os.makedirs("./figs", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Shared constants
# ─────────────────────────────────────────────────────────────────────────────
LULC_NAMES  = {0: "Water", 1: "Urban", 2: "Forest",
               3: "Agriculture", 4: "Wetland", 5: "Other"}
PROV_NAMES  = {10: "NL", 11: "PEI", 12: "NS", 13: "NB",
               24: "QC", 35: "ON", 46: "MB", 47: "SK", 48: "AB", 59: "BC"}
PROV_FULL   = {"NL": "Newfoundland & Labrador", "PEI": "Prince Edward Island",
               "NS": "Nova Scotia",             "NB":  "New Brunswick",
               "QC": "Quebec",                  "ON":  "Ontario",
               "MB": "Manitoba",                "SK":  "Saskatchewan",
               "AB": "Alberta",                 "BC":  "British Columbia"}
PROV_ORDER  = ["BC", "AB", "SK", "MB", "ON", "QC", "NB", "NS", "PEI", "NL"]
MATCH       = {2010: 2011, 2015: 2016, 2020: 2021}   # sat_year → census_year
SAT_YEARS   = [2010, 2015, 2020]
C_AGCAN     = "#2980B9"
C_NRCAN     = "#27AE60"
C_CENSUS    = "#E67E22"
BG          = "#f8f9fa"


def load_satellite():
    """Return cleaned AgCan and NRCAN dataframes."""
    ag = pd.read_csv("./data/lulc_area_by_province_year.csv")
    nr = pd.read_csv("./data/lulc_area_by_province_year_nrcan.csv")
    ag = ag.rename(columns={"lulc": "lulc_class", "area_hectares": "area_agcan"})
    nr = nr.rename(columns={"lulc_nrcan": "lulc_class", "area_hectares": "area_nrcan"})
    for df in [ag, nr]:
        df["province"]   = df["province"].astype(float).astype(int)
        df["lulc_class"] = df["lulc_class"].astype(float).astype(int)
    return ag, nr


def load_census():
    cen = pd.read_csv("./data/census_area_by_province_year.csv")
    cen = cen[cen['time']>=2010]
    cen = cen.rename(columns={"area_hectares": "area_census"})
    cen["province"]   = cen["province"].astype(float).astype(int)
    cen["lulc_class"] = cen["lulc"].astype(float).astype(int)
    return cen


def style_header(tbl, ncols, color="#2C3E50"):
    for j in range(ncols):
        c = tbl[0, j]
        c.set_facecolor(color)
        c.set_text_props(color="white", fontweight="bold")


def style_data_rows(tbl, rows, pct_cols=(), threshold=10):
    """Alternate row bg; colour pct_cols red/green if |val| > threshold."""
    for i, row in enumerate(rows):
        is_last = (i == len(rows) - 1)
        bg = "#D5D8DC" if is_last else ("#EBF5FB" if i % 2 == 0 else "#FDFEFE")
        for j in range(len(row)):
            cell = tbl[i + 1, j]
            cell.set_facecolor(bg)
            if is_last:
                cell.set_text_props(fontweight="bold")
            if j in pct_cols and not is_last:
                try:
                    v = float(row[j].replace("%", "").replace("+", ""))
                    if v > threshold:
                        cell.set_facecolor("#FADBD8")
                    elif v < -threshold:
                        cell.set_facecolor("#D5F5E3")
                except ValueError:
                    pass


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — AgCan vs. NRCAN (all LULC classes)
# ═════════════════════════════════════════════════════════════════════════════
df_ag, df_nr = load_satellite()

common_provs = sorted(set(df_ag.province) & set(df_nr.province))

merged = pd.merge(
    df_ag[df_ag.province.isin(common_provs)][["province", "lulc_class", "time", "area_agcan"]],
    df_nr[df_nr.province.isin(common_provs)][["province", "lulc_class", "time", "area_nrcan"]],
    on=["province", "lulc_class", "time"], how="inner"
)
merged["lulc_name"] = merged["lulc_class"].map(LULC_NAMES)

# Canada-wide total per year × class (Mha)
canada = (
    merged.groupby(["time", "lulc_class"])[["area_agcan", "area_nrcan"]]
    .sum() / 1e6
).reset_index()

# Average across years → one value per class
present_classes = sorted(canada["lulc_class"].unique())
avg_cls = canada.groupby("lulc_class")[["area_agcan", "area_nrcan"]].mean()
avg_cls["diff_Mha"] = avg_cls["area_nrcan"] - avg_cls["area_agcan"]
avg_cls["diff_pct"] = avg_cls["diff_Mha"] / avg_cls["area_agcan"] * 100
avg_cls["name"]     = avg_cls.index.map(LULC_NAMES)

# ── Figure 1 layout ───────────────────────────────────────────────────────────
fig1 = plt.figure(figsize=(14, 10))
fig1.patch.set_facecolor(BG)
gs1 = gridspec.GridSpec(2, 1, figure=fig1, height_ratios=[1.4, 0.8], hspace=0.55)
ax_bar = fig1.add_subplot(gs1[0])
ax_tbl = fig1.add_subplot(gs1[1])

# ── Panel A: grouped bar — AgCan vs NRCAN per class ──────────────────────────
class_labels = [LULC_NAMES[c] for c in present_classes]
x   = np.arange(len(present_classes))
w   = 0.32

bars_ag = ax_bar.bar(x - w/2,
                     [avg_cls.loc[c, "area_agcan"] for c in present_classes],
                     w, color=C_AGCAN, alpha=0.85, label="AgCan", edgecolor="white")
bars_nr = ax_bar.bar(x + w/2,
                     [avg_cls.loc[c, "area_nrcan"] for c in present_classes],
                     w, color=C_NRCAN, alpha=0.85, label="NRCAN", edgecolor="white")

# Annotate diff above each pair
for i, c in enumerate(present_classes):
    row  = avg_cls.loc[c]
    ymax = max(row["area_agcan"], row["area_nrcan"])
    sign = "+" if row["diff_Mha"] >= 0 else ""
    ax_bar.text(i, ymax + ax_bar.get_ylim()[1] * 0.02,
                f"{sign}{row['diff_Mha']:.0f} Mha\n({sign}{row['diff_pct']:.0f}%)",
                ha="center", va="bottom", fontsize=8.5, color="#333333",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec="#cccccc", alpha=0.85))

ax_bar.set_xticks(x)
ax_bar.set_xticklabels(class_labels, fontsize=11)
ax_bar.set_ylabel("Canada-wide Area (Mha)\n(average of 2010 / 2015 / 2020)", fontsize=10)
ax_bar.set_title(
    "A  |  AgCan vs. NRCAN — All LULC Classes  (11 common provinces, avg 2010–2020)\n"
    "Annotations show NRCAN − AgCan difference",
    fontsize=11, fontweight="bold", loc="left")
ax_bar.legend(fontsize=11)
ax_bar.yaxis.grid(True, linestyle="--", alpha=0.4)
ax_bar.set_axisbelow(True)
ax_bar.set_ylim(0, ax_bar.get_ylim()[1] * 1.22)

# ── Panel B: summary table with Total row ─────────────────────────────────────
ax_tbl.axis("off")

tbl_cols = ["LULC Class",
            "AgCan avg\n(Mha)", "NRCAN avg\n(Mha)",
            "NRCAN − AgCan\n(Mha)", "NRCAN − AgCan\n(%)"]

tbl_rows = []
for c in present_classes:
    row = avg_cls.loc[c]
    sign = "+" if row["diff_Mha"] >= 0 else ""
    tbl_rows.append([
        LULC_NAMES[c],
        f"{row['area_agcan']:.1f}",
        f"{row['area_nrcan']:.1f}",
        f"{sign}{row['diff_Mha']:.1f}",
        f"{sign}{row['diff_pct']:.1f}%",
    ])

# Total row
total_ag = avg_cls["area_agcan"].sum()
total_nr = avg_cls["area_nrcan"].sum()
total_d  = total_nr - total_ag
total_p  = total_d / total_ag * 100
sign_t   = "+" if total_d >= 0 else ""
tbl_rows.append([
    "TOTAL",
    f"{total_ag:.1f}",
    f"{total_nr:.1f}",
    f"{sign_t}{total_d:.1f}",
    f"{sign_t}{total_p:.1f}%",
])

tbl1 = ax_tbl.table(cellText=tbl_rows, colLabels=tbl_cols,
                     cellLoc="center", loc="center",
                     bbox=[0.1, 0.0, 0.8, 1.0])
tbl1.auto_set_font_size(False)
tbl1.set_fontsize(10)
style_header(tbl1, len(tbl_cols))
style_data_rows(tbl1, tbl_rows, pct_cols=[4], threshold=10)

ax_tbl.set_title("B  |  Summary — Canada-wide averages (11 provinces, 2010/2015/2020)",
                  fontsize=11, fontweight="bold", loc="left", pad=10)

fig1.suptitle(
    "AgCan vs. NRCAN LULC Source Comparison  |  Canada-wide  |  11 Common Provinces",
    fontsize=13, fontweight="bold", y=0.995, color="#1a1a2e"
)

out1 = "./figs/lulc_source_comparison.png"
plt.savefig(out1, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"Saved → {out1}")
plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Agriculture three-way: AgCan vs. NRCAN vs. Census
# ═════════════════════════════════════════════════════════════════════════════
df_cen = load_census()
df_cen = df_cen[df_cen['time']  >= 2010]  # Focus on years with satellite overlap
census_provs = sorted(df_cen.province.unique())   # 10 provinces

ag3  = df_ag[(df_ag.province.isin(census_provs)) & (df_ag.lulc_class == 3)].copy()
nr3  = df_nr[(df_nr.province.isin(census_provs)) & (df_nr.lulc_class == 3)].copy()
cen3 = df_cen[df_cen.lulc_class == 3].copy()

# Canada-wide time series (Mha)
ag_ts  = ag3.groupby("time")["area_agcan"].sum()  / 1e6
nr_ts  = nr3.groupby("time")["area_nrcan"].sum()  / 1e6
cen_ts = cen3.groupby("time")["area_census"].sum() / 1e6

# Canada-wide overlap table  — differences as Census − satellite (positive = sat underestimates)
overlap = []
for sy, cy in MATCH.items():
    ag_v  = ag_ts.get(sy,  np.nan)
    nr_v  = nr_ts.get(sy,  np.nan)
    cen_v = cen_ts.get(cy, np.nan)
    overlap.append({
        "sat_year":  sy,  "cen_year":  cy,
        "AgCan_Mha": ag_v, "NRCAN_Mha": nr_v, "Census_Mha": cen_v,
        "Census_minus_AgCan_Mha": cen_v - ag_v,
        "Census_minus_NRCAN_Mha": cen_v - nr_v,
        "Census_minus_AgCan_%":   (cen_v - ag_v) / cen_v * 100 if not np.isnan(cen_v) else np.nan,
        "Census_minus_NRCAN_%":   (cen_v - nr_v) / cen_v * 100 if not np.isnan(cen_v) else np.nan,
        "AgCan_vs_NRCAN_%":       (ag_v  - nr_v) / nr_v  * 100 if not np.isnan(nr_v)  else np.nan,
    })
ol = pd.DataFrame(overlap)

# Province-level overlap table
prov_rows = []
for sy, cy in MATCH.items():
    ag_p  = ag3[ag3.time == sy].set_index("province")["area_agcan"]  / 1e6
    nr_p  = nr3[nr3.time == sy].set_index("province")["area_nrcan"]  / 1e6
    cen_p = cen3[cen3.time == cy].set_index("province")["area_census"] / 1e6
    for p in census_provs:
        prov_rows.append({
            "province": PROV_NAMES.get(p, str(p)),
            "sat_year": sy,
            "AgCan":    ag_p.get(p, np.nan),
            "NRCAN":    nr_p.get(p, np.nan),
            "Census":   cen_p.get(p, np.nan),
        })
prov_df = pd.DataFrame(prov_rows)
prov_df["Cen_minus_AgCan"] = prov_df["Census"] - prov_df["AgCan"]
prov_df["Cen_minus_NRCAN"] = prov_df["Census"] - prov_df["NRCAN"]
prov_avg = prov_df.groupby("province")[["AgCan","NRCAN","Census"]].mean().reindex(PROV_ORDER)

# ── Figure 2 layout ───────────────────────────────────────────────────────────
fig2 = plt.figure(figsize=(17, 15))
fig2.patch.set_facecolor(BG)
gs2 = gridspec.GridSpec(3, 2, figure=fig2,
                         height_ratios=[1.3, 1.1, 0.75],
                         hspace=0.55, wspace=0.38)
ax_ts   = fig2.add_subplot(gs2[0, :])
ax_bar2 = fig2.add_subplot(gs2[1, 0])
ax_prov = fig2.add_subplot(gs2[1, 1])
ax_tbl2 = fig2.add_subplot(gs2[2, :])

# ── Panel A: full time series ─────────────────────────────────────────────────
ax_ts.plot(cen_ts.index, cen_ts.values,
           color=C_CENSUS, linewidth=2.2, marker="o", markersize=5,
           label="Census (10 provinces)", zorder=3)
ax_ts.scatter(ag_ts.index, ag_ts.values,
              color=C_AGCAN, s=90, zorder=5, marker="D", label="AgCan (10 provinces)")
ax_ts.scatter(nr_ts.index, nr_ts.values,
              color=C_NRCAN, s=90, zorder=5, marker="^", label="NRCAN (10 provinces)")
for sy, cy in MATCH.items():
    if sy in ag_ts.index and cy in cen_ts.index:
        ax_ts.plot([cy, sy], [cen_ts[cy], ag_ts[sy]],
                   color=C_AGCAN, lw=0.9, linestyle=":", alpha=0.65)
        ax_ts.plot([cy, sy], [cen_ts[cy], nr_ts[sy]],
                   color=C_NRCAN, lw=0.9, linestyle=":", alpha=0.65)
ax_ts.axvspan(2008, 2022, alpha=0.06, color="#34495E", label="Satellite era")
ax_ts.set_xlabel("Year", fontsize=10)
ax_ts.set_ylabel("Agricultural Area (Mha)", fontsize=10)
ax_ts.set_title("A  |  Agricultural Land — Canada-wide (10 Provinces)\n"
                "Census 1921–2021  |  AgCan & NRCAN satellite snapshots",
                fontsize=11, fontweight="bold", loc="left")
ax_ts.legend(fontsize=9, loc="upper right")
ax_ts.yaxis.grid(True, linestyle="--", alpha=0.4)
ax_ts.set_axisbelow(True)

# ── Panel B: Canada-wide bars at overlap years ────────────────────────────────
bx = np.arange(len(SAT_YEARS))
bw = 0.22
for k, (src, col) in enumerate({"AgCan": C_AGCAN, "NRCAN": C_NRCAN, "Census": C_CENSUS}.items()):
    vals = [ol[ol.sat_year == sy][f"{src}_Mha"].values[0] for sy in SAT_YEARS]
    ax_bar2.bar(bx + (k-1)*bw, vals, bw, color=col, label=src,
                edgecolor="white", lw=0.6, alpha=0.85)
ax_bar2.set_xticks(bx)
ax_bar2.set_xticklabels([f"Sat {sy}\n(Census {cy})" for sy, cy in MATCH.items()], fontsize=9)
ax_bar2.set_ylabel("Agricultural Area (Mha)", fontsize=9)
ax_bar2.set_title("B  |  Canada-wide Ag Area\nat Overlap Years", fontsize=11,
                   fontweight="bold", loc="left")
ax_bar2.legend(fontsize=9)
ax_bar2.yaxis.grid(True, linestyle="--", alpha=0.4)
ax_bar2.set_axisbelow(True)

# ── Panel C: Province-level horizontal grouped bars (avg across years) ────────
bh  = 0.24
yp  = np.arange(len(PROV_ORDER))
for k, (src, col) in enumerate({"AgCan": C_AGCAN, "NRCAN": C_NRCAN, "Census": C_CENSUS}.items()):
    vals = prov_avg[src].values
    ax_prov.barh(yp + (k-1)*bh, vals, bh, color=col, label=src,
                 edgecolor="white", lw=0.5, alpha=0.88)
    for i, v in enumerate(vals):
        if not np.isnan(v):
            ax_prov.text(v + 0.05, yp[i] + (k-1)*bh,
                         f"{v:.1f}", va="center", fontsize=6.5, color="#333333")
ax_prov.set_yticks(yp)
ax_prov.set_yticklabels(PROV_ORDER, fontsize=9)
ax_prov.set_xlabel("Agricultural Area (Mha)", fontsize=9)
ax_prov.set_title("C  |  Avg Ag Area per Province\n(avg 2010/2015/2020)",
                   fontsize=10, fontweight="bold", loc="left")
ax_prov.legend(fontsize=8, loc="lower right")
ax_prov.xaxis.grid(True, linestyle="--", alpha=0.4)
ax_prov.set_axisbelow(True)

# ── Panel D: summary table — Census − satellite ───────────────────────────────
ax_tbl2.axis("off")
tbl_cols2 = ["Satellite Year\n(Census Year)",
             "AgCan (Mha)", "NRCAN (Mha)", "Census (Mha)",
             "Census − AgCan\n(Mha)", "Census − NRCAN\n(Mha)",
             "Census − AgCan\n(%)", "Census − NRCAN\n(%)"]

tbl_rows2 = []
for _, row in ol.iterrows():
    tbl_rows2.append([
        f"{int(row.sat_year)} ({int(row.cen_year)})",
        f"{row.AgCan_Mha:.2f}",
        f"{row.NRCAN_Mha:.2f}",
        f"{row.Census_Mha:.2f}",
        f"+{row.Census_minus_AgCan_Mha:.2f}",
        f"+{row.Census_minus_NRCAN_Mha:.2f}",
        f"+{row['Census_minus_AgCan_%']:.1f}%",
        f"+{row['Census_minus_NRCAN_%']:.1f}%",
    ])
tbl_rows2.append([
    "Average",
    f"{ol.AgCan_Mha.mean():.2f}",
    f"{ol.NRCAN_Mha.mean():.2f}",
    f"{ol.Census_Mha.mean():.2f}",
    f"+{ol.Census_minus_AgCan_Mha.mean():.2f}",
    f"+{ol.Census_minus_NRCAN_Mha.mean():.2f}",
    f"+{ol['Census_minus_AgCan_%'].mean():.1f}%",
    f"+{ol['Census_minus_NRCAN_%'].mean():.1f}%",
])

tbl2 = ax_tbl2.table(cellText=tbl_rows2, colLabels=tbl_cols2,
                      cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
tbl2.auto_set_font_size(False)
tbl2.set_fontsize(9)
style_header(tbl2, len(tbl_cols2))
style_data_rows(tbl2, tbl_rows2, pct_cols=[6, 7], threshold=10)
ax_tbl2.set_title("D  |  Canada-wide Ag at Near-Overlap Years (10 provinces)\n"
                   "Positive values = Census is larger (satellite underestimates)",
                   fontsize=10, fontweight="bold", loc="left", pad=10)

fig2.suptitle(
    "Agricultural Land: Three-Source Comparison  |  AgCan vs. NRCAN vs. Census",
    fontsize=14, fontweight="bold", y=0.998, color="#1a1a2e"
)
out2 = "./figs/agriculture_3source_comparison.png"
plt.savefig(out2, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"Saved → {out2}")
plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Province-level deep dive
# ═════════════════════════════════════════════════════════════════════════════
fig3, axes3 = plt.subplots(2, 5, figsize=(20, 10))
fig3.patch.set_facecolor(BG)
axes3 = axes3.flatten()

bw3 = 0.22
x3  = np.arange(len(SAT_YEARS))

for pi, prov in enumerate(PROV_ORDER):
    ax   = axes3[pi]
    pdat = prov_df[prov_df.province == prov].sort_values("sat_year")

    for k, (src, col) in enumerate({"AgCan": C_AGCAN, "NRCAN": C_NRCAN, "Census": C_CENSUS}.items()):
        vals = pdat[src].values
        bars = ax.bar(x3 + (k-1)*bw3, vals, bw3, color=col, label=src,
                      edgecolor="white", lw=0.5, alpha=0.88)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, color="#333333")

    # Right axis: Census − satellite (positive = sat underestimates)
    ax2 = ax.twinx()
    ax2.plot(x3, pdat["Cen_minus_AgCan"].values,
             color=C_AGCAN, linestyle="--", marker="o", ms=4, lw=1.2,
             label="Census−AgCan")
    ax2.plot(x3, pdat["Cen_minus_NRCAN"].values,
             color=C_NRCAN, linestyle="--", marker="^", ms=4, lw=1.2,
             label="Census−NRCAN")
    ax2.axhline(0, color="#999999", lw=0.8, linestyle=":")
    ax2.set_ylabel("Census − Sat (Mha)", fontsize=6, color="#555555")
    ax2.tick_params(axis="y", labelsize=6)
    ax2.spines["right"].set_color("#bbbbbb")

    ax.set_xticks(x3)
    ax.set_xticklabels([f"Sat {sy}\nCen {cy}" for sy, cy in MATCH.items()], fontsize=6.5)
    ax.set_title(PROV_FULL.get(prov, prov), fontsize=8.5, fontweight="bold", pad=4)
    ax.set_ylabel("Area (Mha)", fontsize=7.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    if pi == 0:
        ax.legend(fontsize=6.5, loc="upper left")
        ax2.legend(fontsize=6, loc="upper right")

fig3.suptitle(
    "Agricultural Land by Province — Absolute Area (Mha)  |  Dashed: Census − Satellite\n"
    "Positive dashed values = satellite underestimates Census",
    fontsize=12, fontweight="bold", y=1.01, color="#1a1a2e"
)
plt.tight_layout()
out3 = "./figs/agriculture_province_absolute.png"
plt.savefig(out3, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"Saved → {out3}")
plt.close()
