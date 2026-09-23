"""Systematic intercomparison of the EO cropland products: which one to trust.

Three questions, three sections of output:

  1. AGREEMENT WITH THE CENSUS -- accuracy against an independent reference.
  2. AGREEMENT WITH EACH OTHER -- are these independent opinions, or one
     opinion wearing five hats?
  3. TEMPORAL STABILITY -- does the product move only when the land moves?

WHAT THIS CAN AND CANNOT SETTLE
-------------------------------
This compares AREA TOTALS per province, not maps. Two products can report the
same provincial hectares while disagreeing about every individual field, so a
good score here is necessary but not sufficient. Pixel-level agreement is a
separate test (see label_reliability.py --agreement-only, which cross-tabulates
the rasters cell by cell).

The Census is treated as the reference, not as truth. It counts land in census
farms as reported by operators; the EO products count spectral signature. The
three Census definitions (crop / +fallow / +fallow+tame) are each scored
separately because the EO "cropland" class does not map cleanly onto any one of
them -- a product that looks biased against one definition may be unbiased
against another, and that is information, not noise.

YEAR MATCHING
-------------
Census years are 2001/2006/2011/2016/2021; most EO products are on their own
cycle (AAFC and NRCan land on 2000/2005/2010/2015/2020 and so never coincide).
Each Census year is therefore matched to the nearest product year within
MAX_YEAR_GAP. Cropland changes slowly enough that a one-year offset is small
next to the differences being measured, but the realised gap is reported so it
can be judged rather than assumed.

SCALE
-----
Provincial cropland spans three orders of magnitude (NL ~0.01 Mha, SK ~16 Mha).
Absolute metrics (bias, MAE, RMSE in Mha) are dominated by the Prairies;
relative metrics (MAPE, median ratio) weight NL equally with SK. Both are
reported because they answer different questions, and they disagree.
"""
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'axes.linewidth': 1.0, 'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
})

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(HERE, "figs")
PAIRS_CSV = os.path.join(FIGS_DIR, "06_eo_vs_census_cropland.csv")

MAX_YEAR_GAP = 2

EO_COLORS = {
    "AAFC": "#D55E00", "ACI": "#E69F00", "NRCan": "#0072B2",
    "Copernicus": "#CC79A7", "ESRI": "#56B4E9",
}
EO_MARKERS = {"AAFC": "o", "ACI": "s", "NRCan": "^", "Copernicus": "D", "ESRI": "v"}
EO_ORDER = list(EO_COLORS)

CENSUS_DEFS = ["Census: cropland",
               "Census: crop + fallow",
               "Census: crop + fallow + tame pasture"]

# The like-for-like reference. The EO class 0 has ACI 122 (Pasture/Forages)
# folded into it, so the matching Census aggregate must include tame/seeded
# pasture. Scoring against the narrower definitions inflates every product's
# apparent bias by roughly the tame-pasture area and changes the ranking --
# the other two are kept only to show that sensitivity.
PRIMARY_CENSUS = "Census: crop + fallow + tame pasture"


def load():
    if not os.path.exists(PAIRS_CSV):
        raise SystemExit(f"{PAIRS_CSV} not found -- run "
                         f"06_plot_eo_vs_census_cropland.py first.")
    return pd.read_csv(PAIRS_CSV)


def match_to_census(df, product, census_def):
    """One row per (province, census year) with the nearest product year."""
    cen = df[df["Source"] == census_def][["Province_Name", "Year", "Area_Mha"]]
    eo = df[df["Source"] == product][["Province_Name", "Year", "Area_Mha"]]
    if eo.empty:
        return pd.DataFrame()

    rows = []
    for prov, cgrp in cen.groupby("Province_Name"):
        egrp = eo[eo["Province_Name"] == prov]
        if egrp.empty:
            continue
        for _, c in cgrp.iterrows():
            gaps = (egrp["Year"] - c["Year"]).abs()
            if gaps.min() > MAX_YEAR_GAP:
                continue
            e = egrp.loc[gaps.idxmin()]
            rows.append({
                "Province": prov, "Census_Year": int(c["Year"]),
                "EO_Year": int(e["Year"]), "Gap": int(abs(e["Year"] - c["Year"])),
                "Census_Mha": c["Area_Mha"], "EO_Mha": e["Area_Mha"],
            })
    return pd.DataFrame(rows)


#: Census years every product reaches. Restricting to these makes the products
#: comparable on identical evidence: without it AAFC is scored on five Census
#: years and Copernicus on two, and AAFC's extra years happen to be ones where
#: it agrees better, which flatters it through sample composition rather than
#: accuracy. Copernicus has no 2021 map -- its final vintage is 2019 -- so its
#: 2021 column is a two-year extrapolation and is weaker evidence than the rest.
COMMON_YEARS = {2016, 2021}


def skill(m, product, census_def):
    d = m["EO_Mha"] - m["Census_Mha"]
    rel = d / m["Census_Mha"]
    # Unweighted MAPE gives Newfoundland (0.01 Mha) the same vote as
    # Saskatchewan (19 Mha), so a product can rank first on it while being
    # wrong about most of Canada's cropland. WAPE -- total absolute error over
    # total Census area -- weights each province by how much cropland it has,
    # and answers "what share of the national cropland area is misallocated".
    # The two metrics rank the products in nearly opposite orders; report both.
    wape = d.abs().sum() / m["Census_Mha"].sum() * 100
    # Pearson on logs: with three orders of magnitude between NL and SK, a
    # linear r is ~0.999 for every product purely because Saskatchewan is big,
    # and discriminates nothing.
    lr = np.corrcoef(np.log10(m["EO_Mha"]), np.log10(m["Census_Mha"]))[0, 1]
    return {
        "Product": product,
        "Census_def": census_def.replace("Census: ", ""),
        "N": len(m),
        "Mean_gap_yr": m["Gap"].mean(),
        "Bias_Mha": d.mean(),
        "Bias_pct": rel.mean() * 100,
        "MedRatio": (m["EO_Mha"] / m["Census_Mha"]).median(),
        "MAE_Mha": d.abs().mean(),
        "RMSE_Mha": np.sqrt((d ** 2).mean()),
        "MAPE_pct": rel.abs().mean() * 100,
        "WAPE_pct": wape,
        "r_log": lr,
        "Spearman": m["EO_Mha"].corr(m["Census_Mha"], method="spearman"),
    }


def census_skill(df, years=COMMON_YEARS):
    """Skill against each Census definition, on the common Census years."""
    out = []
    for cd in CENSUS_DEFS:
        for p in EO_ORDER:
            m = match_to_census(df, p, cd)
            if years:
                m = m[m["Census_Year"].isin(years)]
            if not m.empty:
                out.append(skill(m, p, cd))
    return pd.DataFrame(out)


def pairwise(df):
    """Product vs product on exactly co-observed province-years."""
    recs = []
    for a, b in itertools.combinations(EO_ORDER, 2):
        A = df[df["Source"] == a][["Province_Name", "Year", "Area_Mha"]]
        B = df[df["Source"] == b][["Province_Name", "Year", "Area_Mha"]]
        j = A.merge(B, on=["Province_Name", "Year"], suffixes=("_a", "_b"))
        if len(j) < 5:
            recs.append({"A": a, "B": b, "N": len(j),
                         "MAPD_pct": np.nan, "r_log": np.nan})
            continue
        rel = (j["Area_Mha_a"] - j["Area_Mha_b"]).abs() / j[["Area_Mha_a", "Area_Mha_b"]].mean(axis=1)
        recs.append({
            "A": a, "B": b, "N": len(j),
            "MAPD_pct": rel.mean() * 100,
            "r_log": np.corrcoef(np.log10(j["Area_Mha_a"]),
                                 np.log10(j["Area_Mha_b"]))[0, 1],
        })
    return pd.DataFrame(recs)


def stability(df):
    """Year-on-year volatility, for products with a real annual time series.

    A product whose provincial area jumps between consecutive years is either
    seeing real change or reacting to its own sensor/method changes. Cropland
    does not move that fast, so a high figure is a defect -- and it is the
    defect that matters most for trend analysis.
    """
    recs = []
    for p in EO_ORDER:
        s = df[df["Source"] == p]
        vals = []
        for prov, g in s.groupby("Province_Name"):
            g = g.sort_values("Year")
            consec = g[g["Year"].diff() == 1]
            if len(consec) < 3:
                continue
            step = g["Area_Mha"].pct_change()[g["Year"].diff() == 1].abs()
            vals.append(step.mean() * 100)
        years = sorted(s["Year"].unique())
        annual = sum(np.diff(years) == 1) if len(years) > 1 else 0
        recs.append({
            "Product": p,
            "Years": f"{min(years)}-{max(years)}" if years else "-",
            "N_annual_steps": int(annual),
            "Median_YoY_change_pct": np.median(vals) if vals else np.nan,
        })
    return pd.DataFrame(recs)


def figure(df, sk, pw):
    fig = plt.figure(figsize=(16, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 0.95], wspace=0.28)

    # --- A: EO vs Census, log-log, 1:1 reference ---
    ax = fig.add_subplot(gs[0, 0])
    ref = PRIMARY_CENSUS
    for p in EO_ORDER:
        m = match_to_census(df, p, ref)
        if m.empty:
            continue
        ax.scatter(m["Census_Mha"], m["EO_Mha"], s=34, alpha=0.85,
                   color=EO_COLORS[p], marker=EO_MARKERS[p], label=p,
                   edgecolors="white", linewidths=0.6, zorder=3)
    lims = [0.004, 30]
    ax.plot(lims, lims, color="#333333", linestyle="--", linewidth=1.4,
            zorder=2, label="1:1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Census: crop + fallow + tame pasture (Mha)", fontweight="bold")
    ax.set_ylabel("EO cropland (Mha)", fontweight="bold")
    ax.set_title("A. Against the Census\n(points above 1:1 overestimate)",
                 fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, which="major", alpha=0.25)

    # --- B: relative bias against each Census definition ---
    ax = fig.add_subplot(gs[0, 1])
    defs = [c.replace("Census: ", "") for c in CENSUS_DEFS]
    width = 0.15
    xs = np.arange(len(defs))
    for i, p in enumerate(EO_ORDER):
        v = [sk[(sk.Product == p) & (sk.Census_def == d)]["MedRatio"]
             for d in defs]
        v = [float(x.iloc[0]) if len(x) else np.nan for x in v]
        ax.bar(xs + (i - 2) * width, v, width, color=EO_COLORS[p], label=p)
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.4, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["crop", "crop+fallow", "crop+fallow\n+tame"], fontsize=9)
    ax.set_ylabel("median EO / Census", fontweight="bold")
    ax.set_title("B. Systematic bias\n(1.0 = unbiased on area)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, alpha=0.25)

    # --- C: product-vs-product disagreement matrix ---
    ax = fig.add_subplot(gs[0, 2])
    M = pd.DataFrame(np.nan, index=EO_ORDER, columns=EO_ORDER)
    for _, r in pw.iterrows():
        M.loc[r["A"], r["B"]] = r["MAPD_pct"]
        M.loc[r["B"], r["A"]] = r["MAPD_pct"]
    im = ax.imshow(M.values.astype(float), cmap="YlOrBr", vmin=0,
                   vmax=np.nanmax(M.values.astype(float)))
    ax.set_xticks(range(len(EO_ORDER)))
    ax.set_xticklabels(EO_ORDER, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(EO_ORDER)))
    ax.set_yticklabels(EO_ORDER, fontsize=9)
    for i in range(len(EO_ORDER)):
        for j in range(len(EO_ORDER)):
            v = M.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="#222222" if v < np.nanmax(M.values.astype(float)) * 0.6
                        else "white")
    ax.set_title("C. Disagreement between products\n"
                 "(mean abs % difference, co-observed)", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="%")

    plt.tight_layout()
    path = os.path.join(FIGS_DIR, "07_product_intercomparison.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def main():
    df = load()
    sk = census_skill(df)
    pw = pairwise(df)
    st = stability(df)

    pd.set_option("display.width", 200)

    print("=" * 78)
    print("1. AGREEMENT WITH THE CENSUS")
    print("=" * 78)
    ordered = ([PRIMARY_CENSUS]
               + [c for c in CENSUS_DEFS if c != PRIMARY_CENSUS])
    for cd_full in ordered:
        cd = cd_full.replace("Census: ", "")
        s = sk[sk.Census_def == cd].drop(columns="Census_def")
        tag = "  <-- PRIMARY (like-for-like: EO class 0 includes pasture)" \
            if cd_full == PRIMARY_CENSUS else "  (sensitivity only)"
        print(f"\n--- reference: Census {cd} ---{tag}")
        print(s.sort_values("MAPE_pct").round(3).to_string(index=False))

    print("\n" + "=" * 78)
    print("2. AGREEMENT BETWEEN PRODUCTS  (co-observed province-years only)")
    print("=" * 78)
    print(pw.sort_values("MAPD_pct").round(3).to_string(index=False))

    print("\n" + "=" * 78)
    print("3. TEMPORAL STABILITY")
    print("=" * 78)
    print(st.round(2).to_string(index=False))
    print("\n  Median_YoY_change_pct is the typical absolute year-on-year swing")
    print("  in provincial cropland area. Real cropland does not move more than")
    print("  a few % a year, so a large value is the product reacting to its own")
    print("  sensor or method changes -- the single most disqualifying defect")
    print("  for trend analysis. Blank = no consecutive annual years to measure.")

    sk.to_csv(os.path.join(FIGS_DIR, "07_skill_vs_census.csv"), index=False)
    pw.to_csv(os.path.join(FIGS_DIR, "07_product_pairs.csv"), index=False)
    st.to_csv(os.path.join(FIGS_DIR, "07_stability.csv"), index=False)
    print(f"\nSaved figure: {figure(df, sk, pw)}")
    print(f"Saved tables: {FIGS_DIR}/07_*.csv")


if __name__ == "__main__":
    main()
