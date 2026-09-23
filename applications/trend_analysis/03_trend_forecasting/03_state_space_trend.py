"""Estimate the cropland trend from all EO products at once, not one at a time.

THE PROBLEM WITH FITTING ONE PRODUCT
------------------------------------
01_pymc_agr.py fits a curve to a single series. For AAFC that is five points,
which is very little to estimate a trend and its uncertainty from, and for the
Annual Crop Inventory the series swings about 9% every five years while ending
up where it started, so a line fitted to it is fitting sensor changes.

Using several products does not require believing any of them. What each
product contributes to a TREND is its shape over time, and a constant bias --
however large -- does not affect a slope. A product that reads 8% high every
year gives exactly the right rate of change. Only a bias that moves over time
corrupts a trend, which is what 02_data_validation/07 measures as stability.

THE MODEL
---------
There is one unobserved cropland series per province. Each product is a ruler
with its own permanent offset and its own shakiness:

    A[t]        the true area in year t, never observed
    y[p,t]      what product p reports in year t
    y[p,t]  =   A[t]  +  b[p]  +  noise with product-specific scale s[p]

Neither b[p] nor s[p] is supplied; both are estimated. A product whose readings
are internally consistent year to year gets a small s[p] and therefore more
influence; one that jumps around gets a large s[p] and is automatically
discounted. That is the mechanism by which the Annual Crop Inventory stops
dominating simply for having the most observations.

WHY NO REFERENCE IS NEEDED
--------------------------
Adding a constant to every A[t] and subtracting it from every b[p] produces
identical predictions, so the absolute LEVEL of A is not identifiable from the
products alone. The SHAPE is. Slope, curvature and turning points are all
recoverable without a reference series, and the slope is the quantity of
interest. The offsets are therefore constrained to sum to zero, which fixes the
arbitrary constant without claiming to know the truth.

This is also why the Census is not used here. Its farm definition changed in
2021, so its own series is not internally consistent over the study period, and
for a trend a consistently-biased product is worth more than an inconsistently
defined reference. The Census remains the check on LEVEL, in 02_data_validation.

TWO TREND SHAPES
----------------
  linear  A[t] = alpha + beta*t. One number, beta, is the trend in Mha/yr.
          Directly comparable to a line fitted to a single product.
  smooth  A[t] follows a random walk, free to bend. Use it to ask whether a
          straight line is defensible before quoting one.

          Caution: on the national series this variant currently samples
          badly -- divergences, maximum tree depth, low effective sample size.
          The random walk is weakly identified when several products are
          absent for long stretches, because the latent series can bend to
          absorb a product appearing or disappearing rather than being pinned
          by data. Its point estimate should not be quoted until that is fixed
          (non-centred parameterisation, or a tighter prior on the step size).
          It is still informative as a robustness check: the national decrease
          the linear model reports does NOT survive letting the series bend,
          which says that result depends on the straight-line assumption.

USAGE
    python 03_state_space_trend.py --province Saskatchewan
    python 03_state_space_trend.py --national --model smooth
    python 03_state_space_trend.py --province Ontario --products AAFC ESRI Copernicus
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
AREA_DIR = os.path.join(HERE, "..", "01_area_extraction", "outputs")
FIGS_DIR = os.path.join(HERE, "figs")

CROPLAND = 0
PRODUCTS = {
    "AAFC": "area_stats_lulc_100m.csv",
    "ACI": "area_stats_lulc_aci_100m.csv",
    "NRCan": "area_stats_lulc_nrcan_100m.csv",
    "Copernicus": "area_stats_lulc_copernicus_100m.csv",
    "ESRI": "area_stats_lulc_esri_100m.csv",
}
PROVINCE_NAMES = {
    10: "Newfoundland and Labrador", 11: "Prince Edward Island",
    12: "Nova Scotia", 13: "New Brunswick", 24: "Quebec", 35: "Ontario",
    46: "Manitoba", 47: "Saskatchewan", 48: "Alberta", 59: "British Columbia",
}


def load(products):
    frames = []
    for name in products:
        path = os.path.join(AREA_DIR, PRODUCTS[name])
        if not os.path.exists(path):
            print(f"[skip] {name}: {os.path.basename(path)} not found")
            continue
        d = pd.read_csv(path)
        d = d[d["LULC_Class"] == CROPLAND]
        d = d.groupby(["Year", "Province"])["Area_Hectares"].sum().reset_index()
        d["Product"] = name
        d["Mha"] = d["Area_Hectares"] / 1e6
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["Province_Name"] = df["Province"].map(PROVINCE_NAMES)
    return df[df["Province_Name"].notna()]


def build_series(df, province, national):
    if national:
        # Sum provinces, but only years where a product covers all ten, so a
        # national total never mixes a 10-province year with a 9-province one.
        g = df.groupby(["Product", "Year"]).agg(
            Mha=("Mha", "sum"), n=("Province", "nunique")).reset_index()
        g = g[g["n"] == 10]
        return g[["Product", "Year", "Mha"]], "Canada (10 provinces)"
    sub = df[df["Province_Name"] == province]
    return sub[["Product", "Year", "Mha"]], province


def fit(series, shape, draws, tune):
    import pymc as pm

    prods = sorted(series["Product"].unique())
    pidx = {p: i for i, p in enumerate(prods)}
    years = np.sort(series["Year"].unique())
    tidx = {y: i for i, y in enumerate(years)}

    p_i = series["Product"].map(pidx).to_numpy()
    t_i = series["Year"].map(tidx).to_numpy()
    y = series["Mha"].to_numpy()
    t_c = (years - years.mean()).astype(float)   # centred, so alpha is mid-series
    scale = max(y.std(), 1e-3)

    with pm.Model() as model:
        # Offsets sum to zero: fixes the arbitrary constant that makes the
        # absolute level unidentifiable, without asserting any product is right.
        b = pm.ZeroSumNormal("offset", sigma=2 * scale, shape=len(prods))

        # Each product gets its own noise scale, estimated from how internally
        # consistent its own series is. This is what discounts a jumpy product.
        s = pm.HalfNormal("sigma_product", sigma=scale, shape=len(prods))

        if shape == "linear":
            alpha = pm.Normal("alpha", mu=y.mean(), sigma=3 * scale)
            beta = pm.Normal("beta", mu=0.0, sigma=scale)   # Mha per year
            A = pm.Deterministic("A", alpha + beta * t_c)
        else:
            step = pm.HalfNormal("step", sigma=0.5 * scale)
            A = pm.Deterministic(
                "A", pm.GaussianRandomWalk(
                    "A_raw", sigma=step, init_dist=pm.Normal.dist(y.mean(), 3 * scale),
                    shape=len(years)))
            # Slope of the straight line through the fitted latent series, so a
            # smooth fit still yields a comparable single number.
            pm.Deterministic("beta", pm.math.dot(t_c, A - A.mean())
                             / np.dot(t_c, t_c))

        mu = A[t_i] + b[p_i]
        # StudentT rather than Normal: one bad vintage should not drag the
        # latent series, and these products do produce occasional bad vintages.
        pm.StudentT("obs", nu=4, mu=mu, sigma=s[p_i], observed=y)

        idata = pm.sample(draws, tune=tune, chains=4, target_accept=0.95,
                          progressbar=False, random_seed=7)
    return idata, prods, years


def report(idata, prods, years, label, shape):
    import arviz as az

    post = idata.posterior
    beta = post["beta"].values.ravel()
    lo, hi = np.percentile(beta, [3, 97])
    span = years.max() - years.min()

    print(f"\n{'=' * 66}\n{label}   ({shape} latent trend)\n{'=' * 66}")
    print(f"  years {years.min()}-{years.max()}   products {', '.join(prods)}")
    print(f"\n  trend      {beta.mean():+.4f} Mha/yr   94% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"  over {span} yr {beta.mean()*span:+.2f} Mha      "
          f"94% CI [{lo*span:+.2f}, {hi*span:+.2f}]")
    sign = ("increase" if lo > 0 else "decrease" if hi < 0 else
            "NOT distinguishable from no change")
    print(f"  direction  {sign}")

    print("\n  per-product noise (lower = steadier, gets more weight):")
    sp = post["sigma_product"].mean(dim=("chain", "draw")).values
    off = post["offset"].mean(dim=("chain", "draw")).values
    for p, sd, o in sorted(zip(prods, sp, off), key=lambda r: r[1]):
        print(f"     {p:<12} sigma {sd:6.3f} Mha     offset {o:+7.3f} Mha")

    rh = az.rhat(idata)
    worst = float(max(float(rh[v].max()) for v in rh.data_vars))
    print(f"\n  convergence: worst r-hat {worst:.3f}"
          f"{'  OK' if worst < 1.01 else '  <-- CHECK, should be < 1.01'}")
    return beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--province", default="Saskatchewan")
    ap.add_argument("--national", action="store_true")
    ap.add_argument("--products", nargs="+", default=list(PRODUCTS),
                    choices=list(PRODUCTS))
    ap.add_argument("--model", choices=["linear", "smooth"], default="linear")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--tune", type=int, default=2000)
    ap.add_argument("--compare-single", action="store_true",
                    help="Also fit each product alone, to show what the joint "
                         "model changes")
    a = ap.parse_args()

    df = load(a.products)
    series, label = build_series(df, a.province, a.national)
    if series.empty:
        raise SystemExit(f"No data for {label}")

    idata, prods, years = fit(series, a.model, a.draws, a.tune)
    report(idata, prods, years, label, a.model)

    if a.compare_single:
        print(f"\n  {'-' * 62}\n  each product fitted ALONE, ordinary least squares:")
        for p in prods:
            s = series[series["Product"] == p].sort_values("Year")
            if len(s) < 3:
                print(f"     {p:<12} only {len(s)} points"); continue
            sl = np.polyfit(s["Year"], s["Mha"], 1)[0]
            print(f"     {p:<12} {sl:+.4f} Mha/yr   ({len(s)} points, "
                  f"{s.Year.min()}-{s.Year.max()})")
        print("\n  The joint estimate is not an average of these. Products with")
        print("  erratic series are down-weighted by their own fitted sigma.")


if __name__ == "__main__":
    main()
