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

WHICH PRODUCTS, AND THE SHARED LINEAGE ERROR
--------------------------------------------
"Several products" only helps if they are several pieces of evidence. AAFC Land
Use is built from ACI and NRCan, so those three are one lineage and their errors
are correlated; entering them as independent readings would report a precision
that is not there. Rather than drop them, the model gives any two lineage
products that appear together a shared error term at each year they both report
(shared_error_index). Deviation common to them is charged once, and only what is
left over counts as each product's own evidence.

The default is AAFC and ESRI. ACI and Copernicus are excluded outright, for
opposite reasons, and NRCan is supported but not default; see DEFAULT_PRODUCTS
below for all three cases.

WHAT THE SHARED TERM SHOWS FOR NRCAN
------------------------------------
NRCan publishes 2010, 2015 and 2020. AAFC publishes 2000, 2005, 2010, 2015 and
2020. NRCan therefore contributes NO year that AAFC does not already cover, and
at the three years it does cover it is from the same lineage -- exactly the
agreement the shared term is built to discount. The national interval WIDENS
when NRCan is added, from [-0.0217, +0.0157] to [-0.0217, +0.0505]: the lower
bound does not move and the upper triples. That is the model working. NRCan
brings disagreement without bringing new information, and the honest response to
that is a wider interval, not a narrower one. Checked at seeds 1, 7 and 42, the
trend is -0.0005 to -0.0017 and the upper bound +0.045 to +0.054, so the width
is a property of the posterior and not of one run.

USAGE
    python 03_state_space_trend.py --zone Saskatchewan
    python 03_state_space_trend.py --national --model smooth
    python 03_state_space_trend.py --zone "Atlantic (NL, PE, NS, NB)"
    python 03_state_space_trend.py --national --products AAFC ESRI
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

# AAFC Land Use is built from ACI and NRCan, so the three are one lineage and
# their errors are correlated. They are not treated as independent readings:
# any two of them appearing together get a shared error term per year (see
# shared_error_index), which charges their common deviation once rather than
# counting it as two products agreeing.
LINEAGE = {"AAFC", "ACI", "NRCan"}

# Two of the five products are used by default: AAFC and ESRI, separate
# lineages, separate sensors, neither derived from the other.
#
# Excluded:
#
#   ACI         its series is V-shaped over the record -- down 6.1 Mha to a
#               floor in 2017-18, then up 4.8 Mha -- so a fitted slope reports
#               where the window was cut rather than what the land did. See the
#               head of 05_pair_trend_tables.py. Usable for a single-year
#               snapshot, not for a trend, at any start year.
#   Copernicus  its series barely moves, so the model reads it as the most
#               precise product and hands it the most weight. CGLS-LC100 is a
#               baseline product with inter-annual change suppressed by design:
#               it is flat because it cannot move, not because it is accurate.
#   NRCan       not in the default, but supported: run --products AAFC NRCan
#               ESRI and the shared error term above applies automatically.
#               It publishes 2010, 2015 and 2020, every one of which AAFC also
#               publishes, so it contributes no year the record lacks and can
#               only disagree -- the national interval widens when it is added,
#               and no verdict changes in any zone. Keeping it out of the
#               default also keeps the headline free of the objection that a
#               product and one of its own inputs were counted as independent
#               witnesses; that it changes nothing is reported separately.
#
# Pass --products explicitly to override.
DEFAULT_PRODUCTS = ["AAFC", "ESRI"]
PROVINCE_NAMES = {
    10: "Newfoundland and Labrador", 11: "Prince Edward Island",
    12: "Nova Scotia", 13: "New Brunswick", 24: "Quebec", 35: "Ontario",
    46: "Manitoba", 47: "Saskatchewan", 48: "Alberta", 59: "British Columbia",
}

# The four Atlantic provinces are analysed as one zone. Individually they hold
# 0.1-0.4 Mha of cropland, small enough that a one-pixel-wide misregistration
# along a coastline moves a provincial total by a large percentage, which is
# what makes their per-province errors in 02_data_validation so extreme. Pooled,
# they are ~1 Mha and behave like a normal unit. Every other province stands
# alone; the national total is unaffected, being a sum either way.
MARITIMES = {10, 11, 12, 13}
MARITIMES_LABEL = "Atlantic (NL, PE, NS, NB)"

ZONE_NAMES = {**{c: MARITIMES_LABEL for c in MARITIMES},
              **{c: n for c, n in PROVINCE_NAMES.items() if c not in MARITIMES}}
ZONES = [MARITIMES_LABEL] + [PROVINCE_NAMES[c] for c in
                             (24, 35, 46, 47, 48, 59)]


# Earliest vintage of each product whose method is stable enough to read a trend
# from. A product is only evidence about change if its errors stay put, so years
# produced by a superseded method are dropped rather than modelled.
#
# ACI 2018. Its inputs changed repeatedly: Prairies only at 56 m in 2009-10;
# national at 30 m from 2011, with 2012 leaning on radar for want of affordable
# optical; Newfoundland and a move to Landsat-8 in 2013; Sentinel-2 and Gaofen-1
# added in 2016; Gaofen dropped after 2017. From 2018 the optical basis is
# settled (Landsat-8 and Sentinel-2). Two later changes remain inside the
# window: RCM replaces RADARSAT-2 in 2021, and Landsat-9 joins in 2022. Neither
# is a change of method, but both are reasons to read an ACI trend as provisional.
#
# The other products are used whole. Their own first vintage is their start.
STABLE_FROM = {"ACI": 2018}


def load(products, stable_only=True):
    frames = []
    for name in products:
        path = os.path.join(AREA_DIR, PRODUCTS[name])
        if not os.path.exists(path):
            print(f"[skip] {name}: {os.path.basename(path)} not found")
            continue
        d = pd.read_csv(path)
        d = d[d["LULC_Class"] == CROPLAND]
        if stable_only and name in STABLE_FROM:
            n0 = d["Year"].nunique()
            d = d[d["Year"] >= STABLE_FROM[name]]
            print(f"[{name}] kept {d['Year'].nunique()} of {n0} vintages "
                  f"({STABLE_FROM[name]} onward; earlier method superseded)")
        d = d.groupby(["Year", "Province"])["Area_Hectares"].sum().reset_index()
        d["Product"] = name
        d["Mha"] = d["Area_Hectares"] / 1e6
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["Province_Name"] = df["Province"].map(PROVINCE_NAMES)
    df["Zone"] = df["Province"].map(ZONE_NAMES)
    return df[df["Province_Name"].notna()]


def build_series(df, zone, national):
    if national:
        # Sum provinces, but only years where a product covers all ten, so a
        # national total never mixes a 10-province year with a 9-province one.
        g = df.groupby(["Product", "Year"]).agg(
            Mha=("Mha", "sum"), n=("Province", "nunique")).reset_index()
        g = g[g["n"] == 10]
        return g[["Product", "Year", "Mha"]], "Canada (10 provinces)"

    sub = df[df["Zone"] == zone]
    if zone == MARITIMES_LABEL:
        # Same guard as the national total: only keep years in which a product
        # reports all four Atlantic provinces, so the zone total never mixes a
        # four-province year with a three-province one.
        g = sub.groupby(["Product", "Year"]).agg(
            Mha=("Mha", "sum"), n=("Province", "nunique")).reset_index()
        sub = g[g["n"] == len(MARITIMES)]
    return sub[["Product", "Year", "Mha"]], zone


def shared_error_index(series, prods, years):
    """Which observations carry the AAFC-lineage shared error term.

    AAFC Land Use is built from ACI and NRCan, so when two of the three miss the
    truth the same way in the same year, that is one error seen twice, not two
    products corroborating each other. Without a shared term the model reads it
    as corroboration and reports a precision that is not there.

    The term is defined only at years where at least TWO lineage products report.
    At a year with a single lineage observation there is no corroboration to
    cancel, and a shared term there would merely be a second name for that
    product's own noise -- the two would trade off freely and inflate the
    posterior for no reason. AAFC and NRCan share 2010, 2015 and 2020; those are
    the years that matter.

    Returns (obs_index, n_shared_years). obs_index[i] is the position of that
    observation's shared term, or -1 if it carries none.
    """
    lineage = [p for p in prods if p in LINEAGE]
    if len(lineage) < 2:
        return None, 0

    present = series[series["Product"].isin(lineage)].groupby("Year")[
        "Product"].nunique()
    shared = [yr for yr in years if present.get(yr, 0) >= 2]
    if not shared:
        return None, 0

    slot = {yr: k for k, yr in enumerate(shared)}
    idx = np.array([
        slot.get(yr, -1) if p in LINEAGE else -1
        for p, yr in zip(series["Product"], series["Year"])])
    return idx, len(shared)


def fit(series, shape, draws, tune, seed=7):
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

    u_i, n_shared = shared_error_index(series, prods, years)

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

        if u_i is not None:
            # One shared deviation per year, added to every lineage product's
            # prediction in that year. Deviation they share is charged to this
            # term once instead of being counted as independent agreement; what
            # remains in s[p] is each product's own idiosyncratic error.
            #
            # Non-centred (raw ~ Normal(0,1), scaled by tau): with three shared
            # years the centred form has a funnel that the sampler cannot
            # traverse, which showed up as divergences.
            # Prior deliberately tighter than the per-product one. At a shared
            # year there are two observations and three error terms (the shared
            # one and each product's own), so tau and s[p] are only weakly
            # separated by the data and a flat prior lets them trade off along a
            # ridge -- r-hat 1.13 with sigma=scale. Half that is still wide
            # against the deviations actually seen and samples cleanly.
            tau = pm.HalfNormal("sigma_lineage", sigma=0.5 * scale)
            u_raw = pm.Normal("u_raw", 0.0, 1.0, shape=n_shared)
            u = pm.Deterministic("u_lineage", tau * u_raw)
            mu = mu + pm.math.switch(u_i >= 0, u[np.maximum(u_i, 0)], 0.0)
        # StudentT rather than Normal: one bad vintage should not drag the
        # latent series, and these products do produce occasional bad vintages.
        pm.StudentT("obs", nu=4, mu=mu, sigma=s[p_i], observed=y)

        # target_accept is high because the lineage shared-error term leaves a
        # ridge between tau and the lineage products' own noise; at 0.95 the
        # sampler takes too-large steps along it and chains separate.
        idata = pm.sample(draws, tune=tune, chains=4,
                          target_accept=0.99 if u_i is not None else 0.95,
                          progressbar=False, random_seed=seed)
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
        tag = "  [lineage]" if p in LINEAGE else ""
        print(f"     {p:<12} sigma {sd:6.3f} Mha     offset {o:+7.3f} Mha{tag}")

    if "sigma_lineage" in post:
        tau = float(post["sigma_lineage"].mean())
        own = np.mean([sd for p, sd in zip(prods, sp) if p in LINEAGE])
        print(f"\n  shared lineage error  tau {tau:.3f} Mha   "
              f"vs mean own error {own:.3f} Mha")
        print("     tau is the part of the lineage products' deviation that is")
        print("     common to them. Large relative to their own error means they")
        print("     were largely one reading, and the model has stopped counting")
        print("     them as two.")

    rh = az.rhat(idata)
    worst = float(max(float(rh[v].max()) for v in rh.data_vars))
    print(f"\n  convergence: worst r-hat {worst:.3f}"
          f"{'  OK' if worst < 1.01 else '  <-- CHECK, should be < 1.01'}")
    return beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zone", default="Saskatchewan", choices=ZONES,
                    help="Province, or the pooled Atlantic zone")
    ap.add_argument("--national", action="store_true")
    ap.add_argument("--products", nargs="+", default=DEFAULT_PRODUCTS,
                    choices=list(PRODUCTS))
    ap.add_argument("--model", choices=["linear", "smooth"], default="linear")
    # Higher than a two-product fit needs, because the shared-error term makes
    # the posterior harder to explore. Costs seconds; buys convergence.
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--tune", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--compare-single", action="store_true",
                    help="Also fit each product alone, to show what the joint "
                         "model changes")
    a = ap.parse_args()

    df = load(a.products)
    series, label = build_series(df, a.zone, a.national)
    if series.empty:
        raise SystemExit(f"No data for {label}")

    idata, prods, years = fit(series, a.model, a.draws, a.tune, a.seed)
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
