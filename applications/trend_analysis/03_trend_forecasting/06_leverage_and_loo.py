"""How much does the national trend rest on individual AAFC observations?

THE CONCERN
-----------
AAFC spans 2000-2020 and ESRI 2017-2025, so AAFC holds every observation before
2017. A slope is most sensitive to points far from the middle of the record, and
those points are AAFC's alone. On top of that AAFC is fitted the smallest noise
scale, so it is weighted most heavily per point. The two effects compound, and a
trend that rests on five vintages of one product is not the multi-product
estimate it appears to be.

This measures both, rather than asserting either way.

LEVERAGE
--------
For a weighted straight-line fit the slope is

    beta = sum_i w_i (t_i - tbar) (y_i - ybar) / sum_i w_i (t_i - tbar)^2

so observation i's influence on the slope is proportional to

    w_i (t_i - tbar)^2          w_i = 1 / s_p(i)^2

Two things drive it: how heavily the product is weighted, and how far the year
sits from the weighted mean year. The script reports each observation's share of
the total, which is a property of the design and the fitted weights alone --
no resampling needed.

LEAVE-ONE-OUT
-------------
Leverage says which points COULD move the answer. It does not say whether they
DO, because a high-leverage point sitting exactly where the rest of the data
predicts changes nothing when removed. So each observation is dropped in turn
and the model refitted. What matters is the spread of the resulting trends
against the credible interval of the full fit: if dropping one vintage moves the
estimate further than the interval is wide, the interval is not describing the
real uncertainty.

USAGE
    python 06_leverage_and_loo.py                    # AAFC + ESRI, national
    python 06_leverage_and_loo.py --products AAFC NRCan ESRI
    python 06_leverage_and_loo.py --zone Ontario
    python 06_leverage_and_loo.py --leverage-only    # skip the refits
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")

_spec = importlib.util.spec_from_file_location(
    "ss", os.path.join(HERE, "03_state_space_trend.py"))
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)


def fit_quiet(series, draws, tune):
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        return ss.fit(series, "linear", draws, tune)


def leverage(series, prods, sigmas):
    """Each observation's share of the slope's information."""
    s = {p: sd for p, sd in zip(prods, sigmas)}
    d = series.copy()
    d["w"] = d["Product"].map(lambda p: 1.0 / s[p] ** 2)
    tbar = np.average(d["Year"], weights=d["w"])
    d["lev"] = d["w"] * (d["Year"] - tbar) ** 2
    d["lev_pct"] = 100.0 * d["lev"] / d["lev"].sum()
    d["dist_from_tbar"] = d["Year"] - tbar
    return d.sort_values("lev_pct", ascending=False), tbar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="+", default=["AAFC", "ESRI"],
                    choices=list(ss.PRODUCTS))
    ap.add_argument("--zone", default=None, choices=ss.ZONES)
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--tune", type=int, default=4000)
    ap.add_argument("--leverage-only", action="store_true")
    a = ap.parse_args()

    df = ss.load(a.products)
    series, label = ss.build_series(df, a.zone, a.zone is None)
    series = series.reset_index(drop=True)

    idata, prods, years = fit_quiet(series, a.draws, a.tune)
    beta = idata.posterior["beta"].values.ravel()
    full, lo, hi = beta.mean(), *np.percentile(beta, [3, 97])
    sigmas = idata.posterior["sigma_product"].mean(dim=("chain", "draw")).values

    print(f"\n{'=' * 72}\n{label}   {' + '.join(prods)}\n{'=' * 72}")
    print(f"full fit   trend {full:+.4f} Mha/yr   94% CI [{lo:+.4f}, {hi:+.4f}]"
          f"   width {hi - lo:.4f}")

    lev, tbar = leverage(series, prods, sigmas)
    print(f"\nLEVERAGE   weighted mean year {tbar:.1f}")
    print(f"{'product':<8}{'year':>6}{'sigma':>9}{'weight':>10}"
          f"{'yr-tbar':>10}{'share of slope':>16}")
    for _, r in lev.iterrows():
        sd = sigmas[prods.index(r["Product"])]
        print(f"{r['Product']:<8}{int(r['Year']):>6}{sd:>9.3f}"
              f"{1/sd**2:>10.1f}{r['dist_from_tbar']:>+10.1f}"
              f"{r['lev_pct']:>15.1f}%")
    by_prod = lev.groupby("Product")["lev_pct"].sum().sort_values(
        ascending=False)
    print("\n  by product:  " + "   ".join(
        f"{p} {v:.1f}%" for p, v in by_prod.items()))

    if a.leverage_only:
        return

    print(f"\nLEAVE-ONE-OUT   refitting {len(series)} times")
    rows = []
    for i in range(len(series)):
        drop = series.iloc[i]
        sub = series.drop(index=i)
        if sub["Product"].nunique() < 2 or (
                sub.groupby("Product").size() < 3).any():
            print(f"  skip {drop['Product']} {int(drop['Year'])}: "
                  "would leave a product with fewer than 3 points")
            continue
        b = fit_quiet(sub, a.draws, a.tune)[0].posterior["beta"].values.ravel()
        rows.append({"Product": drop["Product"], "Year": int(drop["Year"]),
                     "Mha": drop["Mha"], "trend": b.mean(),
                     "shift": b.mean() - full,
                     "shift_in_CI_widths": (b.mean() - full) / (hi - lo)})
        print(f"  drop {drop['Product']:<6} {int(drop['Year'])}   "
              f"trend {b.mean():+.4f}   shift {b.mean() - full:+.4f}"
              f"   ({rows[-1]['shift_in_CI_widths']:+.2f} CI widths)")

    loo = pd.DataFrame(rows).sort_values("shift", key=abs, ascending=False)
    os.makedirs(OUT_DIR, exist_ok=True)
    slug = ("canada" if a.zone is None else
            a.zone.split()[0].lower()) + "_" + "_".join(
        p.lower() for p in sorted(prods))
    out = os.path.join(OUT_DIR, f"06_leverage_loo_{slug}.csv")
    lev.to_csv(out.replace("_loo_", "_lev_"), index=False)
    loo.to_csv(out, index=False)

    worst = loo.iloc[0]
    print(f"\n  largest single-vintage effect: dropping {worst['Product']} "
          f"{int(worst['Year'])} moves the trend {worst['shift']:+.4f}, "
          f"{abs(worst['shift_in_CI_widths']):.2f} of a CI width")
    print(f"  range of leave-one-out trends "
          f"{loo['trend'].min():+.4f} to {loo['trend'].max():+.4f}   "
          f"(full-fit CI spans {lo:+.4f} to {hi:+.4f})")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
