"""Does the trend survive dropping the AAFC vintages we have reason to distrust?

WHY THIS AND NOT LEAVE-ONE-OUT
------------------------------
06_leverage_and_loo drops one observation at a time. That answers "does the
answer hang on any single vintage", and nationally it does -- removing AAFC
2000, 2005, 2015 or 2020 individually flips the sign.

It does not answer the question actually being asked here. The concern is not
that some one vintage is influential; it is that AAFC's two earliest vintages,
2000 and 2005, are less reliable than 2010 onward, evidenced independently by an
implausible step in urban area between 2005 and 2010 in every province. If both
are suspect, the fit that matters is the one with BOTH removed, and
leave-one-out never constructs it.

The distinction is worth keeping straight. Leave-one-out measures SENSITIVITY:
it says the estimate depends on a point. It cannot say a point is WRONG. That
judgement comes from outside the series -- here, from the urban artefact -- and
is stronger evidence than any resampling diagnostic, because it is about the
data-generating process rather than about the arithmetic.

So this is not a robustness check. It is a data decision, reported honestly:
each geography is fitted four ways, and the scenarios are shown side by side so
the cost of the decision is visible rather than buried.

    full          every vintage
    no_2000       AAFC 2000 dropped
    no_2005       AAFC 2005 dropped
    from_2010     AAFC 2000 and 2005 both dropped  <- the scenario in question

WHAT TO LOOK FOR
----------------
A verdict that is identical across all four is a verdict that does not depend on
the suspect era. A verdict that changes in `from_2010` means the finding rests
on vintages we have independent reason to doubt, and should not be reported
without that caveat attached.

Dropping the early vintages also shortens the record, so `from_2010` will carry
a wider interval. A widened interval is not a failure -- it is the price of the
decision, and quoting the narrow one while believing the early data is bad would
be the actual error.

USAGE
    python 07_vintage_sensitivity.py                 # Canada + every zone
    python 07_vintage_sensitivity.py --zone Ontario
    python 07_vintage_sensitivity.py --products AAFC NRCan ESRI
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

# (name, vintages removed). Keyed by product so the same scenario means the same
# thing when NRCan is in the set -- NRCan has no pre-2010 vintage, so only AAFC
# is affected either way.
SCENARIOS = [
    ("full", []),
    ("no_2000", [("AAFC", 2000)]),
    ("no_2005", [("AAFC", 2005)]),
    ("from_2010", [("AAFC", 2000), ("AAFC", 2005)]),
]


def drop(series, spec):
    out = series
    for product, year in spec:
        out = out[~((out["Product"] == product) & (out["Year"] == year))]
    return out.reset_index(drop=True)


def verdict(lo, hi):
    return "increase" if lo > 0 else "decrease" if hi < 0 else "no change"


def run(series, label, draws, tune):
    rows = []
    for name, spec in SCENARIOS:
        sub = drop(series, spec)
        if sub["Product"].nunique() < 2:
            continue
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            idata, prods, years = ss.fit(sub, "linear", draws, tune)
        import arviz as az
        b = idata.posterior["beta"].values.ravel()
        lo, hi = np.percentile(b, [3, 97])
        rh = az.rhat(idata)
        rows.append({
            "Zone": label, "Scenario": name,
            "n_obs": len(sub),
            "Years": f"{years.min()}-{years.max()}",
            "Trend": b.mean(), "CI_low": lo, "CI_high": hi,
            "CI_width": hi - lo, "Verdict": verdict(lo, hi),
            "rhat": max(float(rh[v].max()) for v in rh.data_vars),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="+", default=["AAFC", "ESRI"],
                    choices=list(ss.PRODUCTS))
    ap.add_argument("--zone", default=None, choices=ss.ZONES,
                    help="One zone; default is Canada plus every zone")
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--tune", type=int, default=4000)
    a = ap.parse_args()

    df = ss.load(a.products)
    targets = ([(a.zone, False)] if a.zone
               else [(None, True)] + [(z, False) for z in ss.ZONES])

    rows = []
    for zone, national in targets:
        series, label = ss.build_series(df, zone, national)
        if series.empty or series["Product"].nunique() < 2:
            continue
        print(f"  {label} ...", flush=True)
        rows += run(series.reset_index(drop=True), label, a.draws, a.tune)

    d = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    slug = "_".join(p.lower() for p in sorted(a.products))
    out = os.path.join(OUT_DIR, f"07_vintage_sensitivity_{slug}.csv")
    d.to_csv(out, index=False)

    print(f"\n{'Zone':<26}{'scenario':<11}{'n':>4}{'trend':>10}"
          f"{'94% CI':>22}{'width':>9}  verdict")
    for zone, g in d.groupby("Zone", sort=False):
        flip = g["Verdict"].nunique() > 1
        for _, r in g.iterrows():
            mark = "  <-- CHANGES" if flip and r["Scenario"] == "from_2010" \
                else ("  CHECK" if r["rhat"] >= 1.01 else "")
            print(f"{zone if r['Scenario'] == 'full' else '':<26}"
                  f"{r['Scenario']:<11}{int(r['n_obs']):>4}{r['Trend']:>+10.4f}"
                  f"   [{r['CI_low']:+.4f}, {r['CI_high']:+.4f}]"
                  f"{r['CI_width']:>9.4f}  {r['Verdict']}{mark}")
        print()

    changed = [z for z, g in d.groupby("Zone") if g["Verdict"].nunique() > 1]
    if changed:
        print("VERDICT DEPENDS ON THE SUSPECT VINTAGES: " + ", ".join(changed))
    else:
        print("Every verdict is identical across all four scenarios.")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
