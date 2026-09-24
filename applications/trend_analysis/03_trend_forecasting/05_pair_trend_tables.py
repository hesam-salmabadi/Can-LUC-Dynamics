"""Run the joint trend model for two product sets, Canada and every zone.

WHY TWO SETS
------------
    AAFC + ESRI            two lineages, one product each. The cleanest
                           statement available: nothing in it is double-counted,
                           and no shared-error term is needed. But AAFC's last
                           vintage is 2020 and ESRI's first is 2017, so the two
                           share ONE year and the offset between them rests on
                           that single vintage.

    AAFC + NRCan + ESRI    adds the second lineage member, with a shared error
                           term at every year two lineage products both report
                           (2010, 2015, 2020). The term charges their common
                           deviation once, so NRCan cannot manufacture agreement
                           with AAFC.

The second set is the test of whether the first is fragile. NRCan publishes no
year AAFC does not already publish, so anything it changes comes from
disagreement rather than from new coverage.

EXCLUDED
--------
ACI and Copernicus, for opposite reasons -- see DEFAULT_PRODUCTS in
03_state_space_trend.py. ACI is the sharper case: its national series falls
6.1 Mha to a floor in 2017-18 and then climbs 4.8 Mha back, so a fitted slope
reports where the window was cut rather than what the land did. Restricting it
to 2018 onward, meant to drop the superseded sensors, instead lands exactly on
that floor and selects the rising limb: ACI + ESRI returned +0.27 Mha/yr
nationally, +2.2 Mha in eight years, against no change from AAFC + ESRI on the
same period. A 2013 start reverses the sign. ACI remains fine for a single-year
snapshot and unusable for a trend at any start year.

OUTPUT
    Four tables -- Canada and by zone, for each set -- to stdout as Markdown and
    to outputs/ as CSV.

USAGE
    python 05_pair_trend_tables.py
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

PRODUCT_SETS = [("AAFC", "ESRI"), ("AAFC", "NRCan", "ESRI")]


def verdict(lo, hi):
    if lo > 0:
        return "increase"
    if hi < 0:
        return "decrease"
    return "no change"


def one_fit(df, zone, national, draws, tune):
    series, label = ss.build_series(df, zone, national)
    if series.empty or series["Product"].nunique() < 2:
        return None

    # The sampler's progress chatter -- most of it on stderr -- would bury the
    # tables, and thirty-odd fits produce a lot of it.
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        idata, prods, years = ss.fit(series, "linear", draws, tune)

    import arviz as az

    beta = idata.posterior["beta"].values.ravel()
    lo, hi = np.percentile(beta, [3, 97])
    sp = idata.posterior["sigma_product"].mean(dim=("chain", "draw")).values
    span = int(years.max() - years.min())

    # Reported per row, not just checked. The sampler's own warnings go to the
    # stderr this function swallows, so without this column a fit that failed to
    # converge would appear in the table looking exactly like one that did.
    rh = az.rhat(idata)
    worst = max(float(rh[v].max()) for v in rh.data_vars)

    row = {
        "Zone": label,
        "Years": f"{years.min()}-{years.max()}",
        "Trend_Mha_yr": beta.mean(),
        "CI_low": lo,
        "CI_high": hi,
        f"Over_{span}yr_Mha": beta.mean() * span,
        "Verdict": verdict(lo, hi),
        "rhat": worst,
    }
    # Each product's own line, so the joint number can be read against what the
    # inputs said separately -- a joint estimate that sits on one of them is a
    # joint estimate that learned nothing from the others.
    for p, sd in zip(prods, sp):
        s = series[series["Product"] == p].sort_values("Year")
        row[f"{p}_alone"] = (np.polyfit(s["Year"], s["Mha"], 1)[0]
                             if len(s) >= 3 else np.nan)
        row[f"{p}_sigma"] = sd
    return row


def md_table(d):
    """Markdown pipe table. Hand-rolled so the script needs no `tabulate`."""
    cols = list(d.columns)
    rows = [[str(v) for v in r] for r in d.itertuples(index=False)]
    w = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c)
         for i, c in enumerate(cols)]
    line = lambda cells: "| " + " | ".join(
        c.ljust(w[i]) for i, c in enumerate(cells)) + " |"
    return "\n".join([line(cols),
                      "|" + "|".join("-" * (x + 2) for x in w) + "|",
                      *(line(r) for r in rows)])


def as_markdown(df, pair, scope):
    d = df.copy()
    over = [c for c in d.columns if c.startswith("Over_")][0]
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:+.4f}")
    d["94% CI"] = "[" + d["CI_low"] + ", " + d["CI_high"] + "]"
    d["rhat"] = df["rhat"].map(lambda v: f"{v:.3f}"
                               + ("" if v < 1.01 else "  CHECK"))
    cols = (["Zone", "Years", "Trend_Mha_yr", "94% CI", over, "Verdict"]
            + [c for c in df.columns if c.endswith(("_alone", "_sigma"))]
            + ["rhat"])
    d = d[cols].rename(columns={"Trend_Mha_yr": "Trend (Mha/yr)",
                                over: over.replace("_", " ")})
    head = f"### {' + '.join(pair)} -- {scope}"
    return head + "\n\n" + md_table(d) + "\n"


def main():
    ap = argparse.ArgumentParser()
    # Matches 03_state_space_trend.py. The shared-error term needs the longer
    # run: at 2000/2000 the three-product fits do not reliably converge.
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--tune", type=int, default=4000)
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    blocks = []

    for pair in PRODUCT_SETS:
        print(f"\nfitting {' + '.join(pair)} ...", flush=True)
        df = ss.load(list(pair))

        nat = one_fit(df, None, True, a.draws, a.tune)
        nat_df = pd.DataFrame([nat]) if nat else pd.DataFrame()

        rows = []
        for z in ss.ZONES:
            print(f"  {z}", flush=True)
            r = one_fit(df, z, False, a.draws, a.tune)
            if r:
                rows.append(r)
        zone_df = pd.DataFrame(rows)

        for scope, d in (("Canada", nat_df), ("by zone", zone_df)):
            if d.empty:
                continue
            slug = f"{'_'.join(p.lower() for p in pair)}_" \
                   f"{'canada' if scope == 'Canada' else 'zones'}"
            d.to_csv(os.path.join(OUT_DIR, f"05_trend_{slug}.csv"), index=False)
            blocks.append(as_markdown(d, pair, scope))

    text = "\n".join(blocks)
    print("\n" + text)
    md = os.path.join(OUT_DIR, "05_pair_trend_tables.md")
    with open(md, "w") as fh:
        fh.write(text)
    print(f"wrote {md} and four CSVs in {OUT_DIR}")


if __name__ == "__main__":
    main()
