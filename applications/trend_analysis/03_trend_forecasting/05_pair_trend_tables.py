"""Run the joint trend model for two independent product pairs, every zone.

WHY TWO PAIRS
-------------
The model needs products that are separate evidence. Of the five, AAFC, ACI and
NRCan share a lineage -- the first is built from the other two -- so at most one
of those three may appear in any fit. That leaves two usable pairs, and they
answer different questions because they cover different periods:

    AAFC + ESRI    2000-2025.  Long. Tests whether cropland has moved over a
                   quarter century. But AAFC's last vintage is 2020 and ESRI's
                   first is 2017, so the pair shares ONE year (2020), and the
                   offset between them rests on that single vintage.

    ACI  + ESRI    2018-2025.  Short, so it can only speak to the recent period,
                   and both products are annual and comparatively noisy. But
                   they share eight years, so the offset is well determined.
                   ACI is restricted to 2018 onward (STABLE_FROM in
                   03_state_space_trend.py): before that its sensors changed
                   repeatedly, and a bias that moves is the one kind the model
                   cannot absorb.

Neither pair is sufficient alone. Agreement between them is the useful signal;
disagreement localises the problem to either the long-run offset or the short
window.

WHAT THE RESULT WAS, AND WHY THE SECOND PAIR IS NOT USABLE
----------------------------------------------------------
The two pairs contradict each other outright. AAFC+ESRI reports no national
change; ACI+ESRI reports +0.27 Mha/yr, which is +2.2 Mha in eight years.

The national ACI series says why. It is not drifting, it is V-shaped:

    2013  49.25   2016  45.06   2019  45.62   2022  47.58   2025  48.10
    2014  47.97   2017  43.19   2020  46.34   2023  47.76
    2015  45.93   2018  43.32   2021  46.03   2024  47.76

It falls 6.1 Mha to a floor in 2017-18, then climbs 4.8 Mha back. Cutting the
series at 2018 lands exactly on that floor, so the restriction meant to remove
the method change instead selected the rising limb of a swing, and the +0.27
is a property of where the window starts rather than of Canadian cropland. A
2013 start would give a trend of the opposite sign on the same data.

So the 2018 cut does NOT stabilise ACI. Two of its inputs still change inside
the window (RCM in 2021, Landsat-9 in 2022), and the swing spans the cut in
both directions. The ACI+ESRI tables are kept because the contradiction is the
finding, not because the trend in them should be quoted.

OUTPUT
    Four tables -- national and by zone, for each pair -- to stdout as Markdown
    and to outputs/ as CSV.

USAGE
    python 05_pair_trend_tables.py
    python 05_pair_trend_tables.py --draws 4000 --tune 4000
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

PAIRS = [("AAFC", "ESRI"), ("ACI", "ESRI")]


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

    beta = idata.posterior["beta"].values.ravel()
    lo, hi = np.percentile(beta, [3, 97])
    sp = idata.posterior["sigma_product"].mean(dim=("chain", "draw")).values
    span = int(years.max() - years.min())

    row = {
        "Zone": label,
        "Years": f"{years.min()}-{years.max()}",
        "Trend_Mha_yr": beta.mean(),
        "CI_low": lo,
        "CI_high": hi,
        f"Over_{span}yr_Mha": beta.mean() * span,
        "Verdict": verdict(lo, hi),
    }
    # Each product's own line, so the joint number can be read against what the
    # two inputs said separately -- a joint estimate that sits on one of them is
    # a joint estimate that learned nothing from the other.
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
    cols = (["Zone", "Years", "Trend_Mha_yr", "94% CI", over, "Verdict"]
            + [c for c in df.columns if c.endswith(("_alone", "_sigma"))])
    d = d[cols].rename(columns={"Trend_Mha_yr": "Trend (Mha/yr)",
                                over: over.replace("_", " ")})
    head = f"### {' + '.join(pair)} -- {scope}"
    return head + "\n\n" + md_table(d) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--tune", type=int, default=2000)
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    blocks = []

    for pair in PAIRS:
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
