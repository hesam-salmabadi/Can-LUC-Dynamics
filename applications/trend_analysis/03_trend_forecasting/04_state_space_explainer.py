"""Illustrate what the joint trend model does that a single line fit cannot.

Four panels, built from the same fit as 03_state_space_trend.py:

  (a) THE PROBLEM. Each product as published, with its own ordinary least
      squares line. The lines fan out and can disagree in sign, so the answer
      depends entirely on which product is picked.

  (b) WHAT THE MODEL DOES. The same points with each product's fitted offset
      b[p] subtracted. Removing a constant per product cannot change any
      product's slope, but it puts them all on one vertical scale, and what is
      left is one series with a credible band. This is the step that a single
      line fit has no way to perform.

  (c) WHO GETS LISTENED TO. Each product's fitted noise scale s[p], estimated
      from how internally consistent its own series is, against the slope that
      product gives when fitted alone. A product with a large s[p] is discounted
      automatically -- nothing is supplied by hand.

  (d) THE ANSWER. Posterior of the trend from the joint model, with each
      single-product slope marked on the same axis. The joint estimate is not
      their average; it is where the data land once each product is weighted by
      its own demonstrated steadiness.

USAGE
    python 04_state_space_explainer.py --all            # 16 figures
    python 04_state_space_explainer.py --national
    python 04_state_space_explainer.py --zone Saskatchewan --products AAFC ESRI
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(HERE, "figs")

# Reuse the model itself rather than restating it, so the figure can never drift
# from the estimates it is illustrating.
_spec = importlib.util.spec_from_file_location(
    "ss", os.path.join(HERE, "03_state_space_trend.py"))
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)

# One colour per product, held fixed across all four panels so a product can be
# tracked from its raw series to its weight to its slope.
COLOUR = {
    "AAFC": "#1f5fa9", "ACI": "#c1440e", "NRCan": "#2e7d32",
    "Copernicus": "#7b3f9e", "ESRI": "#c79100",
}
MARKER = {"AAFC": "o", "ACI": "s", "NRCan": "^", "Copernicus": "D", "ESRI": "v"}

# Same two sets as 05_pair_trend_tables.py: the clean two-lineage pair, and the
# same pair with the second lineage member added under a shared error term.
# Keeping them in step means every table row has a figure behind it.
PRODUCT_SETS = [("AAFC", "ESRI"), ("AAFC", "NRCan", "ESRI")]


def ols_slopes(series, prods):
    out = {}
    for p in prods:
        s = series[series["Product"] == p].sort_values("Year")
        out[p] = np.polyfit(s["Year"], s["Mha"], 1)[0] if len(s) >= 3 else np.nan
    return out


def panel_a(ax, series, prods, slopes):
    for p in prods:
        s = series[series["Product"] == p].sort_values("Year")
        ax.plot(s["Year"], s["Mha"], MARKER[p], ms=4.5, color=COLOUR[p],
                label=f"{p}  ({slopes[p]:+.3f})", zorder=3)
        if len(s) >= 3:
            c = np.polyfit(s["Year"], s["Mha"], 1)
            xx = np.array([s["Year"].min(), s["Year"].max()])
            ax.plot(xx, np.polyval(c, xx), "-", lw=1.4, color=COLOUR[p], alpha=0.8)
    ax.set_title(f"(a) {len(prods)} products, {len(prods)} separate line fits",
                 loc="left", fontsize=9, fontweight="bold")
    ax.set_ylabel("cropland (Mha)")
    ax.legend(fontsize=6.5, title="OLS slope, Mha/yr", title_fontsize=6.5,
              loc="best", frameon=False, ncol=2)


def panel_b(ax, series, prods, years, post):
    off = post["offset"].mean(dim=("chain", "draw")).values
    A = post["A"].values.reshape(-1, len(years))
    lo, mid, hi = np.percentile(A, [3, 50, 97], axis=0)

    ax.fill_between(years, lo, hi, color="0.75", alpha=0.55, lw=0,
                    label="latent area, 94% CI", zorder=1)
    ax.plot(years, mid, "-", color="0.15", lw=1.8, label="latent area, median",
            zorder=4)
    for i, p in enumerate(prods):
        s = series[series["Product"] == p]
        ax.plot(s["Year"], s["Mha"] - off[i], MARKER[p], ms=4.5,
                color=COLOUR[p], alpha=0.85, zorder=3)
    ax.set_title("(b) same points, each product's offset removed", loc="left",
                 fontsize=9, fontweight="bold")
    ax.set_ylabel("cropland, offset removed (Mha)")
    ax.legend(fontsize=6.5, loc="best", frameon=False)


def panel_c(ax, prods, post, slopes):
    sp = post["sigma_product"].mean(dim=("chain", "draw")).values
    order = np.argsort(sp)
    names = [prods[i] for i in order]
    vals = sp[order]
    y = np.arange(len(names))

    ax.barh(y, vals, color=[COLOUR[n] for n in names], height=0.6, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("fitted noise $s_p$ (Mha) -- larger = less weight")
    for yi, n, v in zip(y, names, vals):
        ax.text(v + 0.02 * max(vals), yi, f"{v:.3f}   (alone: {slopes[n]:+.3f})",
                va="center", fontsize=6.5, color="0.25")
    ax.set_xlim(0, max(vals) * 1.55)
    ax.set_title("(c) each product's weight is estimated, not assumed",
                 loc="left", fontsize=9, fontweight="bold")


def panel_d(ax, post, slopes, span):
    beta = post["beta"].values.ravel()
    lo, hi = np.percentile(beta, [3, 97])

    ax.hist(beta, bins=60, color="0.55", edgecolor="none", density=True,
            label="joint posterior")
    ax.axvline(0.0, color="0.2", lw=1.0, ls=":")
    ax.axvspan(lo, hi, color="0.2", alpha=0.10, lw=0)
    ax.axvline(beta.mean(), color="0.1", lw=1.8)

    top = ax.get_ylim()[1]
    for p, sl in slopes.items():
        if np.isnan(sl):
            continue
        ax.plot([sl], [top * 0.94], MARKER[p], ms=5.5, color=COLOUR[p],
                clip_on=False)
        ax.text(sl, top * 0.87, p, ha="center", va="top", fontsize=6.2,
                color=COLOUR[p], rotation=90)
    ax.set_ylim(0, top * 1.02)
    ax.set_xlabel("trend (Mha/yr)")
    ax.set_ylabel("posterior density")
    ax.set_title(
        f"(d) joint {beta.mean():+.4f} Mha/yr, 94% CI [{lo:+.4f}, {hi:+.4f}]"
        f"  =  {beta.mean()*span:+.2f} Mha over {span} yr",
        loc="left", fontsize=9, fontweight="bold")


def slugify(products, zone, national):
    geo = ("canada" if national
           else re.sub(r"[^a-z0-9]+", "_", zone.lower()).strip("_"))
    return f"{geo}_{'_'.join(p.lower() for p in sorted(products))}"


def build_one(df, products, zone, national, draws, tune, quiet=False):
    """Fit one geography and write its four-panel figure. Returns the r-hat."""
    import arviz as az

    series, label = ss.build_series(df, zone, national)
    if series.empty or series["Product"].nunique() < 2:
        print(f"[skip] {zone or 'Canada'}: fewer than two products report here")
        return None

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            idata, prods, years = ss.fit(series, "linear", draws, tune)
    else:
        idata, prods, years = ss.fit(series, "linear", draws, tune)
        ss.report(idata, prods, years, label, "linear")

    post = idata.posterior
    slopes = ols_slopes(series, prods)
    rh = az.rhat(idata)
    worst = max(float(rh[v].max()) for v in rh.data_vars)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    panel_a(axes[0, 0], series, prods, slopes)
    panel_b(axes[0, 1], series, prods, years, post)
    panel_c(axes[1, 0], prods, post, slopes)
    panel_d(axes[1, 1], post, slopes, years.max() - years.min())
    for ax in axes.ravel():
        ax.grid(alpha=0.2, lw=0.5)
        ax.set_axisbelow(True)

    # r-hat on the face of the figure. These fits are run in batch and the
    # sampler's warnings are suppressed, so a figure that came from chains that
    # never converged must say so where it cannot be missed.
    flag = "" if worst < 1.01 else f"   [r-hat {worst:.3f} -- DID NOT CONVERGE]"
    fig.suptitle(f"Why the trend is estimated jointly -- {label}"
                 f"   |   {' + '.join(prods)}{flag}",
                 fontsize=11, fontweight="bold", x=0.01, ha="left",
                 color="black" if worst < 1.01 else "#b00020")
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    os.makedirs(FIGS_DIR, exist_ok=True)
    slug = slugify(prods, zone, national)
    for ext in ("png", "pdf"):
        out = os.path.join(FIGS_DIR, f"04_state_space_explainer_{slug}.{ext}")
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  {label:<28} {' + '.join(prods):<22} r-hat {worst:.3f}"
          f"{'' if worst < 1.01 else '  <-- CHECK'}   -> {slug}.png")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zone", default="Saskatchewan", choices=ss.ZONES)
    ap.add_argument("--national", action="store_true")
    ap.add_argument("--products", nargs="+", default=ss.DEFAULT_PRODUCTS,
                    choices=list(ss.PRODUCTS))
    ap.add_argument("--all", action="store_true",
                    help="Every geography x every product set in PRODUCT_SETS")
    # Matches 03_state_space_trend.py: the three-product fits carry the shared
    # lineage error term and do not reliably converge at 2000/2000.
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--tune", type=int, default=4000)
    a = ap.parse_args()

    if not a.all:
        df = ss.load(a.products)
        build_one(df, a.products, a.zone, a.national, a.draws, a.tune)
        return

    bad = []
    for products in PRODUCT_SETS:
        print(f"\n=== {' + '.join(products)} " + "=" * 40)
        df = ss.load(list(products))
        for zone, national in [(None, True)] + [(z, False) for z in ss.ZONES]:
            r = build_one(df, products, zone, national, a.draws, a.tune,
                          quiet=True)
            if r is not None and r >= 1.01:
                bad.append((products, zone or "Canada", r))

    print(f"\n{len(PRODUCT_SETS) * (len(ss.ZONES) + 1)} figures in {FIGS_DIR}")
    if bad:
        print("DID NOT CONVERGE -- do not use these figures:")
        for products, zone, r in bad:
            print(f"  {' + '.join(products)}  {zone}  r-hat {r:.3f}")
    else:
        print("all fits converged (r-hat < 1.01)")


if __name__ == "__main__":
    main()
