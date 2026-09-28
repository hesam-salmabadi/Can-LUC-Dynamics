"""How accurate is each label source, per class? Measure it against ground truth.

WHY
---
The plan is to fuse several label sources into soft labels. The naive way is a
majority vote, which assumes the sources make independent errors. They do not:
NRCan and ACI are both derived from satellite spectra by broadly similar means,
so they agree on easy pixels and are wrong together on hard ones. "All sources
agree" therefore selects EASY pixels, not CORRECT ones, and the model never
learns the boundaries where it will actually be used.

The fix is to weight each source by its MEASURED per-class reliability rather
than by agreement. With 40k in-situ points you can observe those numbers
directly instead of estimating them, which is a much stronger position than most
weak-supervision work is in.

WHAT IT PRODUCES
----------------
For each source, a confusion matrix M[i][j] = P(source says j | truth is i),
plus per-class producer's and user's accuracy. That matrix is exactly what a
Dawid-Skene label model needs:

    P(true = i | votes)  proportional to  prior(i) * PROD_s M_s[i][vote_s]

It also reports pairwise agreement between sources. If two sources agree ~95% of
the time they are one opinion wearing two hats, and treating them as independent
votes double-counts the same evidence.

It reads the SOURCE RASTERS directly and applies the corrected class table in
memory, so it does not depend on the label cubes having been rebuilt.

USAGE
-----
    # 1. see what class names your file uses
    python label_reliability.py --points insitu.csv --list-classes

    # 2. write a mapping file (see --list-classes output), then
    python label_reliability.py --points insitu.csv --class-map classmap.csv \
        --out reliability.csv

INPUT
-----
CSV with longitude, latitude, a class column, and a year column.
classmap.csv maps your class names to the 8-class scheme:

    your_class,target
    Spring wheat,Cropland
    Tame pasture,Managed grassland
    Native prairie,Unmanaged grassland
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox"))

from CONFIG import REFERENCE_RASTER, TARGET_CRS
from utils.grid import get_master_grid
from verify_label_codes import CLASS_NAMES, lut_for

BASE = {res: os.path.dirname(p) for res, p in REFERENCE_RASTER.items()}

#: filename pattern, vintages, and the resolutions each source EXISTS at.
#: NRCan and AAFC were harmonised to both grids; ACI only to 30 m. Comparing two
#: sources requires reading them at the SAME resolution -- see agreement_only().
SOURCES = {
    "nrcan": ("nrcan_lulc_{year}.tif", [2010, 2015, 2020], (100, 30)),
    "aci":   ("aafc_aci_{year}.tif",   list(range(2013, 2025)), (30,)),
    "aafc":  ("aafc_lulc_{year}.tif",  [2000, 2005, 2010, 2015, 2020], (100, 30)),
}


def common_resolution(sources) -> int:
    """A resolution every requested source is available at.

    Without this the comparison silently reads a 100 m map and a 30 m map,
    crops them to a common array SHAPE, and compares different parts of the
    country. Same shape is not the same ground.
    """
    avail = [set(SOURCES[s][2]) for s in sources]
    shared = set.intersection(*avail) if avail else set()
    if not shared:
        raise SystemExit(
            f"No shared resolution among {list(sources)}: "
            + ", ".join(f"{s}={SOURCES[s][2]}" for s in sources)
        )
    return min(shared)          # 30 m where possible: finer, and ACI only has it

LON_NAMES = ("lon", "long", "longitude", "x")
LAT_NAMES = ("lat", "latitude", "y")
YEAR_NAMES = ("year", "yr", "survey_year", "date_year")


def find_col(df, cands, what):
    lower = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in lower:
            return lower[c]
    raise SystemExit(f"Could not find a {what} column among {cands} "
                     f"in {list(df.columns)}. Pass it explicitly.")


def sample_source(source: str, year: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The 8-class value of `source` in `year` at each (x, y) in Albers metres.

    Returns -1 where the file is missing, the point is outside, or the pixel is
    nodata. Uses rasterio's `sample`, which reads only the blocks it needs.
    """
    pattern, years, resolutions = SOURCES[source]
    if year not in years:
        return np.full(len(xs), -1, dtype=np.int16)
    # Point sampling works on any grid, so use the finest available.
    path = os.path.join(BASE[min(resolutions)], pattern.format(year=year))
    if not os.path.exists(path):
        return np.full(len(xs), -1, dtype=np.int16)

    lut, _ = lut_for(source)
    out = np.full(len(xs), -1, dtype=np.int16)
    with rasterio.open(path) as src:
        nodata = src.nodata
        for k, v in enumerate(src.sample(zip(xs.tolist(), ys.tolist()), indexes=1)):
            raw = int(v[0])
            if raw == -9999 or (nodata is not None and raw == nodata):
                continue
            if 0 <= raw <= 255:
                cls = int(lut[raw])
                out[k] = cls if cls != -9999 else -1
    return out


def confusion(truth: np.ndarray, pred: np.ndarray, classes: list) -> pd.DataFrame:
    idx = {c: i for i, c in enumerate(classes)}
    M = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for t, p in zip(truth, pred):
        if t in idx and p in idx:
            M[idx[t], idx[p]] += 1
    return pd.DataFrame(M, index=[CLASS_NAMES[c] for c in classes],
                        columns=[CLASS_NAMES[c] for c in classes])


def report(name: str, M: pd.DataFrame):
    tot = M.values.sum()
    if tot == 0:
        print(f"\n=== {name}: no overlapping points ===")
        return None
    print(f"\n{'=' * 70}\n{name}   ({tot:,} matched points)\n{'=' * 70}")
    print("\nrows = ground truth, columns = what the source said\n")
    print(M.to_string())

    print(f"\n{'class':<22}{'n':>8}{'producer acc':>14}{'user acc':>11}")
    rows = []
    for c in M.index:
        n = M.loc[c].sum()
        prod = M.loc[c, c] / n if n else np.nan          # of true c, how much found
        col = M[c].sum()
        user = M.loc[c, c] / col if col else np.nan      # of predicted c, how much right
        rows.append({"class": c, "n": int(n), "producers": prod, "users": user})
        print(f"{c:<22}{int(n):>8}{prod:>13.1%}{user:>11.1%}"
              if n else f"{c:<22}{0:>8}{'-':>14}{'-':>11}")
    overall = np.trace(M.values) / tot
    print(f"\noverall agreement with ground truth: {overall:.1%}")
    print("\n  producer's accuracy low  -> this source MISSES that class")
    print("  user's accuracy low      -> this source OVER-CALLS that class")
    return pd.DataFrame(rows).assign(source=name)


def agreement_only(sources, year, decimate):
    """Compare sources against EACH OTHER, with no ground truth.

    Runnable before any field data exists, and it answers the question that
    decides whether fusion is worth building: are these independent opinions?
    Two sources agreeing 95% of the time carry one source's worth of
    information, and a majority vote over them is theatre.

    It cannot say which one is RIGHT. Only ground truth does that.
    """
    res = common_resolution(sources)
    print(f"reading every source at {res} m so the arrays describe the same ground\n")

    maps = {}
    for s in sources:
        pattern, years, _ = SOURCES[s]
        use = year if year in years else min(years, key=lambda a: abs(a - year))
        path = os.path.join(BASE[res], pattern.format(year=use))
        if not os.path.exists(path):
            print(f"[skip] {s}: {path} not found")
            continue
        lut, _ = lut_for(s)
        with rasterio.open(path) as src:
            arr = src.read(1, out_shape=(src.height // decimate, src.width // decimate))
            nodata, transform = src.nodata, src.transform
        cls = lut[np.clip(arr, 0, 255).astype(np.uint8)].astype(np.int16)
        bad = (arr == -9999)
        if nodata is not None:
            bad |= arr == nodata
        cls[bad] = -1
        maps[s] = (cls, use, transform)
        print(f"  {s}: {path}")
        print(f"      {use} @ {res}m, shape {cls.shape}, "
              f"origin ({transform.c:,.1f}, {transform.f:,.1f})")

    names = list(maps)
    if len(names) < 2:
        raise SystemExit("Need at least two available sources to compare.")

    # Everything is on the master grid at one resolution, so identical shapes and
    # identical origins are REQUIRED. Cropping mismatched arrays to a common
    # shape compares different parts of the country and looks like a plausible
    # disagreement -- fail instead.
    ref_shape = maps[names[0]][0].shape
    ref_t = maps[names[0]][2]
    for n in names[1:]:
        if maps[n][0].shape != ref_shape:
            raise SystemExit(
                f"Shape mismatch: '{names[0]}' is {ref_shape}, '{n}' is "
                f"{maps[n][0].shape}, both read at {res} m. These are not the "
                f"same grid; comparing them cell by cell is meaningless."
            )
        t = maps[n][2]
        if abs(t.c - ref_t.c) > 1e-6 or abs(t.f - ref_t.f) > 1e-6:
            raise SystemExit(
                f"Origin mismatch: '{names[0]}' starts at ({ref_t.c}, {ref_t.f}), "
                f"'{n}' at ({t.c}, {t.f}). Same shape, different ground."
            )
    print(f"\n[ok] all sources share shape {ref_shape} and origin "
          f"({ref_t.c:,.1f}, {ref_t.f:,.1f}) -- cell (i,j) is the same ground")
    maps = {n: (maps[n][0], maps[n][1]) for n in names}

    print(f"\n{'=' * 70}\nSOURCE vs SOURCE AGREEMENT (no ground truth)\n{'=' * 70}")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, (_, ya) = maps[names[i]][0], maps[names[i]]
            b, (_, yb) = maps[names[j]][0], maps[names[j]]
            both = (a >= 0) & (b >= 0)
            n = int(both.sum())
            if not n:
                continue
            agr = float((a[both] == b[both]).mean())
            print(f"\n{names[i]} ({ya}) vs {names[j]} ({yb}): "
                  f"{agr:.1%} agreement over {n:,} cells")
            classes = sorted(set(np.unique(a[both]).tolist())
                             | set(np.unique(b[both]).tolist()))
            M = confusion(a[both], b[both], classes)
            print(f"\nrows = {names[i]}, columns = {names[j]}\n")
            print(M.to_string())

            # A class one source cannot emit is guaranteed to "disagree", which
            # is a scheme mismatch rather than an error. NRCan has no managed
            # grassland and no artificial surface; counting those against it
            # understates real agreement.
            emit_a = {int(v) for v in np.unique(a[both])}
            emit_b = {int(v) for v in np.unique(b[both])}
            unreachable = {}
            for c in classes:
                miss = [n for n, e in ((names[i], emit_a), (names[j], emit_b))
                        if c not in e]
                if miss:
                    unreachable[c] = miss
            if unreachable:
                print("\nCLASSES ONE SOURCE CANNOT PRODUCE (scheme mismatch, not error):")
                for c, miss in unreachable.items():
                    n_other = int(M.loc[:, CLASS_NAMES[c]].sum()
                                  + M.loc[CLASS_NAMES[c], :].sum()
                                  - M.loc[CLASS_NAMES[c], CLASS_NAMES[c]])
                    print(f"   {CLASS_NAMES[c]:<22} absent from {', '.join(miss)}"
                          f"   ({n_other:,} cells forced to disagree)")

                keep = [c for c in classes if c not in unreachable]
                kmask = np.isin(a[both], keep) & np.isin(b[both], keep)
                if kmask.any():
                    restricted = float((a[both][kmask] == b[both][kmask]).mean())
                    print(f"\n   agreement over MUTUALLY REACHABLE classes only: "
                          f"{restricted:.1%}  ({int(kmask.sum()):,} cells)")
                    print(f"   versus {agr:.1%} raw. The gap is scheme, not disagreement.")

            print(f"\n{'class':<22}{'per-class agreement':>21}")
            for c in M.index:
                tot = M.loc[c].sum()
                print(f"{c:<22}{M.loc[c, c] / tot if tot else float('nan'):>20.1%}"
                      if tot else f"{c:<22}{'-':>21}")

    print("\n\nHOW TO READ IT")
    print("  >90% overall  -> nearly one opinion; fusing adds little")
    print("  60-85%        -> genuinely different information; fusion is worth it")
    print("  a class where they disagree badly is where your model will struggle,")
    print("  and where interpreted reference points are most valuable")


def main(args):
    if args.agreement_only:
        agreement_only(args.sources, args.year, args.decimate)
        return

    df = pd.read_csv(args.points)
    lon_c = args.lon_col or find_col(df, LON_NAMES, "longitude")
    lat_c = args.lat_col or find_col(df, LAT_NAMES, "latitude")
    cls_c = args.class_col
    year_c = args.year_col or find_col(df, YEAR_NAMES, "year")

    if cls_c is None:
        cands = [c for c in df.columns
                 if c.lower() not in {lon_c.lower(), lat_c.lower(), year_c.lower()}
                 and df[c].dtype == object]
        if len(cands) == 1:
            cls_c = cands[0]
        else:
            raise SystemExit(f"Which column holds the class? Candidates: {cands}. "
                             f"Pass --class-col.")

    if args.list_classes:
        print(f"class column: '{cls_c}'\n")
        vc = df[cls_c].value_counts()
        print(f"{'your class':<40}{'points':>9}")
        for k, v in vc.items():
            print(f"{str(k):<40}{v:>9,}")
        print(f"\nyears present: {sorted(df[year_c].dropna().unique().tolist())}")
        print("\nNow write a mapping CSV with columns  your_class,target")
        print("valid targets:", ", ".join(sorted(set(CLASS_NAMES.values()))))
        return

    if not args.class_map:
        raise SystemExit("--class-map is required (use --list-classes first)")

    cmap = pd.read_csv(args.class_map)
    name_to_id = {v: k for k, v in CLASS_NAMES.items()}
    unknown = set(cmap["target"]) - set(name_to_id)
    if unknown:
        raise SystemExit(f"Unknown targets in the class map: {sorted(unknown)}\n"
                         f"Valid: {sorted(name_to_id)}")
    lookup = dict(zip(cmap["your_class"], cmap["target"].map(name_to_id)))

    df["_truth"] = df[cls_c].map(lookup)
    unmapped = df[df._truth.isna()][cls_c].value_counts()
    if len(unmapped):
        print(f"[warn] {int(unmapped.sum()):,} points have classes not in the map "
              f"and are dropped: {list(unmapped.index)[:8]}")
    df = df[df._truth.notna()].copy()
    df["_truth"] = df._truth.astype(int)
    df["_year"] = df[year_c].astype(int)

    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    df["_x"], df["_y"] = tf.transform(df[lon_c].to_numpy(), df[lat_c].to_numpy())

    print(f"{len(df):,} usable points, years "
          f"{df._year.min()}-{df._year.max()}\n")

    sources = args.sources
    votes = {}
    for s in sources:
        col = np.full(len(df), -1, dtype=np.int16)
        for yr in sorted(df._year.unique()):
            m = (df._year == yr).to_numpy()
            src_years = SOURCES[s][1]
            use = yr if yr in src_years else (
                min(src_years, key=lambda a: abs(a - yr))
                if args.nearest_year else None)
            if use is None:
                continue
            if use != yr and abs(use - yr) > args.max_year_gap:
                continue
            col[m] = sample_source(s, use, df._x.to_numpy()[m], df._y.to_numpy()[m])
            print(f"  {s} {use} sampled for {int(m.sum()):,} points from {yr}"
                  + ("" if use == yr else f"  (nearest vintage, {abs(use-yr)}y gap)"))
        votes[s] = col

    classes = sorted(set(df._truth.tolist()))
    summaries = []
    for s in sources:
        ok = votes[s] >= 0
        if not ok.any():
            print(f"\n=== {s}: no points matched ===")
            continue
        M = confusion(df._truth.to_numpy()[ok], votes[s][ok], classes)
        r = report(f"{s.upper()} vs ground truth", M)
        if r is not None:
            summaries.append(r)

    # --- do the sources actually disagree? ---
    print(f"\n{'=' * 70}\nPAIRWISE AGREEMENT BETWEEN SOURCES\n{'=' * 70}")
    print("Two sources agreeing ~95% of the time are one opinion, not two.")
    print("Treating them as independent votes double-counts the same evidence.\n")
    print(f"{'pair':<28}{'compared':>10}{'agree':>9}")
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            a, b = votes[sources[i]], votes[sources[j]]
            both = (a >= 0) & (b >= 0)
            if both.sum() == 0:
                continue
            agr = (a[both] == b[both]).mean()
            print(f"{sources[i]+' vs '+sources[j]:<28}{int(both.sum()):>10,}{agr:>9.1%}")

    if summaries and args.out:
        pd.concat(summaries).to_csv(args.out, index=False)
        print(f"\nWrote per-class reliabilities to {args.out}")
        print("Feed these into the label fusion as M_s[i][j].")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Measure each label source against ground truth")
    ap.add_argument("--points", default=None, help="CSV of in-situ observations")
    ap.add_argument("--agreement-only", action="store_true",
                    help="Compare the sources against EACH OTHER, no ground truth "
                         "needed. Run this first: it says whether fusion is worth it.")
    ap.add_argument("--year", type=int, default=2020, help="Year for --agreement-only")
    ap.add_argument("--decimate", type=int, default=8, help="Read maps at 1:N")
    ap.add_argument("--class-map", default=None, help="CSV: your_class,target")
    ap.add_argument("--list-classes", action="store_true",
                    help="Print the class values in your file and exit")
    ap.add_argument("--sources", nargs="+", default=["nrcan", "aci"],
                    choices=list(SOURCES))
    ap.add_argument("--lon-col", default=None)
    ap.add_argument("--lat-col", default=None)
    ap.add_argument("--class-col", default=None)
    ap.add_argument("--year-col", default=None)
    ap.add_argument("--nearest-year", action="store_true", default=True,
                    help="Use the nearest vintage when the exact year is absent")
    ap.add_argument("--max-year-gap", type=int, default=2,
                    help="Refuse a vintage further than this from the observation year")
    ap.add_argument("--out", default="label_reliability.csv")
    a = ap.parse_args()
    if not a.agreement_only and not a.points:
        ap.error("--points is required unless you pass --agreement-only")
    main(a)
