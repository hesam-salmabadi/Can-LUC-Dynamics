"""Draw a stratified random sample of pixels for visual interpretation.

WHY THIS EXISTS
---------------
Two separate jobs need ground truth and neither can start without it:

  1. Measuring how reliable each label source is, per class -- the input to any
     principled label fusion. In-situ field points cover agriculture well and
     forest, wetland and urban not at all.

  2. Estimating AREA. Counting pixels in a map is a biased estimate of area,
     and the bias does not shrink as accuracy improves -- it depends on the
     asymmetry between omission and commission. For rare classes and for change
     the bias can be large. A design-based estimate needs a PROBABILITY sample,
     which field sites almost never are: they are chosen for access, or because
     they are representative farms, not by a random mechanism.

This draws that probability sample. Every point carries its inclusion
probability, which is what makes design-based estimation possible later --
without it, an interpreted sample is just a pile of opinions.

STRATIFICATION
--------------
Simple random sampling wastes effort: urban is ~1% of Canada, so 500 random
points give ~5 urban ones, and the confidence interval on urban area would be
useless. Stratifying by an existing map's classes and over-sampling the rare
ones fixes that. The map is allowed to be wrong -- it is only used to decide
where to look, and the inclusion probabilities correct for the uneven effort.

Usage:
    python draw_reference_sample.py --n 500 --out reference_sample.csv
    python draw_reference_sample.py --source aci --year 2020 --n 800 --kml
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox"))

from CONFIG import REFERENCE_RASTER, TARGET_CRS
from verify_label_codes import CLASS_NAMES, lut_for

BASE = {res: os.path.dirname(p) for res, p in REFERENCE_RASTER.items()}
SOURCES = {
    "nrcan": ("nrcan_lulc_{year}.tif", [2010, 2015, 2020], (100, 30)),
    "aci":   ("aafc_aci_{year}.tif",   list(range(2013, 2025)), (30,)),
    "aafc":  ("aafc_lulc_{year}.tif",  [2000, 2005, 2010, 2015, 2020], (100, 30)),
}


def load_map(source: str, year: int, decimate: int):
    pattern, years, resolutions = SOURCES[source]
    if year not in years:
        raise SystemExit(f"{source} has no {year}. Available: {years}")
    res = min(resolutions)
    path = os.path.join(BASE[res], pattern.format(year=year))
    if not os.path.exists(path):
        raise SystemExit(f"Not found: {path}")

    lut, _ = lut_for(source)
    with rasterio.open(path) as src:
        h, w = src.height // decimate, src.width // decimate
        arr = src.read(1, out_shape=(h, w))
        nodata = src.nodata
        t = src.transform
    # transform of the decimated grid
    step_x, step_y = t.a * decimate, t.e * decimate
    x0, y0 = t.c, t.f

    valid = np.ones(arr.shape, dtype=bool)
    if nodata is not None:
        valid &= arr != nodata
    valid &= arr != -9999
    cls = lut[np.clip(arr, 0, 255).astype(np.uint8)].astype(np.int16)
    cls[~valid] = -1
    return cls, (x0, y0, step_x, step_y), path


def allocate(counts: dict, n_total: int, min_per: int, scheme: str) -> dict:
    """How many points per stratum.

    Proportional allocation follows the landscape, which starves rare classes.
    'balanced' splits evenly, which over-samples them relative to their area --
    good for reliability estimation, and harmless for area estimation because
    the inclusion probabilities carry the correction.
    """
    strata = [c for c, n in counts.items() if n > 0]
    if scheme == "balanced":
        per = {c: n_total // len(strata) for c in strata}
    else:
        total = sum(counts[c] for c in strata)
        per = {c: int(round(n_total * counts[c] / total)) for c in strata}
    for c in strata:
        per[c] = max(min_per, min(per[c], counts[c]))
    return per


def main(args):
    cls, (x0, y0, sx, sy), path = load_map(args.source, args.year, args.decimate)
    rng = np.random.default_rng(args.seed)

    vals, cnts = np.unique(cls[cls >= 0], return_counts=True)
    counts = dict(zip(vals.tolist(), cnts.tolist()))
    per = allocate(counts, args.n, args.min_per, args.scheme)

    print(f"stratifying on {os.path.basename(path)}  "
          f"(decimated 1:{args.decimate}, so 1 sampled cell = "
          f"{abs(sx):.0f} m)\n")
    print(f"{'stratum':<22}{'map pixels':>13}{'share':>8}{'sampled':>9}{'incl prob':>12}")

    rows = []
    for c in sorted(per):
        idx = np.flatnonzero(cls.ravel() == c)
        take = min(per[c], len(idx))
        pick = rng.choice(idx, size=take, replace=False)
        prob = take / len(idx)
        share = len(idx) / sum(counts.values())
        print(f"{CLASS_NAMES.get(c, c):<22}{len(idx):>13,}{share:>7.2%}"
              f"{take:>9}{prob:>12.2e}")
        r, cc = np.unravel_index(pick, cls.shape)
        for k in range(take):
            rows.append({
                "point_id": f"{CLASS_NAMES.get(c, c)[:4].lower()}_{k:04d}",
                "_x": x0 + (cc[k] + 0.5) * sx,
                "_y": y0 + (r[k] + 0.5) * sy,
                "stratum": CLASS_NAMES.get(c, c),
                "stratum_pixels": len(idx),
                "n_sampled": take,
                "inclusion_prob": prob,
            })

    df = pd.DataFrame(rows)
    from pyproj import Transformer
    tf = Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)
    df["lon"], df["lat"] = tf.transform(df._x.to_numpy(), df._y.to_numpy())
    df = df.drop(columns=["_x", "_y"])

    # Columns for you to fill in during interpretation.
    df["interpreted_class"] = ""
    df["interpreted_year"] = args.year
    df["confidence"] = ""
    df["notes"] = ""

    df = df[["point_id", "lon", "lat", "stratum", "stratum_pixels", "n_sampled",
             "inclusion_prob", "interpreted_class", "interpreted_year",
             "confidence", "notes"]]
    df.to_csv(args.out, index=False)
    print(f"\nWrote {len(df):,} points to {args.out}")

    if args.kml:
        kml = args.out.rsplit(".", 1)[0] + ".kml"
        with open(kml, "w") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n')
            for _, r in df.iterrows():
                f.write(f'<Placemark><name>{r.point_id}</name>'
                        f'<description>map says: {r.stratum}</description>'
                        f'<Point><coordinates>{r.lon:.6f},{r.lat:.6f},0'
                        f'</coordinates></Point></Placemark>\n')
            f.write("</Document></kml>\n")
        print(f"Wrote {kml} -- open in Google Earth and step through the points")

    print("\nHOW TO INTERPRET")
    print("  Fill in 'interpreted_class' for every point, using high-resolution")
    print("  imagery for the year in question. Google Earth's historical imagery")
    print("  slider is the usual tool.")
    print("  Record 'confidence' as high/low. Do NOT look at the 'stratum'")
    print("  column while deciding -- knowing what the map said biases you")
    print("  toward agreeing with it, which is exactly the error being measured.")
    print("\n  Keep inclusion_prob. Without it the sample cannot support a")
    print("  design-based area estimate, and the interpretation effort is wasted.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Draw a stratified probability sample for interpretation")
    ap.add_argument("--source", default="nrcan", choices=list(SOURCES))
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--n", type=int, default=500, help="Total points")
    ap.add_argument("--min-per", type=int, default=40,
                    help="Minimum per stratum, so rare classes are usable")
    ap.add_argument("--scheme", default="balanced", choices=["balanced", "proportional"])
    ap.add_argument("--decimate", type=int, default=4,
                    help="Read the map at 1:N to keep it in memory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kml", action="store_true", help="Also write a Google Earth file")
    ap.add_argument("--out", default="reference_sample.csv")
    main(ap.parse_args())
