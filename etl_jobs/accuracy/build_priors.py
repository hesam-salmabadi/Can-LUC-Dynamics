"""Turn accuracy/published_accuracy.json into Dawid-Skene reliability priors.

WHY
---
label_reliability.py measures each source's confusion matrix directly against
the 40k in-situ points. That is the ground truth, but for classes/years the
in-situ sample is thin, a literature-derived prior lets Dawid-Skene start from
something better than a uniform guess. This module produces exactly that
prior, and nothing more -- it does not touch or override empirical
measurement.

GAP-FILLING POLICY (decided 2026-09-03, see published_accuracy.json's
"gap_filling_policy" key)
---------------------------------------------------------------------
A source only gets a prior for classes ITS OWN document actually measured.
Where a source's published number is a blend across several of our 8 classes
(ACI's "non-agriculture" scalar spans classes 2,3,4,5,6,8) or a class does not
exist in a source's legend at all (Copernicus has no class 1 or 7), no number
is invented -- that (source, class) pair is simply absent from the returned
prior, and callers must fall back to empirical measurement or a uniform prior
for it. Splitting one blended scalar across several classes would manufacture
precision the source never claimed.

WHAT THIS PRODUCES
-------------------
copernicus_prior(year) -> dict with a full P(source=j | truth=i) matrix,
    keyed by the 8-class ids it actually covers (all except 1 and 7).
    Built from the ONE published confusion matrix (2015), reused for label
    years 2015-2019 per published_accuracy.json's per_year_policy. Returns
    None outside that window -- no extrapolation.

aci_prior(year, province=None) -> dict with Beta-distribution parameters
    (alpha, beta) for classes {0, 1} ONLY (class 1 inherits class 0's
    prior -- see docstring on aci_prior for why). No entry for 2,3,4,5,6,8.
    Genuinely per-year: uses that year's own published number, not an
    average across years.

USAGE
-----
    python build_priors.py --source copernicus --year 2017
    python build_priors.py --source aci --year 2020 --province Saskatchewan
    python build_priors.py --all --out priors.json
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "published_accuracy.json")

CLASS_NAMES = {
    0: "Cropland", 1: "Managed grassland", 2: "Unmanaged grassland", 3: "Forest",
    4: "Water", 5: "Wetland", 6: "Urban", 7: "Artificial surface", 8: "Other",
}


def _load():
    with open(DATA_PATH) as f:
        return json.load(f)


def copernicus_prior(year: int, data: dict | None = None) -> dict | None:
    """P(source says j | truth is i) for the 8-class scheme, classes {0,2,3,4,5,6,8} only.

    The published matrix is for 2015; per published_accuracy.json's
    per_year_policy it is reused for label years 2015-2019 (Copernicus's own
    OA scalars show the error rate is stable across that window). Outside
    that window there is no basis to extrapolate -- returns None.

    Classes 1 (Managed grassland) and 7 (Artificial surface) are absent from
    the matrix because they are absent from Copernicus's legend, not because
    they are unmeasured. Callers must source a prior for those two classes
    elsewhere (another source, or a uniform/empirical prior).
    """
    data = data or _load()
    cop = data["sources"]["copernicus"]
    applies_to = cop["label_years_matrix_applies_to"]
    if year not in applies_to:
        return None
    agg = cop["aggregated_to_8class"]["north_america_2015"]
    classes = agg["classes"]
    M = agg["p_source_given_truth_rows_truth"]
    return {
        "source": "copernicus",
        "matrix_year": cop["matrix_year"],
        "label_year": year,
        "classes": classes,
        "class_names": [CLASS_NAMES[c] for c in classes],
        "p_source_given_truth": M,
        "classes_with_no_prior": agg["classes_absent_by_construction"],
    }


def aci_prior(year: int, province: str | None = None, data: dict | None = None,
              pseudo_n: int = 30) -> dict | None:
    """Beta(alpha, beta) prior for P(source correct | truth) on classes {0, 1} only.

    ACI publishes one "crop classes" overall-accuracy scalar per province per
    year -- no confusion matrix, so no per-class or per-wrong-class detail
    exists. That scalar becomes a Beta prior on class 0 (Cropland):

        alpha = pseudo_n * accuracy / 100
        beta  = pseudo_n * (1 - accuracy / 100)

    `pseudo_n` sets how much weight this literature prior carries against
    real observations (Beta(a, b) behaves like a+b pseudo-observations) --
    30 is a starting point, not a measured quantity; tune it once you know
    how many in-situ points actually land in each class.

    Class 1 (Managed grassland / forage) is INSIDE ACI's "crop classes"
    aggregate (code 122) with no separately published number, so it inherits
    class 0's Beta prior verbatim, tagged `inherited_from: 0` so callers can
    see it is not an independent measurement.

    Classes 2,3,4,5,6,8 get no prior here -- they fall under ACI's
    "non-agriculture" scalar, which blends 6 of our classes into one number.
    Per gap-filling policy, that blend is not split out; use
    label_reliability.py's empirical matrix for those classes instead.

    Returns None if the year isn't in the published table at all.
    """
    data = data or _load()
    aci = data["sources"]["aci"]
    by_year = aci["by_year"]
    yr = str(year)
    if yr not in by_year:
        return None
    crop = by_year[yr]["crop_classes"]
    if province and province in crop and crop[province].get("overall_accuracy_pct") is not None:
        acc = crop[province]["overall_accuracy_pct"]
        basis = province
    else:
        vals = [v["overall_accuracy_pct"] for v in crop.values()
                if v.get("overall_accuracy_pct") is not None]
        if not vals:
            return None
        acc = sum(vals) / len(vals)
        basis = "national_mean_of_published_provinces" if not province else (
            f"{province}_not_published_fallback_to_national_mean")
    alpha0 = pseudo_n * acc / 100
    beta0 = pseudo_n * (1 - acc / 100)
    return {
        "source": "aci",
        "label_year": year,
        "basis": basis,
        "accuracy_pct_used": round(acc, 2),
        "pseudo_n": pseudo_n,
        "classes": {
            0: {"alpha": round(alpha0, 3), "beta": round(beta0, 3), "inherited_from": None},
            1: {"alpha": round(alpha0, 3), "beta": round(beta0, 3), "inherited_from": 0},
        },
        "classes_with_no_prior": [2, 3, 4, 5, 6, 8],
    }


def unmeasured_prior(source: str, data: dict | None = None) -> dict:
    """Sources with nothing published at all: AAFC Land Use, NRCan, Esri."""
    data = data or _load()
    entry = data["sources"][source]
    return {
        "source": source,
        "status": entry["status"],
        "prior": None,
        "recommendation": "measure empirically via label_reliability.py",
        "candidate_sources": entry.get("candidate_sources", []),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=["copernicus", "aci", "aafc_land_use",
                                          "nrcan_land_cover", "esri"])
    ap.add_argument("--year", type=int)
    ap.add_argument("--province", default=None)
    ap.add_argument("--all", action="store_true", help="Dump every source's prior status")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = _load()
    if args.all:
        result = {
            "copernicus": {y: copernicus_prior(y, data) for y in range(2013, 2025)},
            "aci": {y: aci_prior(y, data=data) for y in range(2013, 2025)},
            "aafc_land_use": unmeasured_prior("aafc_land_use", data),
            "nrcan_land_cover": unmeasured_prior("nrcan_land_cover", data),
            "esri": unmeasured_prior("esri", data),
        }
    elif args.source == "copernicus":
        result = copernicus_prior(args.year, data)
    elif args.source == "aci":
        result = aci_prior(args.year, args.province, data)
    elif args.source in ("aafc_land_use", "nrcan_land_cover", "esri"):
        result = unmeasured_prior(args.source, data)
    else:
        raise SystemExit("Pass --source and --year, or --all")

    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
