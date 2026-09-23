"""Are the class lookup tables in 2_zarr_compilation actually correct?

Covers all three label sources: AAFC Land Use, NRCan Land Cover, AAFC ACI.

WHY THIS EXISTS
---------------
The AAFC table mapped codes 61/62/71, which AAFC does not publish and which
occur in no vintage of the rasters, while omitting 63-69 (grassland), 73-79
(wetland) and 85 (roads), which occur in quantity. Because the tables are built
with `np.full(256, 8)`, every omitted code silently became class 8 "Other". A
missed code and a deliberate Other are indistinguishable in the output, so
nothing failed, nothing warned, and roughly 6% of Canada's land pixels were
stored as grassland-labelled-Other for months.

THE CHECK THAT CATCHES IT
-------------------------
Read the real raster, list every pixel value that actually occurs with its
count, and show what the table does with each. A frequent code landing in
"Other" is the signature. This needs no legend and no network -- it is the
cheap check that should have been run first, and it is what found the bug.

The tables are loaded FROM 2_zarr_compilation, not copied into this file.
Copying is how the original drifted; a verifier with its own copy of the thing
it verifies proves nothing.

Usage:
    python sandbox/verify_label_codes.py --source aafc  --tile-id R014C019
    python sandbox/verify_label_codes.py --source nrcan --whole-raster
    python sandbox/verify_label_codes.py --source aci   --whole-raster --year 2020
    python sandbox/verify_label_codes.py --source all   --whole-raster
    python sandbox/verify_label_codes.py --official          # AAFC legend diff
"""
import argparse
import ast
import csv
import io
import os
import sys
import urllib.request

import numpy as np
import rasterio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from CONFIG import REFERENCE_RASTER, TARGET_RESOLUTION_M
from utils.grid import tile_window

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
PIPELINE_MODULE = os.path.join(
    REPO_ROOT, "etl_jobs", "2_zarr_compilation", "01_load_categorical_to_zarr.py"
)

AAFC_CSV_URL = ("https://agriculture.canada.ca/atlas/data_donnees/landuse/"
                "supportdocument_documentdesupport/"
                "aafc_landuse_classification_aac_classification_de_utilisation_des_terres.csv")

#: The shared class scheme, matching what 2_zarr_compilation actually\n#: emits. Class 6 (greenhouses) is reachable from ACI alone and is counted\n#: as Other in analysis -- see the TODO in 01_load_categorical_to_zarr.py.
CLASS_NAMES = {
    0: "Cropland",
    1: "Grassland",
    2: "Forest and shrubland",
    3: "Water",
    4: "Wetland",
    5: "Urban",
    6: "Greenhouses",
    7: "Other",
}

#: filename pattern, the vintages 2_zarr_compilation loads, and the resolution
#: the files exist at. ACI is 30m-only, which is not a detail: the 100m
#: reclassify path in 2_zarr_compilation looks for ACI under BASE_DIR (100m),
#: does not find it, and silently substitutes an all-nodata layer.
SOURCES = {
    "aafc": ("aafc_lulc_{year}.tif", [2000, 2005, 2010, 2015, 2020], (100, 30)),
    "nrcan": ("nrcan_lulc_{year}.tif", [2010, 2015, 2020], (100, 30)),
    "aci": ("aafc_aci_{year}.tif", list(range(2013, 2025)), (30,)),
}

BASE_DIRS = {res: os.path.dirname(p) for res, p in REFERENCE_RASTER.items()}


# ---------------------------------------------------------------------------
# Load the REAL tables out of 2_zarr_compilation
# ---------------------------------------------------------------------------
def load_reclassifiers() -> dict:
    """Exec only the pure-NumPy LUT code from the pipeline module.

    Importing that module outright would drag in xarray, rioxarray, numcodecs,
    dask and its parent CONFIG, and would run its argparse. We only need the
    reclassify functions, which are pure NumPy. An AST filter keeps exactly the
    function definitions and module-level constants and nothing else.

    Defining a function does not evaluate its body, so the xarray wrappers
    (reclassify_aafc etc.) can be defined harmlessly without xarray present.
    """
    if not os.path.exists(PIPELINE_MODULE):
        raise SystemExit(f"Cannot find the pipeline module at {PIPELINE_MODULE}")

    tree = ast.parse(open(PIPELINE_MODULE).read())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if "reclassify" in node.name or node.name.startswith("_build"):
                keep.append(node)
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names and all(n.isupper() or n.startswith("_") for n in names):
                keep.append(node)

    ns = {"np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), PIPELINE_MODULE, "exec"), ns)
    return ns


def lut_for(source: str) -> tuple:
    """Return (lut, explicit) for one source.

    `lut`      what the pipeline actually assigns to each code 0..255.
    `explicit` True where the table names the code, False where it merely fell
               through to the default.

    That second array is the whole point, and getting it right took two goes.
    The obvious test -- "is it different from 8?" -- cannot distinguish a code
    deliberately sent to Other from one nobody ever mapped, so it reported
    AAFC 91/92 and NRCan 13/16/19 as missing when all five are deliberate.
    Instead the table is built twice, once with the real default and once with
    a sentinel; codes that move between the two builds are the unmapped ones.
    """
    ns = load_reclassifiers()
    builder = ns.get(f"_build_{source}_lut")
    if builder is None:
        raise SystemExit(
            f"No _build_{source}_lut in {PIPELINE_MODULE}. Each reclassifier "
            f"needs a builder taking a `default` argument for this check to work."
        )
    sentinel = ns.get("UNMAPPED", np.int16(99))
    lut = np.asarray(builder())
    probe = np.asarray(builder(default=sentinel))
    return lut, probe != sentinel


# ---------------------------------------------------------------------------
# The audit
# ---------------------------------------------------------------------------
def resolve_raster(source: str, year: int | None, explicit: str | None) -> tuple:
    """Return (path, resolution) for one source-vintage.

    Resolution is returned because it decides which directory to look in AND
    which grid a --tile-id window is cut from. Reading a 30m raster with a 100m
    tile window silently returns the wrong 1020x1020 patch of the country.
    """
    pattern, years, resolutions = SOURCES[source]
    res = resolutions[0]
    if explicit:
        return explicit, res
    if year is None:
        year = years[-1]
    elif year not in years:
        print(f"[note] {source} vintage {year} is not one 2_zarr_compilation loads "
              f"({years})")
    return os.path.join(BASE_DIRS[res], pattern.format(year=year)), res


def audit(source: str, path: str, tile_id: str | None, decimate: int, res: int = None):
    """Print every code present and what the table does with it.

    Returns the share of land pixels carrying a code the table never mentions,
    or None if the raster could not be read -- "not audited" and "audited, all
    clean" must not look alike in the summary.
    """
    if not os.path.exists(path):
        print(f"[skip] {os.path.basename(path)} not found at {path}")
        return None

    lut, explicit = lut_for(source)

    res = res or TARGET_RESOLUTION_M
    with rasterio.open(path) as src:
        if tile_id:
            arr = src.read(1, window=tile_window(tile_id, res))
            where = f"tile {tile_id} @ {res}m"
        else:
            arr = src.read(1, out_shape=(src.height // decimate, src.width // decimate))
            where = f"whole raster, decimated 1:{decimate}"
        nodata = src.nodata

    print(f"\n=== {source.upper()}: {os.path.basename(path)} ({where}) ===\n")
    vals, counts = np.unique(arr, return_counts=True)
    total = int(counts.sum())
    valid_total = 0
    for v, n in zip(vals.tolist(), counts.tolist()):
        if not (nodata is not None and v == nodata) and v != -9999:
            valid_total += n
    valid_total = valid_total or total

    print(f"{'code':>8}{'pixels':>14}{'of land':>9}   mapped to")
    unknown = 0
    for v, n in sorted(zip(vals.tolist(), counts.tolist()), key=lambda kv: -kv[1]):
        if (nodata is not None and v == nodata) or v == -9999:
            print(f"{v:>8}{n:>14,}{'':>9}   (nodata)")
            continue
        share = n / valid_total
        if not (0 <= v <= 255):
            print(f"{v:>8}{n:>14,}{share:>8.2%}   (outside 0-255)")
            continue
        cls = int(lut[v])
        label = "(nodata -- excluded)" if cls == -9999 else CLASS_NAMES.get(cls, f"class {cls}")
        flag = ""
        if not explicit[v]:
            flag = "   <-- NOT IN TABLE (defaulted)"
            unknown += n
        print(f"{v:>8}{n:>14,}{share:>8.2%}   {label}{flag}")

    frac = unknown / valid_total
    print()
    if frac > 0.01:
        print(f"[FAIL] {frac:.1%} of land pixels carry codes the table never mentions.")
        print("       They are being stored as 'Other'. Map them explicitly.")
    elif unknown:
        print(f"[warn] {frac:.2%} of land pixels use codes not in the table.")
    else:
        print("[ok] every code present in this raster is explicitly mapped.")
    return frac


# ---------------------------------------------------------------------------
# AAFC official legend diff
# ---------------------------------------------------------------------------
def official(csv_path: str | None = None):
    print(f"\n=== AAFC official legend ===")
    if csv_path:
        raw = open(csv_path, encoding="utf-8-sig", errors="replace").read()
    else:
        print(AAFC_CSV_URL)
        try:
            with urllib.request.urlopen(AAFC_CSV_URL, timeout=60) as r:
                raw = r.read().decode("utf-8-sig", errors="replace")
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"Could not fetch the legend: {type(exc).__name__}: {exc}\n"
                "Download it in a browser and re-run with --csv <path>."
            )

    rows = list(csv.reader(io.StringIO(raw)))
    if not rows:
        raise SystemExit("Legend CSV appears to be empty")
    header = rows[0]

    def col_idx(cands):
        for i, h in enumerate(header):
            if any(c in h.lower() for c in cands):
                return i
        return None

    ic, il = col_idx(["code", "value", "gridcode"]), col_idx(["landuse class", "class"])
    if ic is None or il is None:
        print("Could not identify code/label columns. Raw header:", header)
        return

    official_map = {}
    for r in rows[1:]:
        if len(r) <= max(ic, il):
            continue
        try:
            official_map[int(str(r[ic]).strip())] = r[il].strip()
        except ValueError:
            continue

    lut, explicit = lut_for("aafc")

    print(f"\n{'code':>6}  {'AAFC official label':<46}{'our class'}")
    print("-" * 86)
    missing = []
    for code in sorted(official_map):
        ours = CLASS_NAMES.get(int(lut[code]), "?") if 0 <= code <= 255 else "?"
        flag = ""
        if 0 <= code <= 255 and not explicit[code]:
            flag = "   <-- NOT IN TABLE"
            missing.append(code)
        print(f"{code:>6}  {official_map[code][:46]:<46}{ours}{flag}")

    ghosts = sorted(c for c in range(256) if explicit[c] and c not in official_map)
    print()
    if missing:
        print(f"[FAIL] published codes absent from our table: {missing}")
    else:
        print("[ok] every published AAFC code is explicitly mapped")
    if ghosts:
        print(f"[warn] our table maps codes AAFC does not publish: {ghosts}")
        print("       Harmless (they never occur) but they signal the table was")
        print("       written against a different code list -- worth explaining.")
    else:
        print("[ok] our table maps no codes outside the published legend")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check the class lookup tables")
    ap.add_argument("--source", default="aafc", choices=["aafc", "nrcan", "aci", "all"])
    ap.add_argument("--year", type=int, default=None, help="Which vintage (default: latest)")
    ap.add_argument("--tile-id", default=None, help="Audit one tile (fast)")
    ap.add_argument("--whole-raster", action="store_true")
    ap.add_argument("--decimate", type=int, default=20)
    ap.add_argument("--raster", default=None, help="Audit this exact file")
    ap.add_argument("--all-vintages", action="store_true",
                    help="Audit every vintage of the chosen source. Codes can be "
                         "retired between vintages, and a retired code fails silently.")
    ap.add_argument("--official", action="store_true", help="Diff AAFC's published legend")
    ap.add_argument("--csv", default=None, help="Use a locally downloaded legend CSV")
    args = ap.parse_args()

    sources = ["aafc", "nrcan", "aci"] if args.source == "all" else [args.source]
    worst = {}

    if args.tile_id or args.whole_raster or args.raster or args.all_vintages:
        for src_name in sources:
            years = SOURCES[src_name][1] if args.all_vintages else [args.year]
            for yr in years:
                path, res = resolve_raster(src_name, yr, args.raster)
                frac = audit(src_name, path, args.tile_id, args.decimate, res)
                if frac is None:
                    worst.setdefault(src_name, None)
                else:
                    prev = worst.get(src_name)
                    worst[src_name] = frac if prev is None else max(prev, frac)

        if len(worst) > 1:
            print("\n" + "=" * 60)
            print("SUMMARY -- share of land pixels on codes not in the table")
            for s, f in worst.items():
                if f is None:
                    print(f"  {s:<8}{'--':>8}   NOT AUDITED (no raster found)")
                else:
                    print(f"  {s:<8}{f:>8.2%}   {'FAIL' if f > 0.01 else 'ok'}")
            if any(f is None for f in worst.values()):
                print("\n  A source with no raster is UNVERIFIED, not clean.")
                print("  Point --raster at the real files before trusting it.")

    if args.csv or args.official:
        official(args.csv)

    if not any((args.tile_id, args.whole_raster, args.raster,
                args.all_vintages, args.official, args.csv)):
        ap.error("Give --tile-id, --whole-raster, --raster, --all-vintages, "
                 "--official or --csv")
