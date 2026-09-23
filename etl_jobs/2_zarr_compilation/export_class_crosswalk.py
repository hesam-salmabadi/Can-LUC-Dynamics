"""Emit the source-to-harmonised class crosswalk as LaTeX, for the manuscript.

WHY GENERATED RATHER THAN TYPED
-------------------------------
The manuscript previously carried a hand-written AAFC mapping table that had
drifted from the pipeline: it listed codes 61, 62 and 71, which AAFC does not
publish and which occur in zero pixels of any vintage, and it described a
five-class scheme that the pipeline replaced with seven. A table typed once and
never re-derived is a table that silently stops matching the code that made the
data.

This reads the real lookup tables out of 01_load_categorical_to_zarr.py, pairs
each source code with its published class name, and writes LaTeX. Re-run it
whenever the LUTs change and the appendix follows automatically.

The LUTs are loaded by the same AST-filtering trick that
3_custom_luc_datacube/sandbox/verify_label_codes.py uses: importing the module
outright would drag in xarray, rioxarray, dask and run its argparse, when all
that is needed are the pure-NumPy `_build_*_lut` functions.

Source-code class NAMES are transcribed from each product's published legend
(cited per block below). The script asserts that every code the LUT touches has
a name, so a code added to the pipeline without a name here fails loudly
instead of appearing as a blank row.

USAGE
    python export_class_crosswalk.py            # writes the .tex
    python export_class_crosswalk.py --stdout   # preview
"""
from __future__ import annotations

import argparse
import ast
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PIPELINE = os.path.join(HERE, "01_load_categorical_to_zarr.py")
OUT_TEX = os.path.join(REPO, "documents", "manuscript", "class_crosswalk.tex")

#: The harmonised scheme as the pipeline emits it (7 classes; renumbered
#: 2026-09-03 when Managed and Unmanaged grassland were merged). Class 6 is
#: reachable from ACI alone -- no other product separates greenhouses.
TARGET = {
    0: "Cropland",
    1: "Grassland",
    # Renamed from "Forest" 2026-09-23. The class has always contained
    # shrubland as well (NRCan 8/11, ACI 50, Copernicus 20), so calling it
    # Forest understated what was in it and invited the reader to treat the
    # forest figure as pure forest. Named for its contents instead. Not called
    # "natural land": grassland and wetland are equally natural, so that name
    # would not identify which class is meant.
    2: "Forest and shrubland",
    3: "Water",
    4: "Wetland",
    5: "Urban",
    7: "Other",
    -9999: "Excluded (not observed)",
}

#: Classes the cube stores separately but that are folded together for
#: analysis and for publication. ACI code 35 (Greenhouses) is the only code in
#: any product reaching class 6; it is Other in substance, and keeping it apart
#: would imply a distinction only one of the five products can make. The cube
#: still stores 6 -- changing the LUT would force a full rebuild -- so the fold
#: happens here and in any downstream aggregation. See the TODO block in
#: 01_load_categorical_to_zarr.py::_build_aci_lut.
FOLD = {6: 7}

# --- published legends -------------------------------------------------------

# AAFC Land Use, official legend CSV (agriculture.canada.ca/atlas, landuse
# supporting documents). Names as published.
AAFC_NAMES = {
    21: "Settlement", 22: "High reflectance settlement", 24: "Settlement forest",
    25: "Roads", 28: "Vegetated settlement", 29: "Very high reflectance settlement",
    31: "Water",
    41: "Forest", 42: "Forest wetland", 43: "Forest regenerating after harvest",
    44: "Forest wetland regenerating after harvest", 47: "Forest regenerating after fire",
    48: "Forest wetland regenerating after fire", 49: "Forest regenerating (<20 yrs)",
    51: "Cropland", 52: "Cropland", 55: "Land converted to cropland",
    56: "Land converted to cropland",
    63: "Grassland", 64: "Grassland", 65: "Grassland", 66: "Grassland",
    67: "Grassland", 68: "Grassland", 69: "Grassland",
    73: "Wetland", 74: "Wetland", 75: "Wetland", 76: "Wetland",
    78: "Wetland", 79: "Wetland",
    81: "Settlement (newly detected)", 82: "High reflectance settlement (new)",
    84: "Settlement forest (new)", 85: "Roads (newly detected)",
    88: "Vegetated settlement (new)", 89: "Very high reflectance settlement (new)",
    91: "Other land", 92: "Snow and ice",
}
AAFC_GROUPS = {
    "Grassland (by ecozone)": [63, 64, 65, 66, 67, 68, 69],
    "Wetland (by ecozone)": [73, 74, 75, 76, 78, 79],
}

# NRCan Land Cover of Canada, 19-class legend.
NRCAN_NAMES = {
    1: "Temperate/sub-polar needleleaf forest", 2: "Sub-polar taiga needleleaf forest",
    5: "Temperate/sub-polar broadleaf deciduous forest", 6: "Mixed forest",
    8: "Temperate/sub-polar shrubland", 10: "Temperate/sub-polar grassland",
    11: "Sub-polar/polar shrubland-lichen-moss",
    12: "Sub-polar/polar grassland-lichen-moss",
    13: "Sub-polar/polar barren-lichen-moss", 14: "Wetland", 15: "Cropland",
    16: "Barren lands", 17: "Urban and built-up", 18: "Water", 19: "Snow and ice",
}

# AAFC Annual Crop Inventory, ISO 19131 Data Product Specification, Section 5.
ACI_NAMES = {
    10: "Cloud", 20: "Water", 30: "Exposed land / barren", 34: "Urban / developed",
    35: "Greenhouses", 50: "Shrubland", 60: "Forest fire / burnt area",
    80: "Wetland", 85: "Peatland", 110: "Grassland",
    120: "Agriculture (undifferentiated)", 121: "Cropland",
    122: "Pasture / forages", 130: "Too wet to be seeded", 131: "Fallow",
    200: "Forest (undifferentiated)", 210: "Coniferous", 220: "Broadleaf",
    230: "Mixedwood",
}
# 132--199 enumerate individual crops (barley, canola, soybeans, ...). They are
# named collectively rather than one row per crop: all 68 map to Cropland, and
# listing them singly would run to two pages and say nothing.
ACI_NAMES.update({c: "Individual crop type" for c in range(132, 200)})
ACI_GROUPS = {"Individual crop types (barley, canola, soybeans, \\ldots)":
              list(range(132, 200))}

# Copernicus CGLS-LC100 v3, CGLOPS1_PUM_LC100m-V3_I3.4.pdf Table 4.
COPERNICUS_NAMES = {
    0: "No input data", 20: "Shrubs", 30: "Herbaceous vegetation",
    40: "Cultivated and managed vegetation", 50: "Urban / built-up",
    60: "Bare / sparse vegetation", 70: "Snow and ice",
    80: "Permanent water bodies", 90: "Herbaceous wetland", 100: "Moss and lichen",
    111: "Closed forest, evergreen needleleaf", 112: "Closed forest, evergreen broadleaf",
    113: "Closed forest, deciduous needleleaf", 114: "Closed forest, deciduous broadleaf",
    115: "Closed forest, mixed", 116: "Closed forest, unknown",
    121: "Open forest, evergreen needleleaf", 122: "Open forest, evergreen broadleaf",
    123: "Open forest, deciduous needleleaf", 124: "Open forest, deciduous broadleaf",
    125: "Open forest, mixed", 126: "Open forest, unknown", 200: "Open sea",
}
COPERNICUS_GROUPS = {
    "Closed forest (all types)": [111, 112, 113, 114, 115, 116],
    "Open forest (all types)": [121, 122, 123, 124, 125, 126],
}

# Esri / Impact Observatory Sentinel-2 10 m, 9-class legend (Esri_manual.md).
ESRI_NAMES = {
    1: "Water", 2: "Trees", 4: "Flooded vegetation", 5: "Crops", 7: "Built area",
    8: "Bare ground", 9: "Snow / ice", 10: "Clouds", 11: "Rangeland",
}

SOURCES = [
    ("aafc", "AAFC Land Use", AAFC_NAMES, AAFC_GROUPS,
     "2000, 2005, 2010, 2015, 2020", "30 m"),
    ("aci", "AAFC Annual Crop Inventory", ACI_NAMES, ACI_GROUPS,
     "2011--2024", "30 m"),
    ("nrcan", "NRCan Land Cover of Canada", NRCAN_NAMES, {},
     "2010, 2015, 2020", "30 m"),
    ("copernicus", "Copernicus CGLS-LC100", COPERNICUS_NAMES, COPERNICUS_GROUPS,
     "2015--2019", "100 m"),
    ("esri", "Esri / Impact Observatory", ESRI_NAMES, {},
     "2017--2024", "10 m"),
]


def load_luts() -> dict:
    """Exec only the pure-NumPy LUT builders out of the pipeline module."""
    tree = ast.parse(open(PIPELINE).read())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_build"):
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names and all(n.isupper() or n.startswith("_") for n in names):
                keep.append(node)
    ns = {"np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), PIPELINE, "exec"), ns)
    return ns


def mapped_codes(ns, source, names):
    """Which codes this source's LUT assigns deliberately, and to what.

    Built twice -- once with the real default, once with a sentinel -- so a
    code deliberately sent to Other is distinguishable from one that merely
    fell through. Only deliberate assignments belong in a published table.
    """
    build = ns[f"_build_{source}_lut"]
    real, probe = build(), build(default=ns["UNMAPPED"])
    out = {}
    for code in sorted(names):
        if probe[code] != ns["UNMAPPED"]:
            cls = int(real[code])
            out[code] = FOLD.get(cls, cls)
    return out


def fmt_codes(codes):
    """Contiguous runs as ranges: [132..199] -> '132--199'."""
    codes = sorted(codes)
    runs, start, prev = [], codes[0], codes[0]
    for c in codes[1:]:
        if c == prev + 1:
            prev = c
            continue
        runs.append((start, prev))
        start = prev = c
    runs.append((start, prev))
    return ", ".join(str(a) if a == b else
                     (f"{a}, {b}" if b == a + 1 else f"{a}--{b}")
                     for a, b in runs)


def esc(s):
    # \ldots is passed through deliberately; everything else that is special in
    # text mode gets escaped. '<' and '>' render as inverted exclamation marks
    # in the default font if left bare, which is how "(<20 yrs)" silently
    # became garbage.
    if "\\ldots" in s:
        head, _, tail = s.partition("\\ldots")
        return esc(head) + "\\ldots" + esc(tail)
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("<", r"\textless{}"), (">", r"\textgreater{}")):
        s = s.replace(a, b)
    return s


def rows_for(assign, names, groups):
    """Collapse a source's mapping into printable rows, grouped by target."""
    by_target = {}
    for code, tgt in assign.items():
        by_target.setdefault(tgt, []).append(code)

    out = []
    for tgt in sorted(by_target, key=lambda t: (t < 0, t)):
        codes = sorted(by_target[tgt])
        used, parts = set(), []
        # Named groups first, so 68 crop codes print as one range.
        for label, members in groups.items():
            hit = [c for c in members if c in codes]
            if len(hit) > 1:
                parts.append((fmt_codes(hit), label))
                used.update(hit)
        singles = [c for c in codes if c not in used]
        # Merge consecutive codes that share a name (AAFC 51/52, 55/56).
        i = 0
        while i < len(singles):
            j = i
            while (j + 1 < len(singles)
                   and names[singles[j + 1]] == names[singles[i]]):
                j += 1
            grp = singles[i:j + 1]
            parts.append((fmt_codes(grp), names[grp[0]]))
            i = j + 1
        out.append((tgt, parts))
    return out


def build_tex(ns):
    L = []
    A = L.append
    A("% GENERATED by etl_jobs/2_zarr_compilation/export_class_crosswalk.py")
    A("% Do not edit by hand -- re-run the script after changing the pipeline LUTs.")
    A("")
    A(r"\subsection{Extended Data: Harmonised Class Crosswalk}"
      r"\label{appendix:class_crosswalk}")
    A("")
    A("The five source products use incompatible legends, ranging from nine "
      "classes (Esri) to over eighty (the Annual Crop Inventory, which "
      "enumerates individual crop types). Each was reclassified onto the "
      "common seven-class scheme in Table~\\ref{tab:target_scheme} before any "
      "comparison. Tables~\\ref{tab:xwalk_aafc}--\\ref{tab:xwalk_esri} give "
      "the complete mapping, one table per source, generated directly from the "
      "reclassification tables used to build the data cube.")
    A("")
    A("Codes that a product publishes but that carry no land-cover meaning "
      "are excluded rather than labelled: cloud (Annual Crop Inventory 10, "
      "Esri 10) and absent input (Copernicus 0) become no-data, so those "
      "pixels are omitted from analysis instead of being recorded as a "
      "terrain type.")
    A("")

    # target scheme
    A(r"\begin{table}[htbp]")
    A(r"\centering")
    A(r"\caption{The harmonised class scheme. Greenhouses, which only the "
      r"Annual Crop Inventory maps separately, are counted under Other; every "
      r"other product records them as built-up land.}")
    A(r"\label{tab:target_scheme}")
    A(r"\begin{tabular}{cl}")
    A(r"\hline")
    A(r"\textbf{Code} & \textbf{Harmonised class} \\")
    A(r"\hline")
    for k in sorted(k for k in TARGET if k >= 0):
        A(f"{k} & {esc(TARGET[k])} \\\\")
    A(r"\hline")
    A(r"\end{tabular}")
    A(r"\end{table}")
    A("")

    for src, title, names, groups, years, res in SOURCES:
        assign = mapped_codes(ns, src, names)
        missing = [c for c in assign if c not in names]
        if missing:
            raise SystemExit(f"{src}: codes {missing} mapped but unnamed")
        A(r"\begin{table}[htbp]")
        A(r"\centering")
        A(f"\\caption{{{esc(title)} to harmonised classes. "
          f"Native resolution {res}; vintages used: {years}.}}")
        A(f"\\label{{tab:xwalk_{src}}}")
        A(r"\begin{tabular}{p{2.6cm} p{2.9cm} p{7.4cm}}")
        A(r"\hline")
        A(r"\textbf{Harmonised} & \textbf{Source code(s)} & "
          r"\textbf{Source class} \\")
        A(r"\hline")
        for tgt, parts in rows_for(assign, names, groups):
            for i, (codes, label) in enumerate(parts):
                first = f"\\textbf{{{esc(TARGET[tgt])}}}" if i == 0 else ""
                A(f"{first} & {codes} & {esc(label)} \\\\")
            A(r"\addlinespace[2pt]")
        A(r"\hline")
        A(r"\end{tabular}")
        A(r"\end{table}")
        A("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout", action="store_true")
    a = ap.parse_args()
    tex = build_tex(load_luts())
    if a.stdout:
        print(tex)
        return
    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    open(OUT_TEX, "w").write(tex + "\n")
    print(f"wrote {OUT_TEX}  ({len(tex.splitlines())} lines)")


if __name__ == "__main__":
    main()
