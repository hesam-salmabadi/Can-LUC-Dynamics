"""The payoff check: do the HLS features line up with your labels, and can a
model actually tell the classes apart?

Two questions, and they are separate:

  1. REGISTRATION. Does HLS pixel (i,j) sit on exactly the same ground as
     label pixel (i,j)? This is a hard yes/no. The script reads the same
     window out of the aligned AAFC raster and compares the two geotransforms
     to the millimetre. If this fails, nothing downstream can work.

  2. SEPARABILITY. Given the labels, do the classes have distinguishable
     spectral signatures in your features? This is a soft, informative check.
     If cropland and grassland have identical means and overlapping spreads,
     no amount of clever modelling will separate them and you need better
     features (seasonal splits, more percentiles) rather than a better model.

Usage:
    python sandbox/compare_to_labels.py --tile-id R012C034 --year 2020
"""
import argparse
import os
import sys

import numpy as np
import rasterio
from rasterio.windows import Window

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from CONFIG import (
    NODATA,
    OBS_COUNT_NAME,
    OUTPUT_LAYERS,
    OUTPUT_SCALE,
    REFERENCE_RASTER,
    TARGET_CRS,
    TARGET_RESOLUTION_M,
    TILE_COMPOSITE_DIR,
    ZARR_PATH,
)
from utils.grid import tile_bounds, tile_window

# Same 8-class mapping used in etl_jobs/2_zarr_compilation/01_load_categorical_to_zarr.py.
# Duplicated rather than imported because that module's name starts with a digit
# and lives in a sibling package; keep the two in sync if you change either.
#
# Verified against AAFC's published legend on 2026-07-28 -- see
# sandbox/verify_label_codes.py --official, which re-runs that check.
#
# Class 1 (Managed grassland) has NO AAFC codes: AAFC's grassland codes are
# ecozone-based and carry no managed/unmanaged distinction, so they all go to 2.
# Class 1 is fed only by ACI 122 (forage). Expect it to be absent from any
# separability table computed against AAFC labels -- that is correct, not a bug.
AAFC_LUT = {
    0: ("Cropland", [51, 52, 55, 56]),
    1: ("Managed grassland", []),
    2: ("Unmanaged grassland", [63, 64, 65, 66, 67, 68, 69]),
    3: ("Forest", [41, 43, 47, 49]),
    4: ("Water", [31]),
    5: ("Wetland", [42, 44, 48, 73, 74, 75, 76, 78, 79]),
    6: ("Urban", [21, 22, 24, 25, 28, 29, 81, 82, 84, 85, 88, 89]),
}


def build_lut():
    lut = np.full(256, 8, dtype=np.int16)   # 8 = Other
    for cls, (_, codes) in AAFC_LUT.items():
        lut[codes] = cls
    return lut


CLASS_NAMES = {cls: name for cls, (name, _) in AAFC_LUT.items()}
CLASS_NAMES[8] = "Other"


def read_labels(tile_id: str):
    path = REFERENCE_RASTER[TARGET_RESOLUTION_M]
    if not os.path.exists(path):
        raise SystemExit(f"Label raster not found: {path}\nIs the data drive connected?")

    win = tile_window(tile_id, TARGET_RESOLUTION_M)
    with rasterio.open(path) as src:
        raw = src.read(1, window=win)
        nodata = src.nodata
        win_transform = src.window_transform(win)
        crs = src.crs

    valid = np.ones(raw.shape, dtype=bool)
    if nodata is not None:
        valid &= raw != nodata
    valid &= raw != -9999

    codes = np.clip(raw, 0, 255).astype(np.uint8)
    classes = build_lut()[codes]
    classes[~valid] = -1
    return classes, win_transform, crs


def read_features(path: str):
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        data = src.read()
        transform, crs = src.transform, src.crs
    layers = {}
    for i, name in enumerate(names):
        arr = data[i].astype(np.float32)
        arr[data[i] == NODATA] = np.nan
        layers[name] = arr if name == OBS_COUNT_NAME else arr / OUTPUT_SCALE
    return layers, transform, crs


def read_features_from_zarr(tile_id: str, year: int):
    """Read one tile-year straight out of the national cube.

    Needed because run_pipeline.py --ingest deletes each GeoTIFF as soon as it
    has been written into the cube -- which is the point of --ingest, but leaves
    this script with nothing to open. Reading from the cube is also the stronger
    check: it exercises the same path a model will use, so a bug in the Zarr
    write shows up here rather than at training time.

    The transform is rebuilt from the tile's master-grid position rather than
    read from the store, so the registration check below stays independent of
    whatever the cube claims about itself.
    """
    import xarray as xr
    from rasterio.transform import from_origin

    if not os.path.exists(ZARR_PATH):
        raise SystemExit(f"Cube not found: {ZARR_PATH}")

    ds = xr.open_zarr(ZARR_PATH, consolidated=True, mask_and_scale=False)
    store_years = [int(v) for v in ds.time.values]
    if year not in store_years:
        raise SystemExit(f"Year {year} is not in the cube (it has {store_years})")

    win = tile_window(tile_id, TARGET_RESOLUTION_M)
    r0, c0 = int(win.row_off), int(win.col_off)
    block = ds.isel(
        time=store_years.index(year),
        y=slice(r0, r0 + int(win.height)),
        x=slice(c0, c0 + int(win.width)),
    )

    layers = {}
    for name in OUTPUT_LAYERS:
        raw = block[name].values
        arr = raw.astype(np.float32)
        arr[raw == NODATA] = np.nan
        layers[name] = arr if name == OBS_COUNT_NAME else arr / OUTPUT_SCALE

    if np.isnan(layers["RED_P50"]).all():
        raise SystemExit(
            f"{tile_id}/{year} is entirely empty in the cube. Either it was "
            f"never ingested, or it was written to the wrong place."
        )

    xmin, _, _, ymax = tile_bounds(tile_id, TARGET_RESOLUTION_M)
    transform = from_origin(xmin, ymax, TARGET_RESOLUTION_M, TARGET_RESOLUTION_M)
    return layers, transform, TARGET_CRS


def check_registration(f_transform, f_shape, l_transform, l_shape, f_crs, l_crs):
    print("=== 1. REGISTRATION ===")
    ok = True

    print(f"  features: origin ({f_transform.c:.4f}, {f_transform.f:.4f})  "
          f"pixel {f_transform.a:.4f}  shape {f_shape}")
    print(f"  labels  : origin ({l_transform.c:.4f}, {l_transform.f:.4f})  "
          f"pixel {l_transform.a:.4f}  shape {l_shape}")

    dx = abs(f_transform.c - l_transform.c)
    dy = abs(f_transform.f - l_transform.f)
    if dx > 1e-3 or dy > 1e-3:
        print(f"  [FAIL] origins differ by ({dx:.4f}, {dy:.4f}) m")
        ok = False
    if abs(f_transform.a - l_transform.a) > 1e-9:
        print("  [FAIL] pixel sizes differ")
        ok = False
    if f_shape != l_shape:
        print(f"  [FAIL] shapes differ: {f_shape} vs {l_shape}")
        ok = False
    # Compare the coordinate systems by MEANING, not by string. The same CRS is
    # routinely spelled two ways -- a proj4 string here, an EPSG code there --
    # and a string comparison cries wolf every single run, which trains you to
    # ignore it. pyproj knows whether they define the same projection.
    if f_crs is not None and l_crs is not None:
        try:
            from pyproj import CRS as PyCRS

            same = PyCRS.from_user_input(f_crs).equals(PyCRS.from_user_input(l_crs))
        except Exception:  # noqa: BLE001 - fall back to the crude test
            same = str(f_crs) == str(l_crs)
        if not same:
            print(f"  [FAIL] the two coordinate systems are NOT equivalent:")
            print(f"    features: {f_crs}")
            print(f"    labels  : {l_crs}")
            print("    Identical x/y numbers would mean different ground.")
            ok = False
        elif str(f_crs) != str(l_crs):
            print(f"  [ok] CRS spelled differently but equivalent "
                  f"({l_crs} == the master Albers)")

    print("  [PASS] features and labels are pixel-identical -- no resampling needed"
          if ok else "  -> registration is broken; fix before going further")
    return ok


#: Below this, NIR + RED carries no usable signal and the ratio is meaningless.
#: Deep water sits near 0.005 each, so this only catches pixels that are
#: numerically zero, not genuinely dark ones.
NDVI_MIN_DENOM = 1e-6


def safe_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """(NIR - RED) / (NIR + RED), without the divide-by-zero.

    Over deep water both bands are near zero and some pixels land on exactly
    zero. The naive expression then produces +inf where the numerator is
    positive and -inf where it is negative, and np.nanmean does NOT ignore inf
    -- a mixture of both averages to nan. That is why Water's NDVI printed as
    'nan' while its RED and NIR printed fine: not missing data, an unguarded
    division.

    Pixels with no usable denominator become NaN, which nanmean does skip.
    """
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(denom) > NDVI_MIN_DENOM, (nir - red) / denom, np.nan)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def separability(layers, classes, min_pixels=500):
    print("\n=== 2. SEPARABILITY ===")
    feature_names = [n for n in layers if n != OBS_COUNT_NAME]

    red, nir = layers.get("RED_P50"), layers.get("NIR_P50")
    ndvi = safe_ndvi(nir, red) if red is not None and nir is not None else None

    present = [c for c in np.unique(classes) if c >= 0]
    rows = []
    for c in present:
        m = (classes == c) & np.isfinite(layers["RED_P50"])
        if m.sum() < min_pixels:
            continue
        rows.append((c, m))

    if not rows:
        raise SystemExit("No class has enough labelled, observed pixels in this tile.")

    print(f"\n{'class':<22}{'pixels':>9}{'NDVI':>8}{'RED':>8}{'NIR':>8}"
          f"{'SWIR1':>8}{'NIR_AMP':>9}")
    for c, m in rows:
        print(f"{CLASS_NAMES.get(c, c):<22}{m.sum():>9,}"
              f"{np.nanmean(ndvi[m]) if ndvi is not None else np.nan:>8.2f}"
              f"{np.nanmean(layers['RED_P50'][m]):>8.3f}"
              f"{np.nanmean(layers['NIR_P50'][m]):>8.3f}"
              f"{np.nanmean(layers['SWIR1_P50'][m]):>8.3f}"
              f"{np.nanmean(layers['NIR_AMP'][m]):>9.3f}")

    # Pairwise separability: how many standard deviations apart are the class
    # means, in the best single feature? Below ~1 means heavy overlap.
    print("\nBest SINGLE-feature separation between class pairs")
    print("  d' = |difference in class means| / spread within the classes")
    print("  For scale: height separates men from women at about d' = 1.9.")
    print("  'best acc' is the ceiling using ONLY that one feature.\n")
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            ca, ma = rows[i]
            cb, mb = rows[j]
            best, best_f = 0.0, ""
            for fname in feature_names:
                arr = layers[fname]
                a, b = arr[ma], arr[mb]
                a, b = a[np.isfinite(a)], b[np.isfinite(b)]
                if a.size < 50 or b.size < 50:
                    continue
                pooled = np.sqrt((a.var() + b.var()) / 2)
                if pooled <= 0:
                    continue
                d = abs(a.mean() - b.mean()) / pooled
                if d > best:
                    best, best_f = d, fname
            from math import erf, sqrt
            acc = 0.5 * (1 + erf((best / 2) / sqrt(2)))
            flag = "  <-- weakest" if best < 1.0 else ""
            print(f"  {CLASS_NAMES.get(ca, ca):<20} vs {CLASS_NAMES.get(cb, cb):<20}"
                  f" d'={best:5.2f}  best acc {acc:5.1%}  via {best_f}{flag}")

    print()
    print("HOW TO READ THIS")
    print("  d' > 2    easy; almost any classifier handles it")
    print("  d' 1-2    a decent model will manage")
    print("  d' < 1    no SINGLE feature separates them")
    print()
    print("  Important: d' looks at one feature at a time. Your model sees all")
    print("  25 together and can use combinations, so a low d' does NOT mean")
    print("  the pair is hopeless -- it means errors will concentrate there,")
    print("  and that extra features would help most on that pair.")
    print()
    print("  If Cropland vs grassland, or Cropland vs Urban, sits below 1 on a")
    print("  FULL composite (not one built with --limit-granules), that is the")
    print("  argument for splitting the season into early (Jun-Jul) and late")
    print("  (Aug-Sep) percentiles: those pairs differ in TIMING more than in")
    print("  brightness, and a whole-summer percentile averages the timing away.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check feature/label registration and separability")
    ap.add_argument("--tile-id", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--path", default=None, help="A specific composite GeoTIFF")
    ap.add_argument("--from-zarr", action="store_true",
                    help="Read from the national cube instead of a GeoTIFF. Used "
                         "automatically when the GeoTIFF is absent, which is the "
                         "normal state after run_pipeline.py --ingest.")
    args = ap.parse_args()

    path = args.path or os.path.join(TILE_COMPOSITE_DIR, f"{args.tile_id}_{args.year}.tif")

    if args.from_zarr or not os.path.exists(path):
        if not args.from_zarr:
            print(f"(no GeoTIFF at {os.path.basename(path)} -- reading from the cube "
                  f"instead; this is expected after --ingest)\n")
        layers, f_transform, f_crs = read_features_from_zarr(args.tile_id, args.year)
        source = "national Zarr cube"
    else:
        layers, f_transform, f_crs = read_features(path)
        source = os.path.basename(path)
    classes, l_transform, l_crs = read_labels(args.tile_id)
    f_shape = layers["RED_P50"].shape

    print(f"=== {args.tile_id} / {args.year} ===")
    print(f"features from: {source}")
    print(f"labels from: {REFERENCE_RASTER[TARGET_RESOLUTION_M]}")
    print("NOTE: the label raster is AAFC 2020. Comparing it against a different")
    print("      year's features is fine for a registration check, but real land")
    print("      cover will have changed.\n")

    if check_registration(f_transform, f_shape, l_transform, classes.shape, f_crs, l_crs):
        separability(layers, classes)
