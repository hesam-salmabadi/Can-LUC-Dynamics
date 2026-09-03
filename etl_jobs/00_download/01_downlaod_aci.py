"""Download AAFC Annual Crop Inventory and mosaic it to one Canada-wide GeoTIFF per year.

WHY THIS SHAPE
--------------
AAFC distributes ACI two ways: a live ArcGIS ImageServer per year, and static
per-PROVINCE zips (https://agriculture.canada.ca/atlas/data_donnees/
annualCropInventory/data_donnees/tif/{year}/aci_{year}_{prov}_v{N}.zip).

The ImageServer looks like the obvious choice for "one national file per year"
but cannot deliver it at native 30m: a country-wide 30m raster is roughly
175,000 x 150,000 pixels, and ArcGIS exportImage enforces a much smaller
maxImageWidth/maxImageHeight. Any single-shot national export silently
downsamples to fit that cap -- same bounding box, fewer pixels, no warning.
That's a real resolution loss, not a formatting detail.

The static provincial zips have no such cap: each is the untouched native
30m tile for that province. This script downloads them, verifies each one's
projection matches the reference file, and mosaics them locally with
rasterio -- no resampling happens anywhere in this pipeline.

The province file list per year is NOT fixed: version suffixes vary
unpredictably (Manitoba was v5 in 2020 and 2023 while everything else was
v4), and territories (Yukon) only start appearing around 2022. Rather than
hardcode either, this script parses the year's own directory listing and
downloads whatever's actually there.

CRS / naming
------------
Per instruction, the output CRS, dtype, nodata, compression and block layout
all come from the existing reference file
(/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged/ACI2013.tif),
and output files follow that same ACI{year}.tif convention in the same
directory. The provincial zips already ship in this exact custom Albers
Equal Area CRS (verified against the reference file), so no reprojection is
needed -- only a CRS *equality check* per province, which raises rather than
silently mosaicking mismatched grids.

USAGE
-----
    python 01_downlaod_aci.py                  # all years, 2009-2025
    python 01_downlaod_aci.py --years 2020 2021
    python 01_downlaod_aci.py --keep-extracted  # don't delete unzipped tifs after mosaic
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile

import rasterio
from rasterio.merge import merge

# =========================================================
# CONFIG
# =========================================================

YEAR_DIR_URL = "https://agriculture.canada.ca/atlas/data_donnees/annualCropInventory/data_donnees/tif/{year}/"

OUTPUT_DIR = "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/Canada_merged"
RAW_CACHE_DIR = "/Volumes/Expansion/AGR_data/data/raw/crop_inventory_ACI/provincial_raw"
REFERENCE_TIF = os.path.join(OUTPUT_DIR, "ACI2013.tif")

YEARS = list(range(2009, 2026))

ZIP_NAME_RE = re.compile(r'href="([^"]*aci_(\d{4})_([a-z]{2})_v\d+\.zip)"', re.IGNORECASE)

USER_AGENT = "Mozilla/5.0"
TIMEOUT = 120
RETRIES = 3


# =========================================================
# NETWORK HELPERS -- explicit status/content checks, retries, timeouts
# =========================================================

def _fetch(url: str, retries: int = RETRIES) -> bytes:
    """GET url, raising on any non-2xx status. Retries transient failures."""
    last_err = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                if resp.status != 200:
                    raise urllib.error.HTTPError(url, resp.status, "non-200", resp.headers, None)
                return resp.read()
        except Exception as e:
            last_err = e
            print(f"    [retry {attempt}/{retries}] {url} -> {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}")


def list_province_zips(year: int) -> list[tuple[str, str]]:
    """[(filename, absolute_url), ...] for every provincial zip AAFC has published for `year`.

    Parses the year's own directory listing rather than assuming a fixed
    province list or version suffix -- both actually vary year to year.
    """
    url = YEAR_DIR_URL.format(year=year)
    html = _fetch(url).decode("utf-8", errors="replace")
    seen = {}
    for match_href, match_year, prov in ZIP_NAME_RE.findall(html):
        if int(match_year) != year:
            continue
        fname = os.path.basename(match_href)
        seen[prov] = (fname, url + fname)
    if not seen:
        raise RuntimeError(f"No provincial zips found in listing at {url} -- "
                           f"page layout may have changed.")
    return sorted(seen.values())


def download_zip(fname: str, url: str, dest_dir: str) -> str:
    """Download `url` to dest_dir/fname, skipping if already cached with a valid zip signature."""
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, fname)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        with open(out_path, "rb") as f:
            if f.read(2) == b"PK":
                return out_path
        print(f"    cached file {fname} is not a valid zip -- re-downloading")

    data = _fetch(url)
    if data[:2] != b"PK":
        raise RuntimeError(f"{url} did not return a zip file (got {data[:16]!r})")
    with open(out_path, "wb") as f:
        f.write(data)
    return out_path


def extract_tif(zip_path: str, extract_dir: str) -> str:
    """Unzip zip_path into extract_dir and return the path to the class-map .tif inside.

    Starting 2025, provincial zips also ship a `*_confidence_*.tif` classifier-
    confidence layer alongside the actual class-code raster. That's a second,
    genuinely different product (per-pixel confidence, not land cover) -- it
    is filtered out here, not merged, so it never silently ends up mixed into
    a land-cover mosaic.
    """
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        all_tifs = [n for n in zf.namelist() if n.lower().endswith(".tif")]
        tif_members = [n for n in all_tifs if "confidence" not in n.lower()]
        if len(tif_members) != 1:
            raise RuntimeError(f"{zip_path}: expected exactly 1 class-map .tif after "
                               f"excluding confidence layers, found {len(tif_members)} "
                               f"(all .tif members: {all_tifs})")
        zf.extract(tif_members[0], extract_dir)
    return os.path.join(extract_dir, tif_members[0])


# =========================================================
# MOSAIC
# =========================================================

def build_year(year: int, ref_profile: dict, ref_crs, keep_extracted: bool) -> None:
    out_path = os.path.join(OUTPUT_DIR, f"ACI{year}.tif")
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already exists")
        return

    print(f"\n{'=' * 60}\nACI {year}\n{'=' * 60}")
    zips = list_province_zips(year)
    print(f"  {len(zips)} provincial files: {[f for f, _ in zips]}")

    year_zip_dir = os.path.join(RAW_CACHE_DIR, str(year), "zip")
    year_extract_dir = os.path.join(RAW_CACHE_DIR, str(year), "extracted")

    tif_paths = []
    for fname, url in zips:
        print(f"  downloading {fname} ...")
        zip_path = download_zip(fname, url, year_zip_dir)
        tif_path = extract_tif(zip_path, year_extract_dir)
        tif_paths.append(tif_path)

    print("  verifying each province matches the reference CRS/resolution ...")
    datasets = []
    for p in tif_paths:
        ds = rasterio.open(p)
        if ds.crs != ref_crs:
            raise RuntimeError(
                f"{p} CRS does not match reference file {REFERENCE_TIF}.\n"
                f"  got:      {ds.crs.to_wkt()}\n"
                f"  expected: {ref_crs.to_wkt()}\n"
                f"Refusing to mosaic mismatched grids -- reproject explicitly if this "
                f"is intentional."
            )
        if abs(ds.res[0]) != 30 or abs(ds.res[1]) != 30:
            raise RuntimeError(f"{p} pixel size is {ds.res}, not native 30m.")
        datasets.append(ds)

    print(f"  mosaicking {len(datasets)} tiles ...")
    mosaic, out_transform = merge(datasets, nodata=ref_profile["nodata"], method="first")
    for ds in datasets:
        ds.close()

    profile = ref_profile.copy()
    profile.update({
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_transform,
    })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(mosaic)
    os.replace(tmp_path, out_path)
    print(f"  wrote {out_path} "
          f"({os.path.getsize(out_path) / (1024**2):.1f} MB, "
          f"{mosaic.shape[2]} x {mosaic.shape[1]} px)")

    if not keep_extracted:
        shutil.rmtree(year_extract_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=int, nargs="+", default=YEARS,
                    help="Years to download (default: 2009-2025)")
    ap.add_argument("--keep-extracted", action="store_true",
                    help="Keep unzipped per-province tifs after mosaicking "
                         "(zips are always kept, for re-runs)")
    args = ap.parse_args()

    if not os.path.exists(REFERENCE_TIF):
        raise SystemExit(f"Reference file not found: {REFERENCE_TIF}\n"
                         f"This script takes its output CRS/dtype/nodata/compression "
                         f"from this existing file -- point REFERENCE_TIF at a real one "
                         f"if this path has moved.")
    with rasterio.open(REFERENCE_TIF) as ref:
        ref_profile = ref.profile.copy()
        ref_crs = ref.crs
    print(f"Using {REFERENCE_TIF} as the CRS/dtype/nodata/compression reference "
          f"(crs={ref_crs}, dtype={ref_profile['dtype']}, nodata={ref_profile['nodata']})")

    for year in args.years:
        try:
            build_year(year, ref_profile, ref_crs, args.keep_extracted)
        except Exception as e:
            print(f"[FAILED] {year}: {e}")


if __name__ == "__main__":
    main()
