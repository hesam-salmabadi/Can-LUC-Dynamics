import os
import zipfile
import subprocess
import argparse

# 1. Define Master Grid Parameters
TARGET_CRS = (
    "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=44.75 +lat_2=55.75 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
)

MASTER_EXTENT = [
    "-2723315.2711883797",
    "258817.9488159753",
    "3269229.0034364914",
    "2906631.245786707"
]

RAW_ESRI_DIR = "/Volumes/Expansion/AGR_data/data/raw/esri_lulc"
OUTPUT_DIR = "/Volumes/Expansion/AGR_data/data/raw/esri_lulc/esri_canada_mask"

def process_esri_lulc(resolution=30, years=range(2017, 2026)):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    res_str = str(resolution)

    for year in years:
        zip_path = os.path.join(RAW_ESRI_DIR, f"lulc{year}.zip")
        out_name = f"esri_lulc_{year}.tif"
        out_path = os.path.join(OUTPUT_DIR, out_name)

        if not os.path.exists(zip_path):
            print(f"⚠️ Skipping year {year}: Zip file not found at {zip_path}")
            continue

        print(f"\n==================================================")
        print(f"📦 Processing ESRI LULC {year} from {zip_path}")
        print(f"🎯 Output: {out_path} ({resolution}m)")
        print(f"==================================================")

        # 1. Inspect zip file to find all .tif tile paths without extracting
        with zipfile.ZipFile(zip_path, 'r') as z:
            tif_members = [
                f for f in z.namelist()
                if f.endswith('.tif') and not os.path.basename(f).startswith('._')
            ]

        if not tif_members:
            print(f"⚠️ No valid .tif files found in {zip_path}")
            continue

        print(f"Found {len(tif_members)} TIFF tiles in archive. Reading via GDAL /vsizip/...")

        # 2. Build GDAL /vsizip/ virtual file system paths
        vsi_paths = [f"/vsizip/{zip_path}/{tif_file}" for tif_file in tif_members]

        # 3. Construct gdalwarp command
        gdal_cmd = [
            "gdalwarp",
            "-t_srs", TARGET_CRS,
            "-te", *MASTER_EXTENT,
            "-tr", res_str, res_str,
            "-r", "near",                            # Nearest neighbor resampling for land cover classes
            "-ot", "Int16",
            "-dstnodata", "-9999",
            "-co", "COMPRESS=LZW",
            "-co", "PREDICTOR=2",
            "-co", "TILED=YES",
            "-co", "BIGTIFF=YES",
            "-overwrite",
            *vsi_paths,
            out_path
        ]

        # 4. Run gdalwarp
        try:
            subprocess.run(gdal_cmd, check=True)
            print(f"✅ Successfully created Canada mask for {year}: {out_path}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Error processing ESRI LULC {year}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract, reproject, and mask ESRI 10m LULC zip files for Canada")
    parser.add_argument("--resolution", type=int, default=30,
                        help="Target spatial resolution in meters (default: 30)")
    parser.add_argument("--start-year", type=int, default=2017, help="Start year (default: 2017)")
    parser.add_argument("--end-year", type=int, default=2025, help="End year inclusive (default: 2025)")
    args = parser.parse_args()

    process_esri_lulc(
        resolution=args.resolution,
        years=range(args.start_year, args.end_year + 1)
    )
