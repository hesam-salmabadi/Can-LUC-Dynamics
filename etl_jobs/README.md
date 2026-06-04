# Canadian Land Use Change (Can-LUC) ETL Pipeline

This directory contains the automated Extract, Transform, Load (ETL) pipeline for building the Can-LUC multidimensional datacube. The pipeline takes raw spatial datasets (AAFC, NRCan, ACI, topography) and harmonizes them into a highly optimized, chunked Zarr format ready for high-performance machine learning and spatial analysis.

## Pipeline Architecture

The workflow is managed by global settings in `CONFIG.py` and is split into two sequential stages:

### 1. Harmonizing (`1_harmonizing/`)
These scripts use `gdalwarp` commands to project, resample, and snap disparate raw raster files onto a **single, unified master grid** (Albers Equal Area). 
- **`align_categorical.py`**: Aligns discrete land use/cover maps (uses nearest-neighbor resampling and 16-bit integers).
- **`align_continuous.py`**: Aligns continuous driving factors like elevation (uses bilinear interpolation and 32-bit floats).

### 2. Zarr Compilation (`2_zarr_compilation/`)
These scripts use `xarray` and `dask` to lazily load the harmonized TIFFs, cleanly reclassify categorical data using heavily optimized C-level NumPy operations, and stream them into a consolidated multidimensional `.zarr` store.
- **`01_load_categorical_to_zarr.py`**: Merges multi-temporal categorical maps (AAFC, NRCan, ACI) and harmonizes their classifications into a standard 0-8 indexing system.
- **`03_add_province_code_to_zarr.py`**: Rasterizes vector boundary data to attach province codes directly to the master Zarr grid.
- **`04_load_drivingfactors_to_zarr.py`**: Appends continuous topographic and climatic variables to the datacube.

## How to Run the Pipeline

The entire pipeline is dynamically parameterized. You can build either a standard `100m` or a high-resolution `30m` datacube by simply passing the `--resolution` flag. 

**Step 1: Harmonize the Data**
```bash
cd 1_harmonizing
python align_categorical.py --resolution 30
python align_continuous.py --resolution 30
```

**Step 2: Compile the Zarr Datacube**
```bash
cd ../2_zarr_compilation
python 01_load_categorical_to_zarr.py --resolution 30
python 03_add_province_code_to_zarr.py --resolution 30
python 04_load_drivingfactors_to_zarr.py --resolution 30
```
