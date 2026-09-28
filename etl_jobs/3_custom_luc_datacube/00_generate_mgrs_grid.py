"""DEPRECATED -- replaced by 00_generate_tile_grid.py.

This script built a standalone 100km lattice in EPSG:3978 and "clipped to
Canada" by intersecting the tiles with the same bounding box they had just
been generated from, which dropped nothing.

The replacement builds tiles as exact integer pixel blocks of the repo's
master grid (see CONFIG.py and utils/grid.py) and filters them against where
label data actually exists.

    python 00_generate_tile_grid.py
"""
import sys

sys.exit(
    "00_generate_mgrs_grid.py has been replaced by 00_generate_tile_grid.py.\n"
    "See the module docstring, and README.md 'Grid: this cube sits on the repo "
    "master grid'."
)
