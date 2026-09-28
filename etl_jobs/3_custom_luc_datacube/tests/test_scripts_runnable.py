"""Every entry-point script must actually start.

Static import checks cannot catch this class of bug:

    python utils/grid.py --refresh
    ModuleNotFoundError: No module named 'CONFIG'

The module imports fine as `utils.grid`, and every unit test passed, because
the tests import it from the package root. Run the same file *as a script* and
Python puts utils/ on sys.path instead of the package root, so the CONFIG
import disappears.

The only way to catch that is to launch the thing. Each script is invoked as a
subprocess with --help, which exits before doing any real work but only after
all module-level imports have run.

Missing optional third-party packages (geopandas, earthaccess, ...) are
skipped, not failed -- this suite is about wiring, not about your environment.
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

SCRIPTS = [
    "utils/grid.py",
    "verify_alignment.py",
    "00_generate_tile_grid.py",
    "01_search_stac_catalog.py",
    "02_process_tile_composite.py",
    "03_compile_zarr.py",
    "run_pipeline.py",
    "extract_points.py",
    "label_reliability.py",
    "draw_reference_sample.py",
    "sandbox/find_tiles.py",
    "sandbox/debug_stac.py",
    "sandbox/map_tiles.py",
    "sandbox/demo_reprojection.py",
    "sandbox/inspect_manifest.py",
    "sandbox/inspect_composite.py",
    "sandbox/compare_to_labels.py",
    "sandbox/verify_label_codes.py",
    "sandbox/diff_composites.py",
    "sandbox/estimate_from_manifests.py",
    "sandbox/find_change_points.py",
]

# Third-party packages that may legitimately be absent. Anything else that
# fails to import is a wiring bug in our own code.
OPTIONAL = {
    "geopandas", "shapely", "pystac_client", "earthaccess", "rioxarray",
    "zarr", "numcodecs", "dask", "matplotlib", "requests", "fiona", "pyogrio",
}

# Our own modules. If one of these cannot be imported, the script's sys.path
# bootstrap is broken -- exactly the grid.py bug.
OURS = {"CONFIG", "utils"}


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_starts(script):
    path = os.path.join(HERE, script)
    assert os.path.exists(path), f"{script} is referenced but missing"

    proc = subprocess.run(
        [sys.executable, path, "--help"],
        capture_output=True, text=True, cwd=HERE, timeout=120,
    )
    err = proc.stderr

    for mod in OURS:
        assert f"No module named '{mod}'" not in err, (
            f"{script} cannot import our own module '{mod}' when run as a script.\n"
            f"It needs a sys.path bootstrap to the package root.\n\n{err}"
        )

    if "ModuleNotFoundError" in err:
        missing = err.rsplit("No module named ", 1)[-1].strip().strip("'\"")
        if missing.split(".")[0] in OPTIONAL:
            pytest.skip(f"optional dependency not installed: {missing}")

    assert proc.returncode == 0, (
        f"{script} --help exited {proc.returncode}\n\nSTDERR:\n{err}"
    )
    assert "usage:" in (proc.stdout + err).lower(), (
        f"{script} --help produced no usage text:\n{proc.stdout}\n{err}"
    )
