"""
Outer-loop driver: run search + composite for every tile x year.

Each tile/year is dispatched as its own subprocess. That is what keeps memory
bounded: the worker gets a clean interpreter, and exiting -- success, failure
or OOM -- releases everything before the next starts. A crash on one tile
cannot corrupt or block the rest of the run.

Notes on the previous version
-----------------------------
  * It wrapped `subprocess.run` inside a ProcessPoolExecutor, spawning two
    process layers per job for no benefit. Dispatch is I/O-bound waiting on a
    child, so a thread pool is the right primitive.
  * `[f.result() for f in as_completed(futures) if not f.result()[2]]` called
    `.result()` twice per future, so every job's outcome was inspected twice
    and the failure list could be built from a different call than the test.
  * There was no record of what failed, so a 20,000-job run that lost 300
    tiles gave you no way to retry just those.

This version writes a JSONL log of every job outcome and supports
`--retry-failed` to re-run only what did not succeed.

Usage:
    python run_pipeline.py --years 2020 2021 --workers 4
    python run_pipeline.py --skip-search --keep-30m --tile-ids R012C034
    python run_pipeline.py --retry-failed
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import geopandas as gpd

from CONFIG import LOG_DIR, TILE_GRID_PATH, YEARS

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_LOG = os.path.join(LOG_DIR, "pipeline_runs.jsonl")


def run_step(script: str, tile_id: str, year: int, extra: list, timeout: int) -> dict:
    cmd = [sys.executable, os.path.join(THIS_DIR, script),
           "--tile-id", tile_id, "--year", str(year), *extra]
    started = dt.datetime.now(dt.timezone.utc)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        ok = proc.returncode == 0
        err = "" if ok else proc.stderr[-4000:]
        code = proc.returncode
    except subprocess.TimeoutExpired:
        ok, err, code = False, f"timeout after {timeout}s", -1

    if not ok:
        print(f"[FAIL] {script} {tile_id} {year} (rc={code})\n{err}", flush=True)

    return {
        "script": script,
        "tile_id": tile_id,
        "year": year,
        "ok": ok,
        "returncode": code,
        "error": err,
        "started_utc": started.isoformat(),
        "duration_s": round((dt.datetime.now(dt.timezone.utc) - started).total_seconds(), 1),
    }


def make_ingester(years: list):
    """Return a function that writes one finished tile into the Zarr and
    deletes the GeoTIFF.

    Storage arithmetic: 776 tiles x 13 years of 100m GeoTIFFs is ~175 GB, and
    the national Zarr holding the same content is another ~175 GB. Keeping both
    is ~350 GB. Ingesting and deleting as you go keeps only the Zarr, which
    matters a lot if you also want 30m tiles anywhere (those are ~193 MB each).

    Safe to run concurrently: every tile is its own Zarr chunk, so no two
    workers ever touch the same bytes.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "step3_ingest", os.path.join(THIS_DIR, "03_compile_zarr.py")
    )
    step3 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = step3
    spec.loader.exec_module(step3)

    from CONFIG import TILE_COMPOSITE_DIR, ZARR_PATH

    if not os.path.exists(ZARR_PATH):
        raise SystemExit(
            f"--ingest needs the Zarr store to exist first.\n"
            f"Run: python 03_compile_zarr.py --init --years {years[0]} ... {years[-1]}"
        )

    import xarray as xr

    store_years = [int(v) for v in xr.open_zarr(ZARR_PATH, consolidated=True).time.values]
    missing = sorted(set(years) - set(store_years))
    if missing:
        raise SystemExit(
            f"Years {missing} are not in the store (which has {store_years}).\n"
            "Zarr regions cannot extend a dimension -- re-create the store with "
            "--overwrite covering the full year range."
        )

    def ingest(tile_id: str, year: int) -> bool:
        tif = os.path.join(TILE_COMPOSITE_DIR, f"{tile_id}_{year}.tif")
        if not os.path.exists(tif):
            return False
        try:
            step3.write_tile(store_years, tile_id, year, tif)
        except Exception as exc:  # noqa: BLE001
            print(f"[INGEST FAIL] {tile_id} {year}: {type(exc).__name__}: {exc}")
            return False
        os.remove(tif)
        return True

    return ingest, step3


def dispatch(script: str, jobs: list, workers: int, extra: list, timeout: int,
             ingest=None) -> list:
    results = []
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(RUN_LOG, "a") as log, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_step, script, t, y, extra, timeout): (t, y) for t, y in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()          # called exactly once per future
            if res["ok"] and ingest is not None:
                res["ingested"] = ingest(res["tile_id"], res["year"])
            results.append(res)
            log.write(json.dumps(res) + "\n")
            log.flush()
            if i % 50 == 0 or i == len(jobs):
                n_ok = sum(r["ok"] for r in results)
                extra_msg = ""
                if ingest is not None:
                    extra_msg = f", {sum(r.get('ingested', False) for r in results)} in cube"
                print(f"  [{script}] {i}/{len(jobs)} done, {n_ok} ok{extra_msg}", flush=True)
    return results


def load_failed(script: str) -> list:
    """Jobs whose most recent attempt for `script` failed."""
    if not os.path.exists(RUN_LOG):
        return []
    latest: dict = {}
    with open(RUN_LOG) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("script") == script:
                latest[(r["tile_id"], r["year"])] = r["ok"]
    return [k for k, ok in latest.items() if not ok]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the outer loop: search + composite per tile x year")
    ap.add_argument("--years", type=int, nargs="+", default=YEARS)
    ap.add_argument("--tile-ids", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=1,
                    help="Concurrent tile/year subprocesses. Each holds a full tile "
                         "plus its granule cache, so scale this against --max-ram-gb.")
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--skip-composite", action="store_true")
    ap.add_argument("--keep-30m", action="store_true", help="Pass --keep-30m to Step 2")
    ap.add_argument("--max-ram-gb", type=float, default=4.0, help="Passed through to Step 2")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--timeout", type=int, default=7200, help="Per-job timeout in seconds")
    ap.add_argument("--retry-failed", action="store_true",
                    help="Only re-run tile/years whose last attempt failed")
    ap.add_argument("--ingest", action="store_true",
                    help="Write each finished tile into the Zarr and DELETE the "
                         "GeoTIFF immediately. Keeps peak disk to just the cube "
                         "(~175 GB instead of ~350 GB). Requires the store to "
                         "exist: run 03_compile_zarr.py --init first.")
    ap.add_argument("--dry-run", action="store_true", help="List the jobs and exit")
    args = ap.parse_args()

    grid = gpd.read_file(TILE_GRID_PATH)
    tile_ids = args.tile_ids or list(grid["tile_id"])
    jobs = [(t, y) for t in tile_ids for y in args.years]

    composite_extra = ["--max-ram-gb", str(args.max_ram_gb)]
    if args.keep_30m:
        composite_extra.append("--keep-30m")
    if args.overwrite:
        composite_extra.append("--overwrite")

    if args.retry_failed:
        search_jobs = load_failed("01_search_stac_catalog.py")
        composite_jobs = load_failed("02_process_tile_composite.py")
        print(f"Retrying {len(search_jobs)} failed searches and "
              f"{len(composite_jobs)} failed composites")
    else:
        search_jobs = composite_jobs = jobs
        print(f"Outer loop: {len(tile_ids)} tiles x {len(args.years)} years = {len(jobs)} jobs")

    if args.dry_run:
        for t, y in composite_jobs[:20]:
            print(f"  {t} {y}")
        if len(composite_jobs) > 20:
            print(f"  ... and {len(composite_jobs) - 20} more")
        raise SystemExit(0)

    ingest_fn = step3 = None
    if args.ingest:
        ingest_fn, step3 = make_ingester(sorted(args.years))
        print("--ingest: each finished tile goes straight into the Zarr and the "
              "GeoTIFF is deleted")

    if not args.skip_search and search_jobs:
        dispatch("01_search_stac_catalog.py", search_jobs, args.workers,
                 ["--overwrite"] if args.overwrite else [], args.timeout)

    if not args.skip_composite and composite_jobs:
        results = dispatch("02_process_tile_composite.py", composite_jobs,
                           args.workers, composite_extra, args.timeout,
                           ingest=ingest_fn)
        n_ok = sum(r["ok"] for r in results)
        print(f"\nDone. {n_ok}/{len(results)} tile/year composites succeeded.")
        if args.ingest:
            n_in = sum(r.get("ingested", False) for r in results)
            print(f"{n_in}/{n_ok} written into the Zarr and their GeoTIFFs removed.")
            if n_in:
                step3._consolidate()
        if n_ok < len(results):
            print(f"Failures logged to {RUN_LOG}. Re-run with --retry-failed.")
