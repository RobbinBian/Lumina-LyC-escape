#!/usr/bin/env python3
"""
Step 2: Build COLT IC files for selected halos

Reads runlist from Step 1 and generates COLT input HDF5 files.
Can be run as a SLURM array job for parallel processing.

Usage:
    # Single snapshot, all halos:
    python build_ics.py --snap 127

    # Single snapshot, specific range (for array jobs):
    python build_ics.py --snap 127 --start-idx 0 --end-idx 100

    # As SLURM array job:
    sbatch build_ics.slurm
"""

import os
import sys
import argparse
import traceback
from mpire import WorkerPool

# Ensure HDF5 doesn't use file locking (important for parallel access)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import hdf5plugin  # noqa: F401 — register compression filters (LZ4/Blosc) before any HDF5 reads
import h5py

# Must match COLT config: emission_radius_bbox: 0.5
# emission_radius = EMISSION_RADIUS_BBOX * r_box, where r_box = rmax_factor * R200
# For rmax_factor=2.0: emission_radius = 0.5 * 2*R200 = R200
EMISSION_RADIUS_BBOX = 0.5

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from pipeline.config import (
        SIMPATH, ICS_DIR, TABLES_DIR, LOGS_DIR,
        RMAX_FACTOR, SNAP_MIN, SNAP_MAX
    )
except ImportError:
    from config import (
        SIMPATH, ICS_DIR, TABLES_DIR, LOGS_DIR,
        RMAX_FACTOR, SNAP_MIN, SNAP_MAX
    )

# Import the IC builder from thesan_python package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))
from thesan_python import colt_thesan

try:
    from pipeline.config import get_ic_path
except ImportError:
    from config import get_ic_path


def _has_stars_in_emission_sphere(ic_path: str) -> bool:
    """Return True if any stars lie within the COLT emission sphere.

    The IC stores r_box = rmax_factor * R200 (in cm).
    COLT's emission_radius = EMISSION_RADIUS_BBOX * r_box = R200 (for rmax_factor=2).
    Stars outside this radius contribute zero photons and cause COLT to abort.
    """
    try:
        with h5py.File(ic_path, "r") as f:
            n_stars = int(f.attrs.get("n_stars", 0))
            if n_stars == 0:
                return False
            r_box = float(f.attrs["r_box"])           # rmax_factor * R200, in cm
            emission_r = EMISSION_RADIUS_BBOX * r_box  # = R200 (in cm)
            r_star = f["r_star"][:]                    # (n_stars, 3) cm, relative to center
            return bool(np.any(np.linalg.norm(r_star, axis=1) < emission_r))
    except Exception as e:
        print(f"[WARN] Failed to check emission sphere for {ic_path}: {e}")
        return False


def _build_ic_worker(simpath, snap, gid, ics_dir, rmax_factor):
    """Worker function for mpire pool."""
    try:
        result = build_ic_for_halo(simpath, snap, gid, ics_dir, rmax_factor, verbose=False)
        if result is None:
            return ('skip', gid, None)
        else:
            return ('ok', gid, None)
    except Exception as e:
        etype = type(e).__name__
        emsg = str(e).replace('\n', ' ')[:300]
        return ('fail', gid, (etype, emsg))


def read_runlist(snap: int, tables_dir: str):
    """Read runlist TSV and return list of gids."""
    path = os.path.join(tables_dir, f"runlist_snap{snap:03d}.tsv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Runlist not found: {path}")

    gids = []
    with open(path, "r") as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 1:
                gids.append(int(parts[0]))
    return gids


def build_ic_for_halo(simpath: str, snap: int, gid: int, ics_dir: str,
                      rmax_factor: float = 2.0, verbose: bool = True,
                      reader=None):
    """
    Build COLT IC file for a single halo.

    Parameters
    ----------
    reader : snapshot.SnapReader or None
        If provided, use persistent HDF5 file handles for I/O.

    Returns:
        str or None: Path to IC file if successful, None if skipped (no stars)
    """
    # Check if already exists in snap subdir
    ic_path = get_ic_path(ics_dir, snap, gid)
    if os.path.exists(ic_path):
        try:
            with h5py.File(ic_path, "r") as f:
                n_stars = int(f.attrs.get("n_stars", 0))
            if n_stars == 0:
                # Empty IC — remove and rebuild
                os.remove(ic_path)
                if verbose:
                    print(f"[CLEAN] Removed empty IC: {ic_path}")
            elif _has_stars_in_emission_sphere(ic_path):
                if verbose:
                    print(f"[SKIP] IC exists with n_stars={n_stars}: {ic_path}")
                return ic_path
            else:
                # Stars exist but all outside emission sphere — COLT would abort
                os.remove(ic_path)
                if verbose:
                    print(f"[SKIP] IC removed: no stars within emission sphere (n_stars={n_stars}): {ic_path}")
                return None
        except Exception:
            # Corrupted file, remove and rebuild
            try:
                os.remove(ic_path)
            except:
                pass

    # Build IC using thesan_python.colt_thesan
    out_tag = f"{snap:03d}_g{gid}"

    result = colt_thesan.build_colt_ic(
        basePath=simpath,
        snap=snap,
        gid=gid,
        mode="halo",
        rmax_factor=rmax_factor,
        out_dir=os.path.dirname(ics_dir),  # build_colt_ic adds /ics
        out_tag=out_tag,
        reader=reader,
        verbose=verbose
    )

    if result is None:
        return None

    # Move from flat ics/ to snap subdir ics/snap{snap:03d}/
    dest = get_ic_path(ics_dir, snap, gid)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    os.rename(result, dest)

    return dest


def main():
    parser = argparse.ArgumentParser(description="Build COLT IC files")
    parser.add_argument("--snap", type=int, required=True,
                        help="Snapshot number")
    parser.add_argument("--task-id", type=int, default=None,
                        help="Task ID for round-robin assignment (0-indexed)")
    parser.add_argument("--num-tasks", type=int, default=None,
                        help="Total number of tasks for round-robin assignment")
    parser.add_argument("--start-idx", type=int, default=None,
                        help="[DEPRECATED] Start index in runlist")
    parser.add_argument("--end-idx", type=int, default=None,
                        help="[DEPRECATED] End index in runlist")
    parser.add_argument("--simpath", type=str, default=SIMPATH)
    parser.add_argument("--ics-dir", type=str, default=ICS_DIR)
    parser.add_argument("--tables-dir", type=str, default=TABLES_DIR)
    parser.add_argument("--rmax-factor", type=float, default=RMAX_FACTOR)
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    snap = args.snap

    # Read runlist
    gids = read_runlist(snap, args.tables_dir)
    print(f"[INFO] snap={snap}: {len(gids)} halos in runlist")

    # Determine which halos to process
    if args.task_id is not None and args.num_tasks is not None:
        # Block-cyclic: blocks of 1000 halos cycled across tasks.
        # Preserves I/O locality within blocks, balances load across tasks.
        BLOCK_SIZE = 1000
        n_blocks = (len(gids) + BLOCK_SIZE - 1) // BLOCK_SIZE
        gids_to_process = []
        for b in range(args.task_id, n_blocks, args.num_tasks):
            block_start = b * BLOCK_SIZE
            block_end = min(block_start + BLOCK_SIZE, len(gids))
            gids_to_process.extend(gids[block_start:block_end])
        print(f"[INFO] Block-cyclic assignment: task {args.task_id}/{args.num_tasks} -> {len(gids_to_process)} halos")
    elif args.start_idx is not None:
        # Legacy sequential assignment
        start_idx = args.start_idx
        end_idx = args.end_idx if args.end_idx is not None else len(gids)
        end_idx = min(end_idx, len(gids))
        gids_to_process = gids[start_idx:end_idx]
        print(f"[INFO] Sequential assignment: indices {start_idx} to {end_idx} ({len(gids_to_process)} halos)")
    else:
        # Process all halos
        gids_to_process = gids
        print(f"[INFO] Processing all {len(gids_to_process)} halos")

    # Read done logs to skip already-processed halos (ok/skip in previous runs)
    # Each SLURM task writes its own done log to avoid concurrent write corruption
    import glob
    done_log_dir = os.path.join(args.tables_dir, "done_logs")
    os.makedirs(done_log_dir, exist_ok=True)
    done_gids = set()
    for done_file in glob.glob(os.path.join(done_log_dir, f"done_snap{snap:03d}_*.tsv")):
        with open(done_file, "r") as f:
            f.readline()  # skip header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    try:
                        done_gids.add(int(parts[0]))
                    except ValueError:
                        continue
    if done_gids:
        n_before = len(gids_to_process)
        gids_to_process = [g for g in gids_to_process if g not in done_gids]
        print(f"[INFO] Done logs: {len(done_gids)} already processed, "
              f"{n_before} -> {len(gids_to_process)} remaining")

    # Per-task done log (task_id in filename prevents concurrent writes)
    task_id = args.task_id if args.task_id is not None else 0
    done_log = os.path.join(done_log_dir, f"done_snap{snap:03d}_{task_id:04d}.tsv")

    # Pre-create output directories once (not per-worker)
    os.makedirs(args.ics_dir, exist_ok=True)

    # Setup logging
    os.makedirs(LOGS_DIR, exist_ok=True)
    fail_log = os.path.join(LOGS_DIR, f"build_ic_failures_snap{snap:03d}.tsv")

    if not os.path.exists(fail_log):
        with open(fail_log, "w") as f:
            f.write("gid\tsnap\texception_type\texception_msg\n")

    # Process halos
    n_ok = 0
    n_skip = 0
    n_fail = 0
    failures = []

    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    print(f"[INFO] Using {n_workers} worker processes")

    # Pre-warm lru_caches in parent process before fork().
    # Workers inherit cache state via copy-on-write, avoiding N redundant
    # HDF5 header reads (one per worker).
    import thesan_python as ts
    print("[INFO] Pre-warming snapshot/gc caches ...")
    ts.snapshot._snap_scalars_cached(args.simpath, snap)
    ts.groupcat.loadHeader(args.simpath, snap)
    snap_path = ts.snapshot.snapPath(args.simpath, snap)
    colt_thesan._get_cosmology_and_units(args.simpath, snap)
    colt_thesan._available_optional_gas_fields(snap_path)
    print("[INFO] Caches warmed")

    n_total = len(gids_to_process)
    tasks = [(args.simpath, snap, gid, args.ics_dir, args.rmax_factor)
             for gid in gids_to_process]

    # Open done log for appending (create with header if new)
    if not os.path.exists(done_log):
        with open(done_log, "w") as f:
            f.write("gid\tstatus\n")
    done_fp = open(done_log, "a")

    with WorkerPool(n_jobs=n_workers) as pool:
        for i, (status, gid, err) in enumerate(pool.imap(_build_ic_worker, tasks)):
            if status == 'ok':
                n_ok += 1
                done_fp.write(f"{gid}\tok\n")
                done_fp.flush()
            elif status == 'skip':
                n_skip += 1
                done_fp.write(f"{gid}\tskip\n")
                done_fp.flush()
            else:
                n_fail += 1
                failures.append((gid, err[0], err[1]))

            # Print every 100 halos
            if (i + 1) % 100 == 0 or i == n_total - 1:
                pct = 100.0 * (i + 1) / n_total
                detail = ""
                if status == 'fail':
                    detail = f"  {err[0]}: {err[1][:80]}"
                print(f"[{i+1}/{n_total} ({pct:.1f}%)] "
                      f"gid={gid:>10d}  {status:4s}{detail}  "
                      f"(ok={n_ok} skip={n_skip} fail={n_fail})",
                      flush=True)

    done_fp.close()

    if failures:
        with open(fail_log, "a") as f:
            for gid, etype, emsg in failures:
                f.write(f"{gid}\t{snap}\t{etype}\t{emsg}\n")

    print(f"\n[DONE] snap={snap}: ok={n_ok}, skip={n_skip}, fail={n_fail}")
    print(f"[DONE] Failure log: {fail_log}")


if __name__ == "__main__":
    main()