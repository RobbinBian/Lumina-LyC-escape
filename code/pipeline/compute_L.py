#!/usr/bin/env python3
"""
Step 2c: Compute angular momentum vectors for halos with IC files

Uses deTHESAN_halo from thesan_python.Project_galaxy with the
cold_baryon plateau method (auto_align=True) for stable axis determination.

Reads filtered runlist from filter_runlist (_ic.tsv), computes L for each halo,
outputs runlist_snap{XXX}_step3.tsv with columns: gid  ic_path  Lx  Ly  Lz  flag

Usage:
    # Single snapshot (all halos):
    python compute_L.py --snap 127

    # With filtered runlist from filter_runlist:
    python compute_L.py --snap 127 --input-runlist tables/runlist_snap127_ic.tsv

    # Merge partial results after array job:
    python compute_L.py --snap 127 --merge

    # As SLURM array job:
    sbatch compute_L.slurm
"""

import os
import sys
import argparse
import numpy as np
from mpire import WorkerPool

# Ensure HDF5 doesn't use file locking
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hdf5plugin  # noqa: F401 — register compression filters (LZ4/Blosc) before any HDF5 reads

from config import SIMPATH, ICS_DIR, TABLES_DIR

# Import deTHESAN_halo from thesan_python (located in ../code/ relative to this script)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesan_python.Project_galaxy import deTHESAN_halo
import thesan_python as ts


# =============================================================================
# basePath for deTHESAN_halo
# Note: SIMPATH may already resolve to .../output via symlink,
#       so do NOT blindly append "/output" here.
# =============================================================================
BASEPATH = SIMPATH


# =============================================================================
# Helper functions
# =============================================================================

def read_runlist_generic(path):
    """Read gids from first column of any TSV file (skip header)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Runlist not found: {path}")
    gids = []
    with open(path, "r") as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if parts:
                gids.append(int(parts[0]))
    return gids


def read_runlist_step1(snap, tables_dir):
    """Read step1 runlist and return list of gids."""
    path = os.path.join(tables_dir, f"runlist_snap{snap:03d}.tsv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Runlist not found: {path}")

    gids = []
    with open(path, "r") as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 1:
                gids.append(int(parts[0]))
    return gids


def compute_L_for_halo(gid, snapshot, basePath):
    """
    Compute angular momentum direction using deTHESAN_halo
    with cold_baryon plateau method.

    Returns
    -------
    Lx, Ly, Lz : float
        Unit angular momentum vector components
    flag : str
        Status flag from the plateau method
    """
    try:
        halo = deTHESAN_halo(
            gid,
            centmode="pot",
            align_with="cold_baryon",
            radius_align_min=0,
            deproject=True,
            snapshot=snapshot,
            basePath=basePath,
            boundary_correct=True,
            use_metals=False,
            auto_align=True,
        )

        if halo == "Failure":
            return 0.0, 0.0, 1.0, "failed"

        jhat = halo.properties.get("jhat", None)
        if jhat is None:
            return 0.0, 0.0, 1.0, "no_jhat"

        jhat = np.asarray(jhat, dtype=np.float64)
        norm = np.linalg.norm(jhat)

        if not np.isfinite(norm) or norm == 0:
            return 0.0, 0.0, 1.0, "invalid_jhat"

        jhat = jhat / norm

        diag = halo.properties.get("axis_diag", {})
        flag = diag.get("flag", "ok")

        return float(jhat[0]), float(jhat[1]), float(jhat[2]), flag

    except Exception as e:
        print(f"    {type(e).__name__}: {e}")
        return 0.0, 0.0, 1.0, f"error:{type(e).__name__}"


# =============================================================================
# Merge partial results
# =============================================================================

def merge_partial_results(snap, tables_dir):
    """Merge partial runlist files into final runlist_snap{XXX}_step3.tsv."""
    import glob as glob_mod

    pattern = os.path.join(tables_dir, f"runlist_snap{snap:03d}_L_part*.tsv")
    parts = sorted(glob_mod.glob(pattern))

    if not parts:
        print(f"[ERROR] No partial files found: {pattern}")
        return

    print(f"[INFO] Merging {len(parts)} partial files...")

    all_rows = {}
    n_duplicates = 0
    for p in parts:
        with open(p, "r") as f:
            f.readline()  # skip header
            for line in f:
                cols = line.strip().split("\t")
                if len(cols) >= 6:
                    gid = int(cols[0])
                    if gid in all_rows:
                        n_duplicates += 1
                        print(f"[WARN] Duplicate gid={gid} in {p}, overwriting")
                    all_rows[gid] = line.strip()
    if n_duplicates > 0:
        print(f"[WARN] Total {n_duplicates} duplicate gids found during merge")

    out_path = os.path.join(tables_dir, f"runlist_snap{snap:03d}_step3.tsv")
    with open(out_path, "w") as f:
        f.write("gid\tic_path\tLx\tLy\tLz\tflag\n")
        for gid in sorted(all_rows.keys()):
            f.write(all_rows[gid] + "\n")

    print(f"[DONE] Merged {len(all_rows)} halos -> {out_path}")

    for p in parts:
        os.remove(p)
    print(f"[INFO] Removed {len(parts)} partial files")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compute angular momentum vectors using deTHESAN_halo")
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
    parser.add_argument("--basepath", type=str, default=BASEPATH,
                        help=f"THESAN output path (default: {BASEPATH})")
    parser.add_argument("--tables-dir", type=str, default=TABLES_DIR)
    parser.add_argument("--ics-dir", type=str, default=ICS_DIR)
    parser.add_argument("--input-runlist", type=str, default=None,
                        help="Input runlist file (default: runlist_snap{XXX}.tsv from step1)")
    parser.add_argument("--merge", action="store_true",
                        help="Merge partial results instead of computing")
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    snap = args.snap

    if args.merge:
        merge_partial_results(snap, args.tables_dir)
        return

    # Read runlist (from --input-runlist or default step1 runlist)
    if args.input_runlist:
        gids = read_runlist_generic(args.input_runlist)
        print(f"[INFO] snap={snap}: {len(gids)} halos from {args.input_runlist}")
    else:
        gids = read_runlist_step1(snap, args.tables_dir)
        print(f"[INFO] snap={snap}: {len(gids)} halos in runlist")
    print(f"[INFO] basePath={args.basepath}")

    # Determine which halos to process
    if args.task_id is not None and args.num_tasks is not None:
        # Round-robin assignment for better load balancing
        gids_to_process = [gids[i] for i in range(len(gids)) if i % args.num_tasks == args.task_id]
        print(f"[INFO] Round-robin assignment: task {args.task_id}/{args.num_tasks} "
              f"-> {len(gids_to_process)} halos")
        part_label = f"task{args.task_id:04d}"
    elif args.start_idx is not None:
        # Legacy sequential assignment
        start_idx = args.start_idx
        end_idx = args.end_idx if args.end_idx is not None else len(gids)
        end_idx = min(end_idx, len(gids))
        gids_to_process = gids[start_idx:end_idx]
        print(f"[INFO] Sequential assignment: indices {start_idx} to {end_idx} "
              f"({len(gids_to_process)} halos)")
        part_label = f"{start_idx}_{end_idx}"
    else:
        # Process all halos
        gids_to_process = gids
        print(f"[INFO] Processing all {len(gids_to_process)} halos")
        part_label = "all"

    # Output partial file
    os.makedirs(args.tables_dir, exist_ok=True)
    out_path = os.path.join(
        args.tables_dir,
        f"runlist_snap{snap:03d}_L_part{part_label}.tsv")

    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    print(f"[INFO] Using {n_workers} worker processes")

    # Pre-warm lru_caches in parent process before fork().
    # Workers inherit cache state via copy-on-write, avoiding N redundant
    # HDF5 header reads (one per worker).
    print("[INFO] Pre-warming snapshot/gc caches ...")
    ts.snapshot._snap_scalars_cached(args.basepath, snap)
    ts.groupcat.loadHeader(args.basepath, snap)
    ts.write_THESAN._read_a_h_box_intscale(args.basepath, snap)
    print("[INFO] Caches warmed")

    # --- Checkpoint: load already-processed halos ---
    done_gids = set()
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            f.readline()  # skip header
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    try:
                        done_gids.add(int(parts[0]))
                    except ValueError:
                        pass
        if done_gids:
            print(f"[RESUME] Found {len(done_gids)} already-processed halos, skipping")

    gids_remaining = [g for g in gids_to_process if g not in done_gids]

    if not gids_remaining:
        print("[DONE] All halos already processed (checkpoint complete)")
        return

    print(f"[INFO] {len(gids_remaining)} halos to process"
          f" ({len(done_gids)} already done)")

    # Write header only if starting fresh
    if not done_gids:
        with open(out_path, "w") as f:
            f.write("gid\tic_path\tLx\tLy\tLz\tflag\n")

    # --- Stream results with imap (real-time output) ---
    n_total = len(gids_remaining)
    tasks = [(gid, snap, args.basepath) for gid in gids_remaining]
    flags = []
    n_ok = 0
    n_fallback = 0
    SAVE_EVERY = 100  # flush to disk every N halos

    with WorkerPool(n_jobs=n_workers) as pool:
        buf = []
        for i, (gid, (Lx, Ly, Lz, flag)) in enumerate(
                zip(gids_remaining, pool.imap(compute_L_for_halo, tasks))):
            ic_path = os.path.join(args.ics_dir, f"colt_{snap:03d}_g{gid}.hdf5")
            buf.append(f"{gid}\t{ic_path}\t{Lx}\t{Ly}\t{Lz}\t{flag}\n")
            flags.append(flag)
            if flag in ("ok", "stable_plateau"):
                n_ok += 1
            else:
                n_fallback += 1

            # Print every 100 halos
            if (i + 1) % 100 == 0 or i == n_total - 1:
                total_done = len(done_gids) + i + 1
                pct = 100.0 * total_done / len(gids_to_process)
                print(f"[{total_done}/{len(gids_to_process)} ({pct:.1f}%)] "
                      f"gid={gid:>10d}  L=[{Lx:+.4f},{Ly:+.4f},{Lz:+.4f}]  {flag}  "
                      f"ok={n_ok} fail={n_fallback}",
                      flush=True)

            # Flush buffer to disk periodically
            if len(buf) >= SAVE_EVERY or i == n_total - 1:
                with open(out_path, "a") as f:
                    f.writelines(buf)
                buf = []

    print(f"\n[DONE] snap={snap}: ok={n_ok}, fallback={n_fallback}")
    print(f"[DONE] Wrote {out_path}")

    from collections import Counter
    print("\nFlag summary:")
    for flag, count in Counter(flags).most_common():
        print(f"  {flag}: {count}")


if __name__ == "__main__":
    main()