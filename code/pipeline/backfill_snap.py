#!/usr/bin/env python3
"""
Diagnose and submit backfill tasks for a merged-but-incomplete snapshot.

Usage:
    python backfill_snap.py <snap> [--submit] [--max-tasks N]

For each snap: compares runlist vs partial unique gids, identifies missing
halos by NUM_TASKS_TOTAL=50 task slice, and optionally submits pipeline
tasks only for slices that have missing halos.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

RLBASE   = Path("/home/yuanbian/project/LyC/tables")
CATS     = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
PIPE_DIR = Path("/home/yuanbian/project/LyC/code/pipeline")
COLT_EXE = "/home/yuanbian/colt/colt_nompi"
NUM_TASKS_TOTAL = 50
MAX_TOTAL_QUEUE = 490


def queue_size():
    try:
        out = subprocess.run(
            ["squeue", "-u", "yuanbian", "-h", "-r"],
            capture_output=True, text=True, timeout=15).stdout
        return sum(1 for ln in out.strip().split("\n") if ln.strip())
    except Exception:
        return 999


def load_partial_unique_gids(pdir: Path) -> np.ndarray:
    files = list(pdir.glob("partial_*.hdf5"))
    if not files:
        return np.array([], dtype=np.int64)
    chunks = []
    for f in files:
        try:
            with h5py.File(f, "r") as hf:
                chunks.append(hf["gid"][:])
        except Exception:
            pass
    if not chunks:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(chunks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snap", type=int)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=80)
    args = ap.parse_args()

    snap = args.snap
    sp   = f"{snap:03d}"

    rl_path  = RLBASE / f"runlist_snap{sp}.npy"
    cat_path = CATS / f"ion_{sp}_dtm.hdf5"
    pdir     = CATS / f"partial_snap{sp}_dtm"

    if not rl_path.exists():
        print(f"[ERROR] runlist not found: {rl_path}"); sys.exit(1)
    if not cat_path.exists():
        print(f"[WARN] No merged catalog yet for snap{snap}.")

    rl = np.load(rl_path)
    print(f"snap{snap}: runlist = {len(rl):,}")

    if cat_path.exists():
        with h5py.File(cat_path, "r") as f:
            cat_n = len(f["gid"])
        print(f"snap{snap}: catalog = {cat_n:,} ({100*cat_n/len(rl):.1f}%)")

    if not pdir.exists():
        print(f"[ERROR] Partial dir missing: {pdir}")
        print("  → Cannot backfill. Need full rerun (delete catalog, add to watchdog).")
        sys.exit(1)

    print(f"snap{snap}: scanning partial dir {pdir} ...")
    part_gids = load_partial_unique_gids(pdir)
    print(f"snap{snap}: partial unique gids = {len(part_gids):,} ({100*len(part_gids)/len(rl):.1f}%)")

    rl_sorted  = np.sort(rl)
    missing    = rl_sorted[~np.isin(rl_sorted, part_gids)]
    print(f"snap{snap}: missing from partials = {len(missing):,}")

    if len(missing) == 0:
        print("No missing halos — backfill not needed.")
        sys.exit(0)

    # Distribute missing halos across NUM_TASKS_TOTAL slices
    # (same assignment as pipeline: gid_list[task_id::NUM_TASKS_TOTAL])
    rl_indexed = rl  # original order matters for slice assignment
    missing_set = set(missing.tolist())
    tasks_needed = []
    for tid in range(NUM_TASKS_TOTAL):
        slice_gids = rl_indexed[tid::NUM_TASKS_TOTAL]
        n_missing_in_slice = sum(1 for g in slice_gids if g in missing_set)
        if n_missing_in_slice > 0:
            tasks_needed.append((tid, n_missing_in_slice))

    print(f"\nTask slices with missing halos: {len(tasks_needed)}/{NUM_TASKS_TOTAL}")
    for tid, nm in tasks_needed:
        print(f"  task {tid:02d}: {nm:,} missing")

    # Save diagnosis
    diag_path = RLBASE / f"snap{sp}_backfill_diagnosis.txt"
    with open(diag_path, "w") as f:
        f.write(f"snap{snap} backfill diagnosis\n")
        f.write(f"runlist:         {len(rl):,}\n")
        f.write(f"partial_unique:  {len(part_gids):,}\n")
        f.write(f"missing:         {len(missing):,}\n\n")
        f.write("task_id\tn_missing\n")
        for tid, nm in tasks_needed:
            f.write(f"{tid}\t{nm}\n")
    print(f"\nDiagnosis saved: {diag_path}")

    if not args.submit:
        print("\nRun with --submit to queue backfill tasks.")
        return

    # Submit backfill: only task IDs that have missing halos
    task_ids = [tid for tid, _ in tasks_needed]
    submitted = 0
    i = 0
    while i < len(task_ids) and submitted < args.max_tasks:
        room = MAX_TOTAL_QUEUE - queue_size()
        if room <= 0:
            print(f"Queue full ({queue_size()}/{MAX_TOTAL_QUEUE}), stopping at {submitted} submitted.")
            break
        batch_size = min(room, args.max_tasks - submitted, len(task_ids) - i)
        batch = task_ids[i:i + batch_size]
        array_str = ",".join(str(t) for t in batch)
        cmd = [
            "sbatch",
            f"--job-name=ps{snap}",
            f"--export=ALL,SNAP={snap},DTM=both,NUM_TASKS_TOTAL={NUM_TASKS_TOTAL},COLT_EXE={COLT_EXE}",
            f"--array={array_str}",
            str(PIPE_DIR / "pipeline_halo.slurm"),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=PIPE_DIR)
        if result.returncode == 0:
            print(f"Submitted tasks {array_str}: {result.stdout.strip()}")
            submitted += len(batch)
        else:
            print(f"[ERROR] sbatch failed: {result.stderr.strip()}")
            break
        i += batch_size

    print(f"\nTotal submitted: {submitted}/{len(task_ids)} needed tasks.")
    if submitted < len(task_ids):
        remaining = task_ids[submitted:]
        print(f"Remaining task IDs: {remaining}")
        print(f"Re-run with --submit when queue has room.")


if __name__ == "__main__":
    main()
