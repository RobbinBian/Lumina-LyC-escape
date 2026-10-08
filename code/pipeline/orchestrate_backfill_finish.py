#!/usr/bin/env python3
"""Poll remaining backfill snapshots; when a snapshot's isolated done-log
covers its ENTIRE gid-file population (intersection, not raw count -- guards
against leaked/out-of-scope done-log entries like snap116's pre-fix job),
submit its append -> mstars -> corr finishing chain automatically.

Usage: nohup python3 orchestrate_backfill_finish.py > orchestrate.log 2>&1 &
"""
import glob
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parent
TDIR = Path.home() / "project/LyC/tables_backfill"
DONE_DIR = TDIR / "done_logs_pipeline_both"
POLL_SECONDS = 900

SIMPATH_OVERRIDE = {
    24: "/orcd/pool/008/yuanbian/LyC/snap024_patch",
    141: "/orcd/pool/008/yuanbian/LyC/snap141_patch",
    152: "/orcd/pool/008/yuanbian/LyC/snap152_patch",
    155: "/orcd/pool/008/yuanbian/LyC/snap155_patch",
}

# 2026-07-24 20:5x: 116/126 dropped from the watch list while their catalogs
# are being appended (concurrent chain would race the append job). They are
# already marked finished anyway. Re-add if either needs another chain.
PENDING = [111, 136, 102, 106, 141, 146, 152, 155, 158]


def covered_gids(snap: int) -> int:
    ss = f"{snap:03d}"
    gidfile = TDIR / f"backfill_gids_snap{ss}.txt"
    target = np.loadtxt(gidfile, dtype=np.int64)
    if target.ndim == 0:
        target = target.reshape(1)
    target_set = set(target.tolist())

    have = set()
    for fn in glob.glob(str(DONE_DIR / f"done_snap{ss}_*.tsv")):
        with open(fn) as f:
            for line in f:
                g = line.split("\t", 1)[0].strip()
                if g.isdigit():
                    have.add(int(g))
    n_covered = len(target_set & have)
    return n_covered, len(target_set)


def submit_chain(snap: int) -> None:
    sim = SIMPATH_OVERRIDE.get(snap)
    env_extra = f",SIMPATH={sim}" if sim else ""

    ja = subprocess.run(
        ["sbatch", "--parsable", f"--export=ALL,SNAP={snap}{env_extra}",
         "append_backfill.slurm"],
        cwd=PIPE, capture_output=True, text=True, check=True,
    ).stdout.strip()

    jb = subprocess.run(
        ["sbatch", "--parsable", f"--dependency=afterok:{ja}",
         f"--export=ALL,SNAPS={snap},VARIANTS=dtm dustfree{env_extra}",
         "recompute_mstars.slurm"],
        cwd=PIPE, capture_output=True, text=True, check=True,
    ).stdout.strip()

    jc = subprocess.run(
        ["sbatch", "--parsable", f"--dependency=afterok:{jb}",
         f"--export=ALL,SNAP={snap},DTM=both{env_extra}",
         "correct_outside_stars.slurm"],
        cwd=PIPE, capture_output=True, text=True, check=True,
    ).stdout.strip()

    print(f"[watch] snap={snap} chain submitted: append={ja} mstars={jb} corr={jc}",
          flush=True)
    (TDIR / f".finished_snap{snap}").touch()


def main() -> None:
    pending = [s for s in PENDING if not (TDIR / f".finished_snap{s}").exists()]
    skipped = [s for s in PENDING if s not in pending]
    if skipped:
        print(f"[watch] already finished, skipping: {skipped}", flush=True)
    while pending:
        still = []
        for snap in pending:
            try:
                n_covered, n_target = covered_gids(snap)
            except Exception as e:
                print(f"[watch] snap={snap} check failed: {e}", flush=True)
                still.append(snap)
                continue
            pct = 100 * n_covered / n_target if n_target else 100.0
            print(f"[watch] snap={snap} covered={n_covered:,}/{n_target:,} ({pct:.1f}%) "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
            if n_covered >= n_target:
                print(f"[watch] snap={snap} fully covered -- submitting finishing chain",
                      flush=True)
                submit_chain(snap)
            else:
                still.append(snap)
        pending = still
        if pending:
            time.sleep(POLL_SECONDS)
    print("[watch] all snapshots' finishing chains submitted.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
