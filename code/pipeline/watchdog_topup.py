#!/usr/bin/env python3
"""Watchdog for the isolated backfill campaign.

The old watchdog_daemon.slurm/watchdog.sh pair is NOT used here: it targets a
different, un-isolated SNAPS list and resubmits via pipeline_mvogelsb.slurm
(no TABLES_DIR/GID_FILE isolation), which caused a real partial-file
collision on snap146 (see memory: mvogelsb collision, 2026-07-23).

This script tops up any tracked snapshot whose running SLURM task count has
fallen below its target -- normally because a task hit the 12h time limit
and nothing resubmitted it (pipeline_halo.slurm's own auto-chain is disabled
by default, MAX_ROUNDS=1, "rely on watchdog top-up").

Safety: it NEVER blindly resubmits the full array. It determines which
array indices are currently alive by reading each running/pending task's
own log ("[INFO] snap=" line), then resubmits only the complementary
indices for a snap -- so a fresh submission can never write into the same
partial_{task_id}_*.hdf5 sequence as an already-running task for the same
snap. Always uses pipeline_halo.slurm (isolated) with TABLES_DIR set,
never pipeline_mvogelsb.slurm.

Usage: nohup python3 watchdog_topup.py >> ~/project/LyC/logs/watchdog_topup.log 2>&1 &
"""
import glob
import re
import subprocess
import time
from pathlib import Path

PIPE = Path(__file__).resolve().parent
TDIR = Path.home() / "project/LyC/tables_backfill"
LOGDIR = Path.home() / "project/LyC/logs"
COLT_EXE = "/home/yuanbian/colt/colt_nompi"
POLL_SECONDS = 900

# snap -> (target_task_count, gid_file_name_or_None, skip_phase2)
# 2026-07-26: sized so each task's slice finishes inside the 12h SLURM limit.
# The residual halos run at roughly 48/hour, i.e. ~570 per 12h task, and
# SAVE_EVERY is now 200 so work commits long before the wall clock either way.
#   136: 62,032 left  -> 45 tasks x ~1,380  (checkpoints every 200)
#   102: 135,417 left -> 40 tasks x ~3,385
#   106:  58,943 left -> 20 tasks x ~2,950
# Node exclusion (node[1431-1460]) is in pipeline_halo.slurm: tasks landing on
# node1448-1458 produced no output at all for hours.
CONFIG = {
    136: (45, "backfill_gids_resid_snap136.txt", False),
    102: (40, "backfill_gids_resid_snap102.txt", False),
    106: (20, "backfill_gids_resid_snap106.txt", False),
    # --- paused until 136/102/106 land ---
    # 141: (50, None, False),
    # 146: (50, None, False),
    # 152: (50, None, False),
    # 155: (50, None, False),
    # 158: (50, None, False),
    # 116: (1, "backfill_gids_resid_snap116.txt", True),
    # 126: (1, "backfill_gids_resid_snap126.txt", True),
}

_SNAP_RE = re.compile(r"\[INFO\] snap=(\d+)")
_ARRAY_RE = re.compile(r"array=(\d+)")


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def alive_indices_by_name(snap):
    """Alive array indices for a snap via its ps{snap} job name. Requires
    -r (no range compression) or squeue collapses e.g. "[3-34]" into one
    line. Counts PENDING tasks too (unlike log-file inspection, which can
    only see tasks that have already started and produced output)."""
    out = sh(["squeue", "-u", "yuanbian", "-h", "-r",
              "--name", f"ps{snap}", "-o", "%i"]).stdout
    idx = set()
    for line in out.splitlines():
        m = re.search(r"_(\d+)$", line.strip())
        if m:
            idx.add(int(m.group(1)))
    return idx


def all_alive_by_snap():
    """Fallback map snap -> alive indices via each task's own log file, for
    any job not (yet) using the ps{snap} naming convention. Only sees
    already-started tasks (no log yet for pure-PENDING ones)."""
    out = sh(["squeue", "-u", "yuanbian", "-h", "-r", "-o", "%i"]).stdout
    by_snap = {}
    for line in out.splitlines():
        line = line.strip()
        m = re.match(r"(\d+)_(\d+)$", line)
        if not m:
            continue
        jobid, arr_idx = m.group(1), m.group(2)
        log = LOGDIR / f"pipeline_{jobid}_{arr_idx}.out"
        if not log.exists():
            continue
        try:
            with open(log, errors="ignore") as f:
                head = "".join(f.readline() for _ in range(15))
        except OSError:
            continue
        sm = _SNAP_RE.search(head)
        am = _ARRAY_RE.search(head)
        if not sm or not am:
            continue
        snap = int(sm.group(1))
        idx = int(am.group(1))
        by_snap.setdefault(snap, set()).add(idx)
    return by_snap


def missing_ranges(alive, total):
    missing = sorted(set(range(total)) - alive)
    if not missing:
        return None
    ranges = []
    start = prev = None
    for x in missing:
        if start is None:
            start = prev = x
        elif x == prev + 1:
            prev = x
        else:
            ranges.append((start, prev))
            start = prev = x
    ranges.append((start, prev))
    return ",".join(f"{a}-{b}" if a != b else f"{a}" for a, b in ranges)


def top_up(snap, target, gid_file, skip_phase2, alive):
    if len(alive) >= target:
        return
    arr = missing_ranges(alive, target)
    if arr is None:
        return
    export = (f"ALL,SNAP={snap},DTM=both,COLT_EXE={COLT_EXE},"
              f"TABLES_DIR={TDIR},NUM_TASKS_TOTAL={target}")
    if gid_file:
        export += f",GID_FILE={TDIR / gid_file}"
    if skip_phase2:
        export += ",SKIP_PHASE2=1"
    r = sh(["sbatch", "--parsable", f"--job-name=ps{snap}",
            f"--array={arr}", f"--export={export}", "pipeline_halo.slurm"])
    jid = r.stdout.strip()
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    if r.returncode != 0:
        print(f"[{ts}] snap={snap}: sbatch FAILED: {r.stderr.strip()}", flush=True)
        return
    print(f"[{ts}] snap={snap}: alive={len(alive)}/{target}, "
          f"topped up array={arr} -> job {jid}", flush=True)


def main():
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] watchdog_topup starting, "
          f"tracking {sorted(CONFIG)}", flush=True)
    while True:
        by_snap_log = all_alive_by_snap()
        for snap, (target, gid_file, skip_phase2) in CONFIG.items():
            if (TDIR / f".finished_snap{snap}").exists():
                continue
            # Union of both signals: ps{snap}-named tasks (catches PENDING
            # ones too) and log-file-detected tasks (catches anything not
            # using that name, e.g. still-running pre-rename jobs).
            alive = alive_indices_by_name(snap) | by_snap_log.get(snap, set())
            try:
                top_up(snap, target, gid_file, skip_phase2, alive)
            except Exception as e:
                print(f"[ERROR] snap={snap}: {e}", flush=True)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
