#!/usr/bin/env python3
"""Build exact backfill gid lists for every incomplete snapshot.

Definition (exhaustive, not sampled):
    backfill = (runlist - catalog_main - outside_only)  INTERSECT
               (muv gids with Ndot_bpass > 0)

The muv side catalog was computed from ALL real (non-wind) stars per FoF
group with BPASS interpolation, so "in muv with positive rate" is precisely
the population that should have produced catalog rows. Everything else in
the runlist-missing set is a legitimate skip (no real stars, or zero
ionizing rate).

Also prepares the isolated campaign layout under TABLES_BACKFILL:
    runlist_snapNNN.npy   (symlink to production runlist)
    backfill_gids_snapNNN.txt
    done_logs_pipeline_{both,dtm,dustfree}/   (empty; isolation from
        production done-logs so previously 'ok'-marked lost gids re-run)

Usage: python make_backfill_gidfiles.py
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

TABLES_DIR = Path("/home/yuanbian/project/LyC/tables")
CATALOGS_DIR = Path("/orcd/pool/008/yuanbian/LyC/catalogs")
TABLES_BACKFILL = Path("/home/yuanbian/project/LyC/tables_backfill")

# Excluded: 48/80 (no usable group-catalog source on disk),
#           86/126/136 (covered by the user's watchdog full-rerun campaign).
SNAPS = [24, 36, 57, 74, 92, 97, 111, 116, 121]


def main() -> None:
    TABLES_BACKFILL.mkdir(exist_ok=True)
    for sub in ("done_logs_pipeline_both", "done_logs_pipeline_dtm",
                "done_logs_pipeline_dustfree"):
        (TABLES_BACKFILL / sub).mkdir(exist_ok=True)

    print(f"{'snap':>5} {'runlist':>12} {'missing':>12} {'backfill':>10} {'%runlist':>9}")
    print("-" * 60)
    total = 0
    for snap in SNAPS:
        rl = np.asarray(np.load(TABLES_DIR / f"runlist_snap{snap:03d}.npy",
                                mmap_mode="r"), dtype=np.int64)
        with h5py.File(CATALOGS_DIR / f"ion_{snap:03d}_dtm.hdf5", "r") as f:
            have = np.asarray(f["gid"], dtype=np.int64)
            if "outside_only" in f:
                have = np.union1d(
                    have, np.asarray(f["outside_only/gid"], dtype=np.int64))
        missing = np.setdiff1d(rl, have)

        with h5py.File(CATALOGS_DIR / f"muv_{snap:03d}.hdf5", "r") as f:
            mg = np.asarray(f["gid"], dtype=np.int64)          # sorted
            mn = np.asarray(f["Ndot_bpass"], dtype=np.float64)
        pos = np.clip(np.searchsorted(mg, missing), 0, len(mg) - 1)
        matched = mg[pos] == missing
        ndot = np.where(matched, mn[pos], 0.0)
        backfill = np.sort(missing[ndot > 0])

        out_txt = TABLES_BACKFILL / f"backfill_gids_snap{snap:03d}.txt"
        np.savetxt(out_txt, backfill, fmt="%d")

        link = TABLES_BACKFILL / f"runlist_snap{snap:03d}.npy"
        if not link.exists():
            os.symlink(TABLES_DIR / f"runlist_snap{snap:03d}.npy", link)

        total += len(backfill)
        print(f"{snap:>5} {len(rl):>12,} {len(missing):>12,} "
              f"{len(backfill):>10,} {100*len(backfill)/len(rl):>8.3f}%")
    print("-" * 60)
    print(f"TOTAL backfill target: {total:,} halos "
          f"(x2 dust variants = {2*total:,} COLT runs)")
    print(f"[layout ready] {TABLES_BACKFILL}")


if __name__ == "__main__":
    main()
