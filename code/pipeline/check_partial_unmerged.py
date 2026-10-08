#!/usr/bin/env python3
"""How many gids sitting in partial_snapNNN_* are NOT yet in the merged catalog?

check_dtm_dustfree.py only proves the dtm/dustfree partial sets agree with each
other -- it never checks them against the merged catalog. Leftover partial files
are ambiguous: they are either (a) stragglers computed after the merge, whose
halos are genuinely missing from the catalog, or (b) already-merged files that
were simply never cleaned up. Appending case (b) would duplicate rows, so this
must be resolved before running any append.
"""
from __future__ import annotations

import glob
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

CATS = "/orcd/pool/008/yuanbian/LyC/catalogs"


def merged_gids(snap: int, variant: str) -> np.ndarray | None:
    path = f"{CATS}/ion_{snap:03d}_{variant}.hdf5"
    try:
        with h5py.File(path, "r") as f:
            return np.asarray(f["gid"][:], dtype=np.int64)
    except Exception as exc:
        print(f"    merged {variant}: UNREADABLE ({exc})", flush=True)
        return None


def partial_gids(snap: int, variant: str) -> tuple[np.ndarray, int]:
    files = sorted(glob.glob(f"{CATS}/partial_snap{snap:03d}_{variant}/*.hdf5"))
    out = []
    for path in files:
        try:
            with h5py.File(path, "r") as f:
                if "gid" in f:
                    out.append(np.asarray(f["gid"][:], dtype=np.int64))
        except Exception:
            pass
    if not out:
        return np.empty(0, dtype=np.int64), len(files)
    return np.unique(np.concatenate(out)), len(files)


def main() -> None:
    snaps = [int(a) for a in sys.argv[1:]]
    for snap in snaps:
        print(f"\n{'=' * 60}\nsnap{snap:03d}\n{'=' * 60}", flush=True)
        for variant in ("dtm", "dustfree"):
            pg, nfiles = partial_gids(snap, variant)
            if pg.size == 0:
                print(f"  {variant}: no partial gids ({nfiles} files)", flush=True)
                continue
            mg = merged_gids(snap, variant)
            if mg is None:
                print(f"  {variant}: {pg.size:,} partial gids, merged catalog absent "
                      f"-> ALL need merging ({nfiles} files)", flush=True)
                continue
            mg_sorted = np.sort(mg)
            idx = np.searchsorted(mg_sorted, pg)
            idx = np.clip(idx, 0, mg_sorted.size - 1)
            present = mg_sorted[idx] == pg
            missing = int((~present).sum())
            dup_in_merged = int(mg.size - np.unique(mg).size)
            print(
                f"  {variant}: partial={pg.size:,} ({nfiles} files)  merged={mg.size:,}  "
                f"already_in_merged={int(present.sum()):,}  NOT_in_merged={missing:,}  "
                f"dup_rows_in_merged={dup_in_merged:,}",
                flush=True,
            )
            if missing:
                print(f"    -> needs append; sample missing gids: {pg[~present][:5].tolist()}", flush=True)
            else:
                print("    -> partials fully merged already; safe to delete, DO NOT append", flush=True)


if __name__ == "__main__":
    main()
