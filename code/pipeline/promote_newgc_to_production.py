#!/usr/bin/env python3
"""Promote catalogs_newgc snapshots into the production catalogs directory.

Same mechanism already used for 102/106: the old production file is renamed
to a backup alongside it, then the newgc file is hardlinked in, so the two
directories share one inode and no data is copied.

History: 97 and 116 were held back on 2026-08-12 because they were the only
two on the R200 M_stars aperture. That has since been undone in place by
restore_mstars_fof_aperture.py, so all thirteen now share the group-catalog
aperture and there is nothing left to exclude.

Dry run by default. Pass --apply to actually move anything.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py

PROD = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
NEWGC = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
VARIANTS = ("dtm", "dustfree")
BAK_SUFFIX = ".pre_newgc_bak"
EXCLUDE: set[int] = set()


def check_readable(path: Path) -> int:
    """Open the file and touch a row, so a truncated/mid-write file fails here."""
    with h5py.File(path, "r") as f:
        n = int(f["gid"].shape[0])
        if n:
            _ = f["gid"][max(0, n - 1):n]
            _ = f["f_esc"][max(0, n - 1):n]
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snaps", nargs="+", type=int, required=True)
    ap.add_argument("--apply", action="store_true", help="actually promote")
    args = ap.parse_args()

    plan = []
    for snap in sorted(args.snaps):
        if snap in EXCLUDE:
            print(f"[exclude] snap{snap:03d}: held back by policy (M_stars aperture)")
            continue
        for v in VARIANTS:
            src = NEWGC / f"ion_{snap:03d}_{v}.hdf5"
            dst = PROD / f"ion_{snap:03d}_{v}.hdf5"
            if not src.exists():
                print(f"[skip] snap{snap:03d} {v}: not in newgc")
                continue
            if dst.exists() and os.stat(src).st_ino == os.stat(dst).st_ino:
                print(f"[skip] snap{snap:03d} {v}: already hardlinked")
                continue
            n = check_readable(src)
            print(f"[plan] snap{snap:03d} {v}: {n:,} rows  "
                  f"{src.stat().st_size/1e9:.1f} GB -> production")
            plan.append((snap, v, src, dst, n))

    if not plan:
        print("nothing to do")
        return
    if not args.apply:
        print(f"\nDRY RUN. {len(plan)} file(s) would be promoted. Re-run with --apply.")
        return

    for snap, v, src, dst, n in plan:
        bak = dst.with_name(dst.name + BAK_SUFFIX)
        if dst.exists():
            if bak.exists():
                raise SystemExit(f"ABORT: backup already exists, refusing to clobber: {bak}")
            os.rename(dst, bak)
            print(f"[backup] {dst.name} -> {bak.name}", flush=True)
        os.link(src, dst)
        assert os.stat(src).st_ino == os.stat(dst).st_ino, "hardlink failed"
        got = check_readable(dst)
        assert got == n, f"row count changed after link: {got} != {n}"
        print(f"[promote] snap{snap:03d} {v}: {n:,} rows, inode shared", flush=True)
    print(f"\n=== promoted {len(plan)} file(s) ===")


if __name__ == "__main__":
    main()
