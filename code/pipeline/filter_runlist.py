#!/usr/bin/env python3
"""
Step 2b: Filter runlist to only include halos with existing IC files.

After step2 (build ICs), many halos are skipped because they have no stars
within the COLT emission sphere. This script creates a filtered runlist
containing only halos that have IC files, for use by step2c (compute L).

Usage:
    python filter_runlist.py --snap 121
"""

import os
import sys
import argparse

try:
    from pipeline.config import ICS_DIR, TABLES_DIR
except ImportError:
    from config import ICS_DIR, TABLES_DIR


def scan_ic_gids(ics_dir: str, snap: int) -> set:
    """Scan ICS_DIR once and return set of gids with existing IC files."""
    prefix = f"colt_{snap:03d}_g"
    suffix = ".hdf5"
    gids = set()

    try:
        with os.scandir(ics_dir) as it:
            for entry in it:
                name = entry.name
                if name.startswith(prefix) and name.endswith(suffix):
                    try:
                        gid = int(name[len(prefix):-len(suffix)])
                        gids.add(gid)
                    except ValueError:
                        continue
    except FileNotFoundError:
        print(f"[ERROR] ICS directory not found: {ics_dir}")
        sys.exit(1)

    return gids


def main():
    parser = argparse.ArgumentParser(
        description="Filter runlist to halos with existing IC files")
    parser.add_argument("--snap", type=int, required=True,
                        help="Snapshot number")
    parser.add_argument("--ics-dir", type=str, default=ICS_DIR,
                        help=f"IC files directory (default: {ICS_DIR})")
    parser.add_argument("--tables-dir", type=str, default=TABLES_DIR,
                        help=f"Tables directory (default: {TABLES_DIR})")
    args = parser.parse_args()

    snap = args.snap

    # 1. Scan ICS_DIR for existing IC files (single directory read)
    print(f"[INFO] Scanning IC files in {args.ics_dir} ...")
    ic_gids = scan_ic_gids(args.ics_dir, snap)
    print(f"[INFO] Found {len(ic_gids)} IC files for snap {snap:03d}")

    if len(ic_gids) == 0:
        print("[WARN] No IC files found! Check if step2 completed successfully.")

    # 2. Read step1 runlist (gid-only) and filter to halos with IC files
    input_path = os.path.join(args.tables_dir, f"runlist_snap{snap:03d}.tsv")
    if not os.path.exists(input_path):
        print(f"[ERROR] Input runlist not found: {input_path}")
        sys.exit(1)

    # 3. Filter and write _ic.tsv (gid + ic_path for step2c)
    output_path = os.path.join(args.tables_dir, f"runlist_snap{snap:03d}_ic.tsv")

    n_total = 0
    n_kept = 0
    with open(input_path, "r") as fin, open(output_path, "w") as fout:
        fin.readline()  # skip input header
        fout.write("gid\tic_path\n")
        for line in fin:
            n_total += 1
            parts = line.strip().split("\t", 2)
            gid = int(parts[0])
            if gid in ic_gids:
                ic_path = os.path.join(args.ics_dir, f"colt_{snap:03d}_g{gid}.hdf5")
                fout.write(f"{gid}\t{ic_path}\n")
                n_kept += 1

    pct = 100.0 * n_kept / n_total if n_total > 0 else 0
    print(f"[DONE] Filtered: {n_kept}/{n_total} halos have IC files ({pct:.1f}%)")
    print(f"[DONE] Output: {output_path}")


if __name__ == "__main__":
    main()