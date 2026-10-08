#!/usr/bin/env python3
"""
Merge stars data from partial catalog files into an existing merged catalog.

This script appends the stars/ group to an existing ion_XXX.hdf5 that was
created with --no-stars. Uses multiprocessing to read partial files in parallel.

Usage:
  python merge_stars.py --catalog ion_121_dtm.hdf5 --partial-dir partial_snap121_dtm/
  python merge_stars.py --catalog ion_121_dtm.hdf5 --partial-dir partial_snap121_dtm/ --workers 8
"""

import argparse
import glob
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import h5py
import numpy as np

STAR_FIELDS = ["Ndot_esc", "Ndot_int", "L_esc", "L_int"]


def _read_stars_from_file(args):
    """Worker: read stars data from one partial file for keeper halos only.

    Args:
        args: (filepath, keeper_gids_set)

    Returns:
        list of (gid, {field: array}) for each keeper halo with stars
    """
    filepath, keeper_gids_set = args
    results = []
    try:
        with h5py.File(filepath, "r", driver="core", backing_store=False) as f:
            if "stars" not in f or "gid" not in f["stars"]:
                return results
            sg = f["stars/gid"][:]
            stars_g = f["stars"]
            is_flat = "offset" in stars_g

            if is_flat:
                offsets_s = stars_g["offset"][:]

            for li in range(len(sg)):
                sgid = int(sg[li])
                if sgid not in keeper_gids_set:
                    continue

                data = {}
                if is_flat:
                    s, e = int(offsets_s[li]), int(offsets_s[li + 1])
                    for sf in STAR_FIELDS:
                        if sf in stars_g:
                            data[sf] = stars_g[sf][s:e]
                else:
                    hgrp = f[f"stars/{li}"]
                    for sf in STAR_FIELDS:
                        if sf in hgrp:
                            data[sf] = hgrp[sf][:]

                if data:
                    results.append((sgid, data))
    except Exception as e:
        print(f"  [WARN] Error reading {os.path.basename(filepath)}: {e}",
              flush=True)
    return results


def merge_stars(catalog_path, partial_dir, n_workers=4, verbose=True):
    """Append stars data to an existing merged catalog."""

    t0 = time.time()

    # Step 1: Read gids from merged catalog to know which halos we need
    print(f"[INFO] Reading gids from {catalog_path}...", flush=True)
    with h5py.File(catalog_path, "r") as f:
        if "stars" in f:
            print("[ERROR] Catalog already has stars/ group. Aborting.")
            return
        catalog_gids = f["gid"][:]
    keeper_set = set(catalog_gids.tolist())
    print(f"  {len(keeper_set):,} halos in catalog", flush=True)

    # Step 2: Find partial files
    parts = sorted(glob.glob(os.path.join(partial_dir, "partial_*.hdf5")))
    print(f"[INFO] Found {len(parts)} partial files in {partial_dir}", flush=True)

    # Step 3: Read stars in parallel
    print(f"[INFO] Reading stars with {n_workers} workers...", flush=True)

    # Prepare args for workers
    work_args = [(p, keeper_set) for p in parts]

    all_star_data = {}  # gid -> {field: array}
    n_done = 0
    t1 = time.time()

    with Pool(n_workers) as pool:
        for batch_results in pool.imap_unordered(_read_stars_from_file,
                                                  work_args, chunksize=20):
            for sgid, data in batch_results:
                if sgid not in all_star_data:
                    all_star_data[sgid] = data
            n_done += 1
            if verbose and n_done % 500 == 0:
                elapsed = time.time() - t1
                rate = n_done / elapsed
                eta = (len(parts) - n_done) / rate
                print(f"  {n_done}/{len(parts)} files "
                      f"({rate:.1f} files/s, ETA {eta/60:.1f} min, "
                      f"{len(all_star_data):,} star halos)", flush=True)

    t2 = time.time()
    print(f"[INFO] Read done: {len(all_star_data):,} halos with stars "
          f"in {t2-t1:.0f}s", flush=True)

    if not all_star_data:
        print("[WARN] No stars data found. Nothing to write.")
        return

    # Step 4: Sort by gid and build flat+offset arrays
    print("[INFO] Building flat+offset arrays...", flush=True)
    sorted_gids = sorted(all_star_data.keys())
    star_gid_arr = np.array(sorted_gids, dtype=np.int64)

    # Figure out which fields exist
    sample = all_star_data[sorted_gids[0]]
    fields = [sf for sf in STAR_FIELDS if sf in sample]

    nparts = [len(all_star_data[g][fields[0]]) for g in sorted_gids]
    offsets = np.zeros(len(nparts) + 1, dtype=np.int64)
    np.cumsum(nparts, out=offsets[1:])
    total_particles = int(offsets[-1])

    print(f"  {len(sorted_gids):,} halos, {total_particles:,} star particles, "
          f"fields: {fields}", flush=True)

    # Step 5: Write to HDF5
    print(f"[INFO] Writing stars to {catalog_path}...", flush=True)
    with h5py.File(catalog_path, "a") as fout:
        stars_grp = fout.create_group("stars")
        stars_grp.create_dataset("gid", data=star_gid_arr)
        stars_grp.create_dataset("offset", data=offsets)

        for sf in fields:
            print(f"  Writing stars/{sf} ({total_particles:,} values)...",
                  flush=True)
            # Pre-allocate and fill
            dtype = all_star_data[sorted_gids[0]][sf].dtype
            arr = np.empty(total_particles, dtype=dtype)
            for i, g in enumerate(sorted_gids):
                s, e = int(offsets[i]), int(offsets[i+1])
                arr[s:e] = all_star_data[g][sf]
            stars_grp.create_dataset(sf, data=arr)

        stars_grp.attrs["format"] = "flat+offset"
        stars_grp.attrs["description"] = (
            b"Flat format: stars/field[offset[i]:offset[i+1]] "
            b"gives data for halo stars/gid[i]")

    t3 = time.time()
    print(f"[DONE] Stars merged: {len(sorted_gids):,} halos, "
          f"{total_particles:,} particles in {t3-t0:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Merge stars data into existing merged catalog")
    parser.add_argument("--catalog", required=True,
                        help="Path to merged catalog HDF5 (will be modified in-place)")
    parser.add_argument("--partial-dir", required=True,
                        help="Directory with partial_*.hdf5 files")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel reader processes (default: 4)")
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    merge_stars(args.catalog, args.partial_dir,
                n_workers=args.workers, verbose=args.verbose)


if __name__ == "__main__":
    main()
