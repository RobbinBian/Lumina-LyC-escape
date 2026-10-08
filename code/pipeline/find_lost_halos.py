#!/usr/bin/env python
"""Find halos that are marked 'ok' in done logs but missing from partial catalog files."""
import os, sys, glob
import numpy as np
import h5py
from collections import defaultdict

DONE_DIR = "/home/yuanbian/project/LyC/tables/done_logs_pipeline_both"
PARTIAL_DTM = "/home/yuanbian/orcd/pool/LyC/catalogs/partial_snap116_dtm"
PARTIAL_DF  = "/home/yuanbian/orcd/pool/LyC/catalogs/partial_snap116_dustfree"
SNAP = 116

def load_done_log_ok_gids():
    """Load all unique GIDs with status='ok' from done logs."""
    ok_gids = set()
    pattern = os.path.join(DONE_DIR, f"done_snap{SNAP}_*.tsv")
    files = sorted(glob.glob(pattern))
    print(f"Reading {len(files)} done log files...")
    for f in files:
        with open(f) as fh:
            header = fh.readline()  # skip header
            for line in fh:
                parts = line.strip().split('\t')
                if len(parts) >= 2 and parts[0].isdigit():
                    gid = int(parts[0])
                    status = parts[1]
                    if status == 'ok':
                        ok_gids.add(gid)
                    elif status in ('skip', 'fail') and gid in ok_gids:
                        # Later status overrides - remove from ok set
                        ok_gids.discard(gid)
    return ok_gids

def load_partial_gids(partial_dir):
    """Load all GIDs from partial HDF5 files."""
    gids = set()
    files = sorted(glob.glob(os.path.join(partial_dir, "partial_*.hdf5")))
    print(f"Reading {len(files)} partial files from {os.path.basename(partial_dir)}...")
    for i, f in enumerate(files):
        if (i+1) % 5000 == 0:
            print(f"  ...{i+1}/{len(files)} files, {len(gids)} unique GIDs so far")
        try:
            with h5py.File(f, 'r') as h:
                if 'gid' in h:
                    gids.update(h['gid'][:].tolist())
        except Exception as e:
            print(f"  WARNING: failed to read {os.path.basename(f)}: {e}")
    return gids

if __name__ == "__main__":
    print("=== Finding lost halos for snap116 ===\n")

    # Step 1: Get ok GIDs from done logs
    ok_gids = load_done_log_ok_gids()
    print(f"Done log ok GIDs: {len(ok_gids):,}\n")

    # Step 2: Get GIDs from partial DTM files
    dtm_gids = load_partial_gids(PARTIAL_DTM)
    print(f"Partial DTM GIDs: {len(dtm_gids):,}\n")

    # Step 3: Get GIDs from partial dustfree files
    df_gids = load_partial_gids(PARTIAL_DF)
    print(f"Partial dustfree GIDs: {len(df_gids):,}\n")

    # Step 4: Find lost halos
    lost_dtm = ok_gids - dtm_gids
    lost_df = ok_gids - df_gids
    lost_both = lost_dtm | lost_df  # union: lost in either

    print("=== Results ===")
    print(f"OK in done log:           {len(ok_gids):>12,}")
    print(f"In partial DTM:           {len(dtm_gids):>12,}")
    print(f"In partial dustfree:      {len(df_gids):>12,}")
    print(f"Lost from DTM:            {len(lost_dtm):>12,}")
    print(f"Lost from dustfree:       {len(lost_df):>12,}")
    print(f"Lost from either:         {len(lost_both):>12,}")
    print(f"In DTM but not dustfree:  {len(dtm_gids - df_gids):>12,}")
    print(f"In dustfree but not DTM:  {len(df_gids - dtm_gids):>12,}")

    # Save lost GIDs for recovery
    if lost_both:
        outfile = os.path.join(DONE_DIR, f"lost_gids_snap{SNAP}.txt")
        with open(outfile, 'w') as f:
            for gid in sorted(lost_both):
                f.write(f"{gid}\n")
        print(f"\nSaved {len(lost_both):,} lost GIDs to {outfile}")
    else:
        print("\nNo lost halos found!")
