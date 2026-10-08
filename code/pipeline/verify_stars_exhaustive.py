#!/usr/bin/env python3
"""Exhaustive, per-star verification of a catalog's stars/ attribution.

The repair (repair_stars_gid_by_pid.py) settles each block from at most
N_PROBE stars, and check_stars_integrity.py only reports an aggregate
correlation. Neither proves that every individual star sits under the right
halo. This does: it compares the gid claimed for EVERY star against the FoF
group that star actually belongs to in the snapshot.

A catalog block is a SUBSET of its group's type-4 particles (the pipeline
applies its own selection), so completeness against GroupLenType is not the
criterion. Attribution is: star particles belong to exactly one FoF group, so
if every star of a block maps to group G, the block is G's beyond doubt.

Reported per file:
  mismatch   stars whose claimed gid differs from the snapshot's answer
  orphan     catalog stars in no FoF group at all
  blocks     how many distinct blocks carry at least one bad star

Usage:
  python verify_stars_exhaustive.py --snap 80 --variant dustfree
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import get_groupcat_path, get_simpath  # noqa: E402

CATALOG_DIR = Path(os.environ.get("LYC_CATALOG_DIR",
                                 "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"))
SLAB = 40_000_000


def verify(snap: int, variant: str) -> int:
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    t0 = time.time()
    print(f"=== snap{snap:03d} {variant}", flush=True)
    with h5py.File(path, "r") as f:
        sg = np.asarray(f["stars/gid"], dtype=np.int64)
        off = np.asarray(f["stars/offset"], dtype=np.int64)
        pids = np.asarray(f["stars/particle_ids"], dtype=np.int64)
    cnt = np.diff(off)
    claimed = np.repeat(sg, cnt)
    n_star = pids.size
    print(f"  {sg.size:,} blocks, {n_star:,} stars", flush=True)

    order = np.argsort(pids, kind="stable")
    sorted_pids = pids[order]
    claimed_sorted = claimed[order]
    del claimed
    if np.any(np.diff(sorted_pids) == 0):
        dup = int((np.diff(sorted_pids) == 0).sum())
        print(f"  [WARN] {dup:,} duplicate particle_ids in catalog", flush=True)

    # non-empty FoF groups only, so zero-length groups cannot swallow a tie
    with h5py.File(get_groupcat_path(snap), "r") as g:
        offs = np.asarray(g["Group/GroupOffsetType"][:, 4], dtype=np.int64)
        lens = np.asarray(g["Group/GroupLenType"][:, 4], dtype=np.int64)
    live = lens > 0
    gid_live = np.flatnonzero(live).astype(np.int64)
    starts = offs[live]
    ends = starts + lens[live]
    del offs, lens, live
    keep = np.argsort(starts, kind="stable")
    starts, ends, gid_live = starts[keep], ends[keep], gid_live[keep]
    print(f"  {gid_live.size:,} non-empty groups", flush=True)

    found = np.zeros(n_star, dtype=bool)
    n_mismatch = 0
    bad_rows = []
    snap_path = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    with h5py.File(snap_path, "r") as s:
        ids_ds = s["PartType4/ParticleIDs"]
        n_tot = ids_ds.shape[0]
        for a in range(0, n_tot, SLAB):
            b = min(a + SLAB, n_tot)
            ids = np.asarray(ids_ds[a:b], dtype=np.int64)
            pos = np.arange(a, b, dtype=np.int64)
            gi = np.searchsorted(starts, pos, side="right") - 1
            ok_pos = (gi >= 0) & (pos < ends[np.clip(gi, 0, ends.size - 1)])
            true_gid = np.where(ok_pos, gid_live[np.clip(gi, 0, gid_live.size - 1)], -1)
            hit = np.searchsorted(sorted_pids, ids)
            in_cat = hit < n_star
            in_cat[in_cat] &= sorted_pids[hit[in_cat]] == ids[in_cat]
            in_cat &= ok_pos
            if not np.any(in_cat):
                continue
            h = hit[in_cat]
            found[h] = True
            bad = claimed_sorted[h] != true_gid[in_cat]
            if np.any(bad):
                n_mismatch += int(bad.sum())
                bad_rows.append(claimed_sorted[h[bad]])
            del ids, pos, gi, true_gid, hit
    orphan = int((~found).sum())
    n_bad_blocks = (np.unique(np.concatenate(bad_rows)).size if bad_rows else 0)
    print(f"  mismatch={n_mismatch:,}  orphan={orphan:,}  "
          f"blocks_with_bad_stars={n_bad_blocks:,}", flush=True)
    verdict = "PASS" if (n_mismatch == 0 and orphan == 0) else "FAIL"
    print(f"  [{verdict}] {time.time() - t0:.0f}s", flush=True)
    return 0 if verdict == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--variant", default="both",
                    choices=("dtm", "dustfree", "both"))
    a = ap.parse_args()
    rc = 0
    for v in (("dtm", "dustfree") if a.variant == "both" else (a.variant,)):
        rc |= verify(a.snap, v)
    return rc


if __name__ == "__main__":
    sys.exit(main())
