#!/usr/bin/env python3
"""Which snapshots still need re-running against the current group catalog?

Two independent checks per snapshot:

  runlist overlap   fraction of star-bearing gids shared with the runlist that
                    was built from the previous group catalog.  100% means the
                    group catalog behind this snapshot never changed.

  orphan fraction   rows with Ndot_int > 0 whose gid has no star particles in
                    the current group catalog.  A halo without stars emits no
                    ionizing photons, so a non-zero count proves the existing
                    COLT results were computed against a different catalog.

A snapshot is already current only if overlap is 100% AND orphans are 0.
"""

from __future__ import annotations

import os
import sys

import numpy as np

import hdf5plugin  # noqa: F401
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MIN_GAS_CELLS, MIN_STARS, get_groupcat_path  # noqa: E402

CATALOG_DIR = "/orcd/pool/008/yuanbian/LyC/catalogs"
OLD_TABLES = "/home/yuanbian/project/LyC/tables"
NEW_TABLES = "/home/yuanbian/project/LyC/tables_newgc"
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121, 126, 136)
CHUNK = 4_000_000

print(f"{'snap':>5} {'new_rl':>12} {'old_rl':>12} {'overlap':>8} {'cat_rows':>12} {'orphans':>12} {'orph%':>7} {'budget%':>8}  verdict")
for snap in SNAPS:
    gc_path = get_groupcat_path(snap)
    if not os.path.exists(gc_path):
        print(f"{snap:>5}  no group catalog at {gc_path}")
        continue

    with h5py.File(gc_path, "r") as f:
        len_type = f["Group"]["GroupLenType"][:, [0, 4]]
    nstar = len_type[:, 1]
    new_gids = np.nonzero((nstar >= MIN_STARS) & (len_type[:, 0] >= MIN_GAS_CELLS))[0].astype(np.int64)

    # Cache the freshly derived runlist so a later re-run does not repeat this.
    new_path = os.path.join(NEW_TABLES, f"runlist_snap{snap:03d}.npy")
    if not os.path.exists(new_path):
        os.makedirs(NEW_TABLES, exist_ok=True)
        tmp = new_path + ".tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, new_gids)
        os.replace(tmp, new_path)

    old_path = os.path.join(OLD_TABLES, f"runlist_snap{snap:03d}.npy")
    if os.path.exists(old_path):
        old = np.load(old_path)
        shared = np.intersect1d(new_gids, old).size
        overlap = shared / max(old.size, 1)
        old_n = old.size
    else:
        overlap, old_n = float("nan"), 0

    cat = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    if os.path.exists(cat):
        n_rows = n_orph = 0
        ndot_orph = ndot_tot = 0.0
        with h5py.File(cat, "r") as h:
            n = h["gid"].shape[0]
            for start in range(0, n, CHUNK):
                stop = min(start + CHUNK, n)
                gid = np.asarray(h["gid"][start:stop])
                ndot = np.asarray(h["Ndot_int"][start:stop], dtype=np.float64)
                emit = np.isfinite(ndot) & (ndot > 0.0)
                orph = emit & (nstar[gid] == 0)
                n_rows += stop - start
                n_orph += int(orph.sum())
                ndot_orph += float(ndot[orph].sum())
                ndot_tot += float(ndot[emit].sum())
        orph_frac = n_orph / max(n_rows, 1)
        budget_frac = ndot_orph / max(ndot_tot, 1e-30)
    else:
        n_rows, n_orph, orph_frac, budget_frac = 0, -1, float("nan"), float("nan")

    if n_orph == 0 and overlap > 0.999999:
        verdict = "ALREADY CURRENT"
    elif n_orph < 0:
        verdict = "no catalog yet"
    else:
        verdict = "NEEDS RE-RUN"
    print(
        f"{snap:>5} {new_gids.size:>12,} {old_n:>12,} {overlap:>7.2%} {n_rows:>12,} "
        f"{n_orph:>12,} {orph_frac:>6.2%} {budget_frac:>7.3%}  {verdict}",
        flush=True,
    )
