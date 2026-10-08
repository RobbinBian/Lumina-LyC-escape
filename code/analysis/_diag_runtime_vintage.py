#!/usr/bin/env python3
"""Which group catalog did COLT actually run against?

A halo with no star particles produces no ionizing photons, so a catalog row
with Ndot_int > 0 whose gid has GroupLenType[:,4] == 0 in a given group
catalog proves that COLT did not run against that catalog.

This matters only for snapshots whose stored halo properties match the current
file (074, 097): there the merge used the post-swap catalog, so the COLT
results must come from the same one or the two vintages are crossed.  The
old-vintage snapshots are self-consistent by construction and are included
only as controls.
"""

import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import config  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 074 and 097 store post-swap halo properties; 121 and 092 store pre-swap ones.
SNAPS = (74, 97, 121, 92)
CHUNK = 4_000_000

print(f"{'snap':>5} {'rows':>12} {'Ndot>0':>12} {'no stars now':>13} {'frac':>8} {'budget frac':>12}")
for snap in SNAPS:
    cat = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
    if not cat.exists():
        continue
    gc_path = Path(config.get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(gc_path, "r") as f:
        nstar = f["Group"]["GroupLenType"][:, 4]

    n_rows = n_emit = n_nostar = 0
    ndot_nostar = ndot_total = 0.0
    with h5py.File(cat, "r") as h:
        n = h["gid"].shape[0]
        for start in range(0, n, CHUNK):
            stop = min(start + CHUNK, n)
            gid = np.asarray(h["gid"][start:stop])
            ndot = np.asarray(h["Ndot_int"][start:stop], dtype=np.float64)
            emit = np.isfinite(ndot) & (ndot > 0.0)
            nostar = emit & (nstar[gid] == 0)
            n_rows += stop - start
            n_emit += int(emit.sum())
            n_nostar += int(nostar.sum())
            ndot_nostar += float(ndot[nostar].sum())
            ndot_total += float(ndot[emit].sum())
    print(
        f"{snap:>5} {n_rows:>12,} {n_emit:>12,} {n_nostar:>13,} "
        f"{n_nostar / max(n_emit, 1):>7.2%} {ndot_nostar / max(ndot_total, 1e-30):>11.3%}"
    )
