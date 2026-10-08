#!/usr/bin/env python3
"""Which group catalog did COLT actually run against? -- all-snapshot sweep.

Same test as _diag_runtime_vintage.py, widened to every snapshot whose stored
halo properties match the CURRENT group catalog (M_200 fingerprint ~1.0).  For
those the merge used the post-swap catalog, so the COLT results must come from
the same one or the two vintages are crossed -- which is exactly how snap 074
was caught.  A halo with no star particles emits no ionizing photons, so a row
with Ndot_int > 0 whose gid has GroupLenType[:,4] == 0 today proves COLT did
not run against today's catalog.

Reads the dust-free catalogs (paper-wide default since 2026-07-25), falling
back to the dtm variant.  Too heavy for the login node -- run under SLURM.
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
MAIN = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
SNAPS = (74, 86, 97, 102, 106, 111, 116, 126, 136)
CHUNK = 4_000_000

print(f"{'snap':>5} {'variant':>9} {'rows':>12} {'Ndot>0':>12} {'no stars now':>13} "
      f"{'frac':>8} {'budget':>9}  verdict", flush=True)
for snap in SNAPS:
    cat = CATALOG_DIR / f"ion_{snap:03d}_dustfree.hdf5"
    variant = "dustfree"
    if not cat.exists():
        cat = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
        variant = "dtm"
    if not cat.exists():
        print(f"{snap:>5}  no catalog", flush=True)
        continue

    gc_path = Path(config.get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    if not gc_path.exists():
        gc_path = Path(MAIN) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(gc_path, "r") as f:
        nstar = f["Group"]["GroupLenType"][:, 4]

    n_rows = n_emit = n_nostar = n_oob = 0
    ndot_nostar = ndot_total = 0.0
    with h5py.File(cat, "r") as h:
        n = h["gid"].shape[0]
        for start in range(0, n, CHUNK):
            stop = min(start + CHUNK, n)
            gid = np.asarray(h["gid"][start:stop], dtype=np.int64)
            ndot = np.asarray(h["Ndot_int"][start:stop], dtype=np.float64)
            emit = np.isfinite(ndot) & (ndot > 0.0)
            inb = gid < nstar.shape[0]
            n_oob += int((~inb).sum())
            nostar = emit & inb & (nstar[np.clip(gid, 0, nstar.shape[0] - 1)] == 0)
            n_rows += stop - start
            n_emit += int(emit.sum())
            n_nostar += int(nostar.sum())
            ndot_nostar += float(ndot[nostar].sum())
            ndot_total += float(ndot[emit].sum())

    frac = n_nostar / max(n_emit, 1)
    verdict = "CLEAN (COLT ran on current gc)" if frac < 0.01 else "CROSSED -- COLT ran on a DIFFERENT gc"
    print(f"{snap:>5} {variant:>9} {n_rows:>12,} {n_emit:>12,} {n_nostar:>13,} "
          f"{frac:>7.2%} {ndot_nostar / max(ndot_total, 1e-30):>8.3%}  {verdict}"
          + (f"   [oob gids: {n_oob:,}]" if n_oob else ""), flush=True)
