#!/usr/bin/env python3
"""Is the star-proxy completeness criterion redshift-dependent?

The full sweep (_diag_star_proxy_completeness.py) timed out at snap074 but
showed a clean monotonic trend with redshift: 0.221 (z=15.0), 0.297 (z=11.9),
0.373 (z=10.0), 0.431 (z=8.9), 0.528 (z=7.5). Every one of those is below the
0.82-1.19 "complete" window, yet those snapshots are used throughout the
paper without question.

That matters because plot_global_emissivity_overview.py excludes snap086 on
exactly this statistic ("star-proxy ratio is 0.52 ... i.e. only about half
computed"). If 092/097/116/121 -- which nobody doubts -- also land well under
0.82, then 0.52 at z=6.6 is where the trend puts it, not evidence that 086 is
half-finished, and the exclusion has no support.

Runs only the snapshots needed for that comparison, so it fits in the wall
time the full sweep did not.
"""
import os
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
from config import get_simpath  # noqa: E402

MAIN = ("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/"
        "Flagship_new/output")
SNAPS = [86, 92, 97, 116, 121]

print(f"{'snap':>5} {'z':>7} {'cat_rows':>12} {'star_in_R200':>14} "
      f"{'star-proxy':>11}  verdict", flush=True)
for s in SNAPS:
    cat = f"/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{s:03d}_dustfree.hdf5"
    if not os.path.exists(cat):
        print(f"{s:5d}  no catalog", flush=True)
        continue
    tab = f"{get_simpath(s)}/fof_subhalo_tab_{s:03d}.hdf5"
    if not os.path.exists(tab):
        tab = f"{MAIN}/fof_subhalo_tab_{s:03d}.hdf5"
    with h5py.File(cat, "r") as f:
        rows = int(f["M_200"].shape[0])
        z = float(f.attrs["Redshift"])
    with h5py.File(tab, "r") as f:
        Gin = f["Group"]["Group_LenType_Crit200"]
        NG = Gin.shape[0]
        n_star = 0
        for a in range(0, NG, 20_000_000):
            b = min(a + 20_000_000, NG)
            n_star += int((Gin[a:b, 4] >= 1).sum())
    r = rows / max(n_star, 1)
    v = "COMPLETE" if 0.82 <= r <= 1.19 else ("INCOMPLETE" if r < 0.82 else "high?")
    print(f"{s:5d} {z:7.2f} {rows:12,} {n_star:14,} {r:11.3f}  {v}", flush=True)
