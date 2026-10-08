#!/usr/bin/env python3
"""Are 102/106 still structurally incomplete after the newgc rebuild?

plot_fig14_dust_comparison_summary.py records that 102 and 106 have a largest
contiguous gid gap of 15.6M and 7.5M halos against 0.13-0.95M for healthy
snapshots, with the missing block at high gid (low mass). That note predates
the 2026-08-09/17 rebuilds, and the paper's "two snapshots omitted pending
reprocessing" sentence cannot be removed unless it is now false.

Measures, per snapshot: largest contiguous gid gap, rows vs the runlist, and
the share of halos in 1e8-1e9 Msun, which is where a truncated low-mass tail
shows up.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

CAT = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{:03d}_dustfree.hdf5"
RUNLIST = "/home/yuanbian/project/LyC/tables_newgc/runlist_snap{:03d}.npy"
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)

print(f"{'snap':>5} {'z':>7} {'rows':>12} {'runlist':>12} {'done%':>6} "
      f"{'max gid gap':>12} {'1e8-1e9 %':>10} {'has Ndot_out':>12}", flush=True)
for s in SNAPS:
    try:
        with h5py.File(CAT.format(s), "r") as f:
            gid = np.asarray(f["gid"][:], np.int64)
            m200 = np.asarray(f["M_200"][:], np.float64)
            h = float(f.attrs["HubbleParam"]); z = float(f.attrs["Redshift"])
            has_out = "Ndot_outside" in f
    except Exception as e:
        print(f"{s:>5}  {type(e).__name__}: {e}", flush=True); continue

    gid.sort()
    gap = int(np.max(np.diff(gid))) - 1 if gid.size > 1 else 0
    m = m200 * 1.0e10 / h
    ok = m > 0
    lo = float(np.mean((m >= 1e8) & (m < 1e9))) if ok.any() else float("nan")
    try:
        n_rl = len(np.load(RUNLIST.format(s), mmap_mode="r"))
    except Exception:
        n_rl = 0
    pct = 100.0 * gid.size / n_rl if n_rl else float("nan")
    print(f"{s:>5} {z:7.3f} {gid.size:>12,} {n_rl:>12,} {pct:>5.1f}% "
          f"{gap:>12,} {100*lo:>9.2f}% {str(has_out):>12}", flush=True)
