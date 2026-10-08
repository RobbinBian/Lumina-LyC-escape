#!/usr/bin/env python3
"""Re-measure the group-catalogue vintage-crossing test after the newgc promotion.

plot_reionization_consistency.py drops 074/111 because "25.31% (074) and 34.98%
(111) of their Ndot_int>0 rows sit on haloes with GroupLenType[:,4]==0 in the
current catalogue", and drops 106 because its catalogue had been deleted for a
rebuild. Both statements predate the 2026-08-17 newgc promotion. Re-run the
same test before lifting anything.

A halo the ion catalogue credits with ionizing photons must have at least one
star particle in the group catalogue. If gid means a different halo in the two
files, a large fraction of rows fail that.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CAT = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{:03d}_dustfree.hdf5"
# Use config.get_groupcat_path rather than formatting the name here. The
# filenames are zero-padded to three digits and a "{:d}" got snap 24 wrong.
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_groupcat_path  # noqa: E402
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)

print(f"{'snap':>5} {'z':>7} {'rows':>12} {'Ndot>0':>12} {'nostar%':>8} {'M200 mismatch':>14}  verdict",
      flush=True)
for s in SNAPS:
    try:
        with h5py.File(CAT.format(s), "r") as f:
            gid = f["gid"][:]
            nd = np.asarray(f["Ndot_int"][:], np.float64)
            m200c = np.asarray(f["M_200"][:], np.float64)
            z = float(f.attrs["Redshift"])
        with h5py.File(str(get_groupcat_path(s)), "r") as f:
            g = f["Group"]
            nstar = np.asarray(g["GroupLenType"][:, 4], np.int64)[gid]
            m200g = np.asarray(g["Group_M_Crit200"][:], np.float64)[gid]
    except Exception as e:
        print(f"{s:>5}  {type(e).__name__}: {e}", flush=True)
        continue

    live = nd > 0
    nostar = float(np.mean(nstar[live] == 0)) if live.any() else float("nan")
    rel = np.abs(m200g - m200c) / np.maximum(np.abs(m200c), 1e-30)
    mism = float(np.mean(rel > 1e-6))
    ok = (nostar < 0.01) and (mism < 1e-6)
    print(f"{s:>5} {z:7.3f} {gid.size:>12,} {int(live.sum()):>12,} "
          f"{100*nostar:>7.2f}% {100*mism:>13.4f}%  {'OK' if ok else 'CROSSED'}",
          flush=True)
