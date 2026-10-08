#!/usr/bin/env python3
"""Are snaps 126/136 actually incomplete, and by how much?

The paper says their M_halo < 1e10 dwarfs are "still incomplete, at roughly
half the expected halo count". That number came from catalog_rows/runlist_rows,
which is NOT a completeness measure on its own: the same ratio runs smoothly
from 16% at z=15 to 80% at z=4.75 for snapshots known to be complete, because
the runlist counts every FoF group with a star while the catalog only holds
those that also clear the gas-cell cut. The right test is deviation from that
trend, plus the low-mass tail shape.

126/136 live only in catalogs/ (they were never part of the newgc campaign),
and the corrfix batch covers 024-121 only, so reading them here is safe.
"""
from __future__ import annotations

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CAT_NEW = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{:03d}_dustfree.hdf5"
CAT_OLD = "/home/yuanbian/orcd/pool/LyC/catalogs/ion_{:03d}_dustfree.hdf5"
RUNLIST = "/home/yuanbian/project/LyC/tables_newgc/runlist_snap{:03d}.npy"
REF = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
LOWZ = (126, 136)

print(f"{'snap':>5} {'z':>7} {'rows':>12} {'runlist':>12} {'done%':>7} "
      f"{'maxgap':>10} {'1e8-1e9%':>9} {'<1e10 %':>8}", flush=True)
rows = {}
for s in REF + LOWZ:
    path = CAT_NEW.format(s)
    try:
        f = h5py.File(path, "r")
    except OSError:
        path = CAT_OLD.format(s)
        f = h5py.File(path, "r")
    with f:
        gid = np.asarray(f["gid"][:], np.int64)
        m200 = np.asarray(f["M_200"][:], np.float64)
        h = float(f.attrs["HubbleParam"]); z = float(f.attrs["Redshift"])
    gid.sort()
    gap = int(np.max(np.diff(gid))) - 1 if gid.size > 1 else 0
    m = m200 * 1.0e10 / h
    lo = float(np.mean((m >= 1e8) & (m < 1e9)))
    lo10 = float(np.mean(m < 1e10))
    n_rl = len(np.load(RUNLIST.format(s), mmap_mode="r"))
    pct = 100.0 * gid.size / n_rl
    rows[s] = (z, pct)
    print(f"{s:>5} {z:7.3f} {gid.size:>12,} {n_rl:>12,} {pct:>6.1f}% "
          f"{gap:>10,} {100*lo:>8.2f}% {100*lo10:>7.2f}%", flush=True)

# extrapolate the done% trend from the 14 reference snapshots to z of 126/136
zr = np.array([rows[s][0] for s in REF]); pr = np.array([rows[s][1] for s in REF])
o = np.argsort(zr)
print("\ndone% trend fitted on the 14 reference snapshots, evaluated at z(126/136):")
for s in LOWZ:
    z, pct = rows[s]
    exp = float(np.interp(z, zr[o][::-1], pr[o][::-1])) if z < zr.min() else float(np.polyval(np.polyfit(zr[o], pr[o], 2), z))
    print(f"  snap{s}  z={z:.3f}  expected ~{exp:.1f}%   measured {pct:.1f}%   "
          f"shortfall {100*(1-pct/exp):.0f}% of the expected count")
