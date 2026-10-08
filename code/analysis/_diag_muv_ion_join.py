#!/usr/bin/env python3
"""Are the muv_*.hdf5 UV luminosities still joinable to the ion_* catalogs?

plot_muv_xiion_observational_axis.py joins per-FoF 1500A luminosities from
muv_{snap}.hdf5 to the escape catalog ion_{snap}_dustfree.hdf5 by gid, and
plot_muv_budget_truncation.py (fig20) consumes the result. fig20 carries
BAD_MUV_SNAPS = (80, 86, 97, 102, 106, 116, 126, 136), whose stated signature
is "a ~5-15x offset in mean Ndot_int at fixed M_UV, i.e. Ndot_int and L_1500
disagree for these snapshots on the ion-catalog side of the gid join".

That list predates the 2026-08-13/14 newgc promotion, and the muv files were
all written 2026-08-08, i.e. against the OLD group catalog. gid is the FoF
group index, so if the group catalog vintage changed under them, gid N in
muv_* and gid N in ion_* need not be the same halo at all.

Direct test: both files carry an intrinsic BPASS ionizing photon rate for the
same halo, Ndot_bpass in muv_* and Ndot_int in ion_*. On a correct join they
must agree closely. The median ratio and the scatter therefore measure the
join, independently of any M_UV binning.
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CAT = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-08-20: muv_*.hdf5 now lives under catalogs_newgc alongside the ion
# catalogs, so both come from the same directory.
MUV = CAT
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
CHUNK = 4_000_000

print(f"{'snap':>5} {'z':>7} {'matched':>12} {'med ratio':>10} {'p16':>8} {'p84':>8} "
      f"{'>2x frac':>9}  verdict", flush=True)
for snap in SNAPS:
    ion = CAT / f"ion_{snap:03d}_dustfree.hdf5"
    muv = MUV / f"muv_{snap:03d}.hdf5"
    if not ion.exists() or not muv.exists():
        print(f"{snap:>5}  missing input", flush=True)
        continue

    with h5py.File(muv, "r") as f:
        mgid = np.asarray(f["gid"][:], dtype=np.int64)
        mnd = np.asarray(f["Ndot_bpass"][:], dtype=np.float64)
        z = float(f.attrs["Redshift"])
    n = int(mgid.max()) + 1 if mgid.size else 0
    lut = np.full(n, np.nan, dtype=np.float64)
    ok = (mgid >= 0) & np.isfinite(mnd) & (mnd > 0)
    lut[mgid[ok]] = mnd[ok]

    ratios = []
    with h5py.File(ion, "r") as f:
        total = int(f["gid"].shape[0])
        for s0 in range(0, total, CHUNK):
            s1 = min(s0 + CHUNK, total)
            g = np.asarray(f["gid"][s0:s1], dtype=np.int64)
            nd = np.asarray(f["Ndot_int"][s0:s1], dtype=np.float64)
            m = (g >= 0) & (g < n) & np.isfinite(nd) & (nd > 0)
            if not m.any():
                continue
            ref = lut[g[m]]
            good = np.isfinite(ref) & (ref > 0)
            if good.any():
                ratios.append(nd[m][good] / ref[good])
    if not ratios:
        print(f"{snap:>5} {z:7.2f}  no overlap", flush=True)
        continue
    r = np.concatenate(ratios)
    med = float(np.median(r))
    p16, p84 = float(np.percentile(r, 16)), float(np.percentile(r, 84))
    bad = float(np.mean((r > 2.0) | (r < 0.5)))
    verdict = "OK (join consistent)" if 0.8 <= med <= 1.25 and bad < 0.05 \
        else "BROKEN JOIN"
    print(f"{snap:>5} {z:7.2f} {r.size:12,} {med:10.3f} {p16:8.3f} {p84:8.3f} "
          f"{bad:9.2%}  {verdict}", flush=True)
