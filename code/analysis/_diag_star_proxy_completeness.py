#!/usr/bin/env python3
"""Star-proxy completeness: merged catalog rows / groups with >=1 star INSIDE R200.

The runlist is NOT a usable denominator -- it counts every group with a star
particle anywhere in the FoF group (GroupLenType[:,4]), which is far larger
than the set that has stars inside R200 and therefore produces a catalog row.
Ratios of 0.5-0.8 against the runlist are normal for a COMPLETE snapshot.

The right denominator is Group_LenType_Crit200[:,4] >= 1, which is exactly the
build_ics emission-sphere criterion: r_box = RMAX_FACTOR*R200 = 2*R200 and
EMISSION_RADIUS_BBOX = 0.5, so the emission radius is R200. Using GroupLenType
instead just reproduces the runlist and tells you nothing.

This ratio is the denominator the 2026-07-24 audit used; complete snapshots
land in 0.82-1.19. Matters most for globally integrated figures (fig01b
emissivity, fig01c absorption channels) where a half-finished snapshot biases
the total low, unlike per-mass-bin medians which tolerate random thinning.
"""
import numpy as np, h5py, hdf5plugin, os, sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
from config import get_simpath
MAIN = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
SNAPS = [24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121, 126, 136]
print(f"{'snap':>5} {'variant':>9} {'cat_rows':>12} {'star_in_R200':>14} {'runlist_like':>14} {'star-proxy':>11}  verdict", flush=True)
for s in SNAPS:
    cat = f"/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{s:03d}_dustfree.hdf5"
    var = "dustfree"
    if not os.path.exists(cat):
        cat = f"/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{s:03d}_dtm.hdf5"; var = "dtm"
    if not os.path.exists(cat):
        print(f"{s:5d}  no catalog", flush=True); continue
    tab = f"{get_simpath(s)}/fof_subhalo_tab_{s:03d}.hdf5"
    if not os.path.exists(tab):
        tab = f"{MAIN}/fof_subhalo_tab_{s:03d}.hdf5"
    if not os.path.exists(tab):
        print(f"{s:5d} {var:>9}  no fof tab (broken link?)", flush=True); continue
    with h5py.File(cat, "r") as f:
        rows = int(f["M_200"].shape[0])
    with h5py.File(tab, "r") as f:
        Gin = f["Group"]["Group_LenType_Crit200"]
        Gfof = f["Group"]["GroupLenType"]
        NG = Gin.shape[0]; n_star = 0; n_fof = 0
        for a in range(0, NG, 20_000_000):
            b = min(a + 20_000_000, NG)
            n_star += int((Gin[a:b, 4] >= 1).sum())
            n_fof += int((Gfof[a:b, 4] >= 1).sum())
    r = rows / max(n_star, 1)
    v = "COMPLETE" if 0.82 <= r <= 1.19 else ("INCOMPLETE" if r < 0.82 else "high?")
    print(f"{s:5d} {var:>9} {rows:12,} {n_star:14,} {n_fof:14,} {r:11.3f}  {v}", flush=True)
