#!/usr/bin/env python3
"""Test whether snap 074's merged catalog is aligned with the group catalog it
currently points at.

The catalog keeps both `M_stars` (recomputed from PartType4 particles) and
`M_stars_groupcat_original` (whatever GroupMassType[:,4] said when the merge
ran).  Comparing the latter against the current file's GroupMassType[:,4] at
the same gid is a direct fingerprint: if the file behind the path changed, the
stored copy and the live value will disagree.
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

CAT = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_074_dtm.hdf5")
SNAP = 74
CHUNK = 2_000_000
RNG = np.random.default_rng(12345)

with h5py.File(CAT, "r") as h:
    print("catalog datasets:", sorted(h.keys()))
    n = h["Ndot_int"].shape[0]
    bad_rows = []
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        m = np.asarray(h["M_200"][s:e], dtype=np.float64)
        bad = ~(np.isfinite(m) & (m > 0.0))
        if bad.any():
            bad_rows.append(np.nonzero(bad)[0] + s)
    bad_rows = np.concatenate(bad_rows)
    good_rows = np.setdiff1d(RNG.choice(n, size=200_000, replace=False), bad_rows)[:100_000]
    good_rows.sort()

    def grab(rows):
        out = {}
        for name in ("gid", "M_200", "M_gas", "M_stars", "M_stars_groupcat_original", "Ndot_int", "subhalo_id"):
            if name in h:
                out[name] = np.asarray(h[name][:][rows])
        return out

    bad = grab(bad_rows)
    good = grab(good_rows)

print(f"\nbad rows: {bad_rows.size:,}   good sample: {good_rows.size:,}")

simpath = config.get_simpath(SNAP)
gc_path = Path(simpath) / f"fof_subhalo_tab_{SNAP:03d}.hdf5"
print(f"group catalog: {gc_path}  ->  {gc_path.resolve()}")

with h5py.File(gc_path, "r") as f:
    grp = f["Group"]
    n_groups = grp["GroupLenType"].shape[0]
    print(f"N_groups = {n_groups:,}")
    m200_all = grp["Group_M_Crit200"][:]
    mtype_all = grp["GroupMassType"][:]
    nstar_all = grp["GroupLenType"][:, 4]

for tag, d in (("BAD", bad), ("GOOD", good)):
    gid = d["gid"]
    live_m200 = m200_all[gid]
    live_mgas = mtype_all[gid, 0]
    live_mstar = mtype_all[gid, 4]
    live_nstar = nstar_all[gid]
    print(f"\n=== {tag} rows (n={gid.size:,}) ===")
    print(f"  catalog M_200 == live Group_M_Crit200 : {np.isclose(d['M_200'], live_m200, rtol=1e-6, atol=0).sum():,} / {gid.size:,}")
    print(f"  catalog M_gas == live GroupMassType[:,0]: {np.isclose(d['M_gas'], live_mgas, rtol=1e-6, atol=0).sum():,} / {gid.size:,}")
    if "M_stars_groupcat_original" in d:
        orig = d["M_stars_groupcat_original"]
        print(f"  catalog M_stars_groupcat_original == live GroupMassType[:,4]: "
              f"{np.isclose(orig, live_mstar, rtol=1e-6, atol=0).sum():,} / {gid.size:,}")
        print(f"    stored orig  : n_zero={(orig == 0).sum():,}  median_nonzero={np.median(orig[orig>0]) if (orig>0).any() else float('nan'):.6g}")
        print(f"    live  value  : n_zero={(live_mstar == 0).sum():,}  median_nonzero={np.median(live_mstar[live_mstar>0]) if (live_mstar>0).any() else float('nan'):.6g}")
    print(f"  live GroupLenType[:,4] > 0: {(live_nstar > 0).sum():,} / {gid.size:,}")
    print(f"  catalog M_stars (particle-based) > 0: {(d['M_stars'] > 0).sum():,} / {gid.size:,}")
    print(f"  catalog Ndot_int > 0: {(d['Ndot_int'] > 0).sum():,} / {gid.size:,}")

# Where do the bad gids sit relative to the refill campaign?
refill_path = Path("/home/yuanbian/project/LyC/tables_newgc/snap074_refill_gids.txt")
if refill_path.exists():
    refill = np.loadtxt(refill_path, dtype=np.int64)
    inref = np.isin(bad["gid"], refill)
    print(f"\n=== refill list ({refill.size:,} gids, built 2026-05-28) ===")
    print(f"  bad gids that are in the refill list: {inref.sum():,} / {bad['gid'].size:,}")
    print(f"  refill gids that are bad rows:        {np.isin(refill, bad['gid']).sum():,} / {refill.size:,}")
    live_nstar_ref = nstar_all[refill[refill < n_groups]]
    print(f"  refill gids with live GroupLenType[:,4] == 0: {(live_nstar_ref == 0).sum():,} / {refill.size:,}")

# Control: how often are zero-M_Crit200 groups with stars present in the runlist?
rl = np.load(f"/home/yuanbian/project/LyC/tables_newgc/runlist_snap{SNAP:03d}.npy")
print(f"\n=== runlist ({rl.size:,} gids, built 2026-05-05) ===")
print(f"  max gid = {rl.max():,}  (N_groups-1 = {n_groups-1:,})")
rl_nstar = nstar_all[rl]
print(f"  runlist gids with live GroupLenType[:,4] == 0: {(rl_nstar == 0).sum():,} ({100*(rl_nstar==0).mean():.2f}%)")
print(f"  all groups with GroupLenType[:,4] > 0: {(nstar_all > 0).sum():,} / {n_groups:,}")
print(f"  ... of those, how many are in the runlist: {np.isin(np.nonzero(nstar_all > 0)[0], rl).sum():,}")
