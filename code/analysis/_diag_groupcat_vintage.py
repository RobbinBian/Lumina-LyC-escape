#!/usr/bin/env python3
"""Control test: is snap 074 unique in having a stale groupcat vintage?

`M_stars_groupcat_original` preserves GroupMassType[:,4] as it was when the
halo properties were first attached.  If the file behind the simpath has since
been replaced, the stored copy and the live value disagree.  Run the same
comparison on several snapshots: a mismatch confined to 074 means that
snapshot's group catalog was swapped; a mismatch everywhere means the stored
field simply is not GroupMassType[:,4] and there is nothing to see.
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
SNAPS = (36, 57, 74, 92, 97, 121)
N_SAMPLE = 200_000
RNG = np.random.default_rng(7)

print(f"{'snap':>5} {'N_rows':>12} {'sampled':>9} {'M200 ok':>9} {'Mgas ok':>9} {'Mstar_orig ok':>14}  groupcat")
for snap in SNAPS:
    cat = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
    if not cat.exists():
        continue
    with h5py.File(cat, "r") as h:
        if "M_stars_groupcat_original" not in h:
            print(f"{snap:>5} -- no M_stars_groupcat_original field")
            continue
        n = h["gid"].shape[0]
        rows = np.sort(RNG.choice(n, size=min(N_SAMPLE, n), replace=False))
        gid = np.asarray(h["gid"][:][rows])
        m200 = np.asarray(h["M_200"][:][rows])
        mgas = np.asarray(h["M_gas"][:][rows])
        morig = np.asarray(h["M_stars_groupcat_original"][:][rows])

    gc_path = Path(config.get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    order = np.argsort(gid)
    gid_sorted = gid[order]
    with h5py.File(gc_path, "r") as f:
        grp = f["Group"]
        live_m200 = grp["Group_M_Crit200"][:][gid_sorted]
        live_mtype = grp["GroupMassType"][:, [0, 4]][gid_sorted]
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    live_m200 = live_m200[inv]
    live_mgas = live_mtype[inv, 0]
    live_mstar = live_mtype[inv, 1]

    ok_m200 = np.isclose(m200, live_m200, rtol=1e-6, atol=0).mean()
    ok_mgas = np.isclose(mgas, live_mgas, rtol=1e-6, atol=0).mean()
    ok_morig = np.isclose(morig, live_mstar, rtol=1e-6, atol=0).mean()
    target = Path(gc_path).resolve().parent.parent.name
    print(
        f"{snap:>5} {n:>12,} {rows.size:>9,} {ok_m200:>8.2%} {ok_mgas:>8.2%} {ok_morig:>13.2%}  {target}"
    )
