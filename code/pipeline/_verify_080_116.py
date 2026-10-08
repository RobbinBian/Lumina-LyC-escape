#!/usr/bin/env python3
"""Third vintage leg for the snapshots the audit called already-current.

Zero orphans and a 100% runlist overlap show that selection and COLT agree with
the current group catalog. They say nothing about the halo properties attached
at merge time -- that is precisely how snap 074 ended up crossed. This checks
M_200 and M_gas against the current catalog for both variants.
"""
import sys, os
import numpy as np, h5py
import hdf5plugin  # noqa: F401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

for snap in (80, 116, 97):
    with h5py.File(config.get_groupcat_path(snap), "r") as f:
        g = f["Group"]
        m200_live = g["Group_M_Crit200"][:]
        mgas_live = g["GroupMassType"][:, 0]
    print(f"snap {snap:03d}", flush=True)
    for v in ("dtm", "dustfree"):
        p = f"/orcd/pool/008/yuanbian/LyC/catalogs/ion_{snap:03d}_{v}.hdf5"
        if not os.path.exists(p):
            print(f"   {v}: missing", flush=True); continue
        with h5py.File(p, "r") as f:
            gid = np.asarray(f["gid"][:]); m200 = np.asarray(f["M_200"][:]); mgas = np.asarray(f["M_gas"][:])
        print(f"   {v:<9} rows={gid.size:,}  "
              f"M_200={np.isclose(m200, m200_live[gid], rtol=1e-6).mean():.4%}  "
              f"M_gas={np.isclose(mgas, mgas_live[gid], rtol=1e-6).mean():.4%}", flush=True)
    del m200_live, mgas_live
    print(flush=True)
