#!/usr/bin/env python3
"""What share of the escaping photons do the mapped halos carry?

fig16 speaks only about halos with HEALPix escape maps, the massive subsample.
Whether that is a statement about the photon budget or just about massive
galaxies depends on how much of the budget those halos hold.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
SNAPS = (74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
HUBBLE = 0.6766

print(f"{'snap':>5}{'z':>7}{'halos':>12}{'mapped':>9}{'mapped %':>10}"
      f"{'photon %':>10}{'min logM*':>11}", flush=True)
for snap in SNAPS:
    p = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
    if not p.exists():
        continue
    with h5py.File(p, "r") as h:
        if "map" not in h:
            continue
        z = float(h.attrs["Redshift"])
        gid = np.asarray(h["gid"])
        mg = np.asarray(h["massive_gid"])
        idx = np.searchsorted(gid, mg)
        assert np.all(gid[idx] == mg)
        nesc = np.asarray(h["Ndot_esc_corr"])
        ms = np.asarray(h["M_stars"])[idx] * 1e10 / HUBBLE
        tot = float(np.nansum(nesc))
        sub = float(np.nansum(nesc[idx]))
        out = h.get("outside_only")
        if out is not None:
            tot += float(np.nansum(np.asarray(out["Ndot_esc_corr"])))
    print(f"{snap:>5}{z:>7.2f}{gid.size:>12,}{mg.size:>9,}"
          f"{100*mg.size/gid.size:>10.3f}{100*sub/tot:>10.1f}"
          f"{np.log10(np.min(ms[ms > 0])):>11.2f}", flush=True)
