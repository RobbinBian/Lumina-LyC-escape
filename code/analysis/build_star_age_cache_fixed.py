"""Rebuild the dust-free star-age cache with share/rate convention recovery."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from star_age_recovered import AGE_CENTERS, AGE_EDGES, histograms

NEWGC = "/orcd/pool/008/yuanbian/LyC/catalogs_newgc"
PROD = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
# newgc re-runs are preferred where they exist (clean stars<->halo mapping);
# the recovery itself does not need that mapping, so production is fine too.
SNAPS = [(24, NEWGC), (36, NEWGC), (48, NEWGC), (57, PROD), (74, PROD),
         (80, PROD), (92, PROD), (97, PROD), (111, PROD), (116, PROD)]
OUT = "/home/yuanbian/project/LyC/figures/prelim_science/prelim_star_age_stats_fixed_v1.npz"

rows = []
for snap, base in SNAPS:
    path = f"{base}/ion_{snap:03d}_dustfree.hdf5"
    print(f"[fixed] snap{snap:03d} <- {base}", flush=True)
    r = histograms(path, verbose=True)
    r["snap"] = snap
    fesc = r["hist_esc"].sum() / r["hist_int"].sum()
    print(f"[fixed] snap{snap:03d} z={r['z']:.2f} f_esc={fesc:.4f} "
          f"share/rate={r['n_share']:,}/{r['n_rate']:,}", flush=True)
    rows.append(r)

np.savez_compressed(
    OUT,
    snap=np.array([r["snap"] for r in rows], dtype=np.int32),
    z=np.array([r["z"] for r in rows]),
    hist_int=np.vstack([r["hist_int"] for r in rows]),
    hist_esc=np.vstack([r["hist_esc"] for r in rows]),
    n_share=np.array([r["n_share"] for r in rows]),
    n_rate=np.array([r["n_rate"] for r in rows]),
    age_edges_myr=AGE_EDGES,
    age_centers_myr=AGE_CENTERS,
)
print("[fixed] wrote", OUT, flush=True)
