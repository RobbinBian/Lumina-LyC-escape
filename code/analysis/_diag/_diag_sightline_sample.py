#!/usr/bin/env python3
"""How many mapped halos live at low f_esc(4pi), pooled over snapshots?

fig16 stops at f_esc(4pi) ~ 0.4-0.6 because each redshift alone lacks 20 halos
per bin below that, which is exactly the regime where sightline bias would
matter. Count what is actually there, per snapshot and pooled, and record the
LyC luminosity so a flux-limited selection can be modelled later.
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

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
VARIANT = "dustfree"
EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0001])
CHUNK = 512

tot = np.zeros(EDGES.size - 1, dtype=np.int64)
print(f"{'snap':>5}{'z':>7}{'halos':>8}   " +
      "".join(f"{EDGES[i]:.2f}-{EDGES[i+1]:.2f}".rjust(11)
              for i in range(EDGES.size - 1)), flush=True)
for snap in SNAPS:
    p = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not p.exists():
        continue
    with h5py.File(p, "r") as h:
        if "map" not in h or h["map"].shape[0] == 0:
            continue
        z = float(h.attrs["Redshift"])
        n = h["map"].shape[0]
        f4 = np.empty(n)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            m = np.clip(np.asarray(h["map"][s:e], float), 0.0, None)
            f4[s:e] = m.mean(axis=1)
    ok = np.isfinite(f4) & (f4 > 0)
    cnt = np.histogram(f4[ok], bins=EDGES)[0]
    tot += cnt
    print(f"{snap:>5}{z:>7.2f}{int(ok.sum()):>8,}   " +
          "".join(f"{c:>11,}" for c in cnt), flush=True)
print(f"{'ALL':>5}{'':>7}{tot.sum():>8,}   " +
      "".join(f"{c:>11,}" for c in tot), flush=True)
