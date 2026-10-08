#!/usr/bin/env python3
"""Why does the low-f_esc end exist only with dust?

For the same mapped halos, compare the two variants. The dust-free escape
fraction is set by resolved neutral gas alone; the ratio dtm/dustfree isolates
the dust transmission. If the low-f_esc population is dust-made, then the halos
that sit there with dust should have near-unity dust-free values, and the
transmission should fall with stellar mass.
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
HUBBLE = 0.6766

for snap in (92, 121):
    vals = {}
    for v in ("dtm", "dustfree"):
        with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{v}.hdf5", "r") as h:
            gid = np.asarray(h["gid"])
            mg = np.asarray(h["massive_gid"])
            idx = np.searchsorted(gid, mg)
            assert np.all(gid[idx] == mg)
            vals[v] = np.asarray(h["f_esc"])[idx]
            if v == "dtm":
                ms = np.asarray(h["M_stars"])[idx] * 1e10 / HUBBLE
                z = float(h.attrs["Redshift"])
                mgid = mg
    d, f = vals["dtm"], vals["dustfree"]
    ok = np.isfinite(d) & np.isfinite(f) & (f > 0)
    d, f, ms = d[ok], f[ok], ms[ok]
    print(f"\n=== snap{snap:03d} z={z:.2f}  {d.size:,} mapped halos ===", flush=True)
    print(f"  median f_esc: with dust {np.median(d):.3f}  dust-free {np.median(f):.3f}"
          f"  dust transmission {np.median(d/f):.3f}", flush=True)

    low = d < 0.3
    print(f"  halos at f_esc(dust)<0.3: {int(low.sum()):,} ({100*low.mean():.1f}%)", flush=True)
    print(f"    their dust-free f_esc: median {np.median(f[low]):.3f}, "
          f"{100*np.mean(f[low] > 0.8):.1f}% still above 0.8", flush=True)
    print(f"    their dust transmission: median {np.median(d[low]/f[low]):.3f}", flush=True)
    lowf = f < 0.3
    print(f"  halos at f_esc(dust-free)<0.3: {int(lowf.sum()):,} ({100*lowf.mean():.2f}%)",
          flush=True)

    print(f"  {'logM* bin':>13}{'halos':>9}{'dust-free':>11}{'with dust':>11}"
          f"{'transmission':>14}", flush=True)
    edges = np.array([9.4, 9.8, 10.2, 10.6, 11.0, 12.5])
    lm = np.log10(np.maximum(ms, 1.0))
    w = np.digitize(lm, edges) - 1
    for b in range(edges.size - 1):
        m = w == b
        if m.sum() < 20:
            continue
        print(f"{edges[b]:>6.1f}-{edges[b+1]:<6.1f}{int(m.sum()):>9,}"
              f"{np.median(f[m]):>11.3f}{np.median(d[m]):>11.3f}"
              f"{np.median(d[m]/f[m]):>14.3f}", flush=True)
