#!/usr/bin/env python3
"""Is the low-mass scatter in the M_star-M_halo relation discreteness or burst?

Oliver on "the discrete and bursty nature of star formation near the resolution
limit": probably more discreteness. That is testable. If the spread comes from
the finite number of star particles, then haloes in the low-mass bins hold only
a handful of them and the 16-84 range in log M_star is set by counting, not by
star formation history.

Reads the group catalogue only (GroupLenType[:,4], GroupMassType[:,4],
Group_M_Crit200), which the corrfix batch does not touch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_groupcat_path  # noqa: E402

SNAPS = (121, 97, 74, 36)
EDGES = np.arange(8.0, 12.01, 0.25)
CHUNK = 20_000_000


def run(snap):
    with h5py.File(str(get_groupcat_path(snap)), "r") as f:
        g = f["Group"]
        n = g["Group_M_Crit200"].shape[0]
        h = 0.6766
        mh, ms, ns = [], [], []
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            m200 = np.asarray(g["Group_M_Crit200"][s:e], np.float64) * 1e10 / h
            nstar = np.asarray(g["GroupLenType"][s:e, 4], np.int64)
            keep = (m200 >= 10**EDGES[0]) & (m200 < 10**EDGES[-1]) & (nstar >= 1)
            if not keep.any():
                continue
            mstar = np.asarray(g["GroupMassType"][s:e, 4], np.float64)[keep] * 1e10 / h
            mh.append(m200[keep]); ns.append(nstar[keep]); ms.append(mstar)
    mh = np.concatenate(mh); ns = np.concatenate(ns); ms = np.concatenate(ms)
    lm = np.log10(mh)
    print(f"\n=== snap {snap} ===", flush=True)
    print(f"{'log Mhalo':>12} {'N':>10} {'N* p16':>7} {'N* p50':>7} {'N* p84':>7} "
          f"{'logM* 16-84':>12} {'counting':>9}", flush=True)
    for i in range(len(EDGES) - 1):
        m = (lm >= EDGES[i]) & (lm < EDGES[i + 1])
        if m.sum() < 50:
            continue
        q = np.percentile(ns[m], [16, 50, 84])
        lms = np.log10(ms[m][ms[m] > 0])
        width = np.percentile(lms, 84) - np.percentile(lms, 16) if lms.size > 10 else np.nan
        # width you would get from the particle counts alone
        cw = np.log10(q[2] / q[0]) if q[0] > 0 else np.nan
        print(f"{EDGES[i]:>7.2f}-{EDGES[i+1]:.2f} {m.sum():>10,} "
              f"{q[0]:>7.0f} {q[1]:>7.0f} {q[2]:>7.0f} {width:>12.3f} {cw:>9.3f}", flush=True)
    good = ns > 0
    print(f"  implied star-particle mass  median M*/N* = {np.median(ms[good]/ns[good]):.3e} Msun", flush=True)


for s in SNAPS:
    run(s)
