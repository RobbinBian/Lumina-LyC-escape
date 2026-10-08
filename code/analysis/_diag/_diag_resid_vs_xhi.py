#!/usr/bin/env python3
"""What does the residual row trace: the density field or the ionized bubbles?

Correlates the number-weighted escape residual map against the gas overdensity
and against the neutral fraction, both smoothed on the same kernel, from the
cached grids alone. No GroupPos read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from plot_showcase_slab_multiz import HUBBLE  # noqa: E402

CACHE = Path("/home/yuanbian/project/LyC/figures/_intermediate_cache/showcase_slab")
KERNEL = 10.0
MIN_HALOS = 50.0

print(f"{'snap':>5}{'z':>7}{'corr(resid,logdelta)':>22}{'corr(resid,log xHI)':>21}"
      f"{'masked %':>10}", flush=True)
for snap in (74, 92, 111, 121):
    with np.load(CACHE / f"showcase_slab_snap{snap:03d}_dtm.npz") as c:
        grid_m = np.asarray(c["grid_m"], float)
        grid_mHI = np.asarray(c["grid_mHI"], float)
        boxsize = float(c["boxsize"]); npix = int(c["npix"])
        redshift = float(c["redshift"])
    with np.load(CACHE / f"residmap_snap{snap:03d}_dtm.npz") as rc:
        rsum = np.asarray(rc["grid_rsum"], float)
        cnt = np.asarray(rc["grid_cnt"], float)
    pix = boxsize / 1000.0 / HUBBLE / npix
    sig = KERNEL / pix

    rs, cs = gaussian_filter(rsum, sig), gaussian_filter(cnt, sig)
    keep = cs * 2.0 * np.pi * sig**2 >= MIN_HALOS
    resid = np.where(keep, rs / np.maximum(cs, 1e-30), np.nan)

    ms, hs = gaussian_filter(grid_m, sig), gaussian_filter(grid_mHI, sig)
    delta = ms / ms.mean()
    xhi = np.where(ms > 0, hs / np.maximum(ms, 1e-30), np.nan)

    ok = keep & np.isfinite(resid) & (delta > 0) & np.isfinite(xhi) & (xhi > 0)
    a = resid[ok]
    cd = np.corrcoef(a, np.log10(delta[ok]))[0, 1]
    cx = np.corrcoef(a, np.log10(xhi[ok]))[0, 1]
    print(f"{snap:>5}{redshift:>7.2f}{cd:>22.4f}{cx:>21.4f}"
          f"{100.0*(1.0-keep.mean()):>10.2f}", flush=True)
