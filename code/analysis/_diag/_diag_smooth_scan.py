"""Motivate fig00's bottom-row smoothing scale (Aaron): 2 cMpc or coarser?

The escape field is one value per source pixel, so at small kernels it is shot
noise. The null here is not an analytic Poisson estimate but a shuffle: permute
the per-pixel escape ratio among the occupied pixels, keeping every position and
every intrinsic weight fixed, then smooth identically. Whatever spread survives
in the shuffled field is what sparse sampling alone produces. The excess of the
real field over it is the correlated structure, and the kernel where the two
separate is the scale that has to be reached.
"""
import sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
from plot_showcase_slab_multiz import HUBBLE

CACHE = Path("/home/yuanbian/project/LyC/figures/_intermediate_cache/showcase_slab")
KERNELS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
SNAPS = (74, 92, 111, 121)
rng = np.random.default_rng(0)

def spread(ne, ni, sig_pix):
    ne_s = gaussian_filter(ne, sig_pix)
    ni_s = gaussian_filter(ni, sig_pix)
    floor = 1e-6 * float(np.nanmax(ni_s))
    f = np.where(ni_s > floor, ne_s / np.maximum(ni_s, 1e-30), np.nan)
    ref = float(np.nanmean(f))
    dev = 100.0 * (1.0 - f / max(ref, 1e-30))
    return float(np.nanstd(dev))

for snap in SNAPS:
    with np.load(CACHE / f"showcase_slab_snap{snap:03d}_dtm.npz") as c:
        ne = np.asarray(c["grid_nesc"], float)
        ni = np.asarray(c["grid_nint"], float)
        box_raw = float(c["boxsize"]); n = int(c["npix"]); z = float(c["redshift"])
    # cache stores boxsize in ckpc/h, not cMpc (plot_showcase_slab_multiz.py:124)
    box = box_raw / 1000.0 / HUBBLE
    pix = box / n
    # An earlier version of this scan divided by the raw ckpc/h value, making
    # every sigma < 0.01 pixel: gaussian_filter then did nothing and all six
    # kernels returned identical numbers. Fail loudly instead.
    assert 0.05 < pix < 0.5, f"pixel size {pix} cMpc looks wrong (box={box})"
    assert min(KERNELS) / pix >= 1.0, "smallest kernel is under one pixel"
    occ = ni > 0
    # Paired null: the (ne, ni) pair moves together to a new occupied position,
    # so each pixel keeps both its weight and its escape ratio and only the
    # spatial arrangement is destroyed. An earlier version permuted the ratio
    # alone while holding ni fixed, which also broke the weight-ratio pairing
    # (extreme ratios landed on high-weight pixels) and inflated the null on
    # its own, biasing every real/shuffled figure below one.
    idx = np.nonzero(occ)
    perm = rng.permutation(idx[0].size)
    ne_null = np.zeros_like(ne); ni_null = np.zeros_like(ni)
    ne_null[idx[0], idx[1]] = ne[idx][perm]
    ni_null[idx[0], idx[1]] = ni[idx][perm]
    print(f"\n=== snap{snap:03d}  z={z:.2f}   occupied pixels {int(occ.sum()):,} / {n*n:,} "
          f"({100*occ.mean():.2f}%)   pixel = {pix:.3f} cMpc ===", flush=True)
    print(f"{'kernel/cMpc':>12}{'real sd/%':>11}{'shuffled sd/%':>15}{'real/shuf':>11}", flush=True)
    for k in KERNELS:
        s = k / pix
        r = spread(ne, ni, s)
        u = spread(ne_null, ni_null, s)
        print(f"{k:>12.1f}{r:>11.3f}{u:>15.3f}{r/max(u,1e-30):>11.2f}", flush=True)
