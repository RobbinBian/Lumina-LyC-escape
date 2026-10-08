#!/usr/bin/env python3
"""Is the environment signal in the halos that carry the photons, or only in
the numerous small ones?

The residual row is number-weighted, so its mean is dominated by the lowest
mass halos, which are the most numerous but not where most escaping photons
come from. Split the slab by halo mass, rebuild the residual map inside each
slice, and report for each: the share of the slab's escaping photons it carries,
the structure amplitude against a mass-bin-matched null, and the correlation
with the neutral fraction.

Usage: python _diag_resid_by_mass.py --snap 92
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
from config import get_simpath  # noqa: E402
from plot_showcase_slab_multiz import HUBBLE  # noqa: E402

CACHE = Path("/home/yuanbian/project/LyC/figures/_intermediate_cache/showcase_slab")
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
EDGES = [(8.0, 9.0), (9.0, 10.0), (10.0, 11.0), (11.0, 16.0), (8.0, 16.0)]
KERNEL = 10.0
MIN_HALOS = 50.0
N_NULL = 12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=int, default=92)
    ap.add_argument("--variant", default="dtm")
    ap.add_argument("--dex", type=float, default=0.1)
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--kernel-cmpc", type=float, default=KERNEL,
                    help="the massive end is too sparse to map at 10 cMpc; "
                         "widen the kernel to reach it")
    ap.add_argument("--mass-edges", type=float, nargs="+", default=None,
                    help="pairs of log10 M_200 limits, e.g. 11 16")
    args = ap.parse_args()
    edges_list = EDGES
    if args.mass_edges:
        v = args.mass_edges
        assert len(v) % 2 == 0, "--mass-edges takes pairs"
        edges_list = [(v[i], v[i + 1]) for i in range(0, len(v), 2)]
    snap = args.snap
    rng = np.random.default_rng(0)

    with np.load(CACHE / f"showcase_slab_snap{snap:03d}_{args.variant}.npz") as c:
        gm = np.asarray(c["grid_m"], float)
        gh = np.asarray(c["grid_mHI"], float)
        boxsize = float(c["boxsize"]); z0 = float(c["z0"])
        depth = float(c["depth"]); axis = int(c["axis"])
        npix = int(c["npix"]); redshift = float(c["redshift"])
    pix = boxsize / 1000.0 / HUBBLE / npix
    sig = args.kernel_cmpc / pix
    ax_x, ax_y = [a for a in (0, 1, 2) if a != axis]
    edges_pix = np.linspace(0.0, boxsize, npix + 1)

    ms, hs = gaussian_filter(gm, sig), gaussian_filter(gh, sig)
    xhi = np.where(ms > 0, hs / np.maximum(ms, 1e-30), np.nan)
    delta = ms / ms.mean()

    tab = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(tab, "r") as fh:
        gpos = np.asarray(fh["Group/GroupPos"], dtype=np.float32)
    gl, nel, nil, ml = [], [], [], []
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{args.variant}.hdf5", "r") as cat:
        for grp in (cat, cat.get("outside_only")):
            if grp is None:
                continue
            gid = np.asarray(grp["gid"], dtype=np.int64)
            ok = (gid >= 0) & (gid < gpos.shape[0])
            gl.append(gid[ok])
            nel.append(np.asarray(grp["Ndot_esc_corr"], float)[ok])
            nil.append(np.asarray(grp["Ndot_int_corr"], float)[ok])
            ml.append(np.asarray(grp["M_200"], float)[ok])
    gid = np.concatenate(gl); nesc = np.concatenate(nel)
    nint = np.concatenate(nil); m200 = np.concatenate(ml)
    del gl, nel, nil, ml

    good = (nint > 0) & (m200 > 0)
    logm = np.log10(np.where(good, m200, 1.0) * 1e10 / HUBBLE)
    fesc = np.where(good, nesc / np.where(nint > 0, nint, 1.0), np.nan)
    lo = np.floor(logm[good].min() / args.dex) * args.dex
    hi = np.ceil(logm[good].max() / args.dex) * args.dex
    bed = np.arange(lo, hi + args.dex, args.dex)
    which = np.clip(np.digitize(logm, bed) - 1, 0, bed.size - 2)
    nb = bed.size - 1
    cm = np.bincount(which[good], minlength=nb)[:nb]
    med = np.full(nb, np.nan)
    o = np.argsort(which[good], kind="stable")
    ws, fss = which[good][o], fesc[good][o]
    bn = np.searchsorted(ws, np.arange(nb + 1))
    for b in np.nonzero(cm >= args.min_count)[0]:
        med[b] = np.median(fss[bn[b]:bn[b + 1]])
    use = np.isfinite(med)
    ctr = 0.5 * (bed[:-1] + bed[1:])
    resid = fesc - np.interp(logm, ctr[use], med[use])

    pos = gpos[gid]; del gpos
    dz = np.mod(pos[:, axis].astype(float) - z0 + 0.5 * boxsize, boxsize) - 0.5 * boxsize
    base = good & (np.abs(dz) < 0.5 * depth) & np.isfinite(resid)
    tot_esc = nesc[base].sum()
    print(f"[snap{snap:03d}] z={redshift:.2f}  {int(base.sum()):,} slab halos  "
          f"kernel={args.kernel_cmpc:g} cMpc", flush=True)
    print(f"{'logM range':>13}{'halos':>11}{'photon %':>10}{'sd':>9}{'null':>9}"
          f"{'ratio':>7}{'corr(xHI)':>11}{'corr(delta)':>12}", flush=True)

    for mlo, mhi in edges_list:
        sel = base & (logm >= mlo) & (logm < mhi)
        n = int(sel.sum())
        if n < 1000:
            print(f"{mlo:>6.1f}-{mhi:<6.1f}{n:>11,}   too few", flush=True)
            continue
        xs = pos[sel, ax_x].astype(float); ys = pos[sel, ax_y].astype(float)
        r = resid[sel]; mb = which[sel]
        share = 100.0 * nesc[sel].sum() / tot_esc

        def dep(v):
            return np.histogram2d(xs, ys, bins=(edges_pix, edges_pix), weights=v)[0]

        cnt = dep(np.ones_like(r))
        cs = gaussian_filter(cnt, sig)
        keep = cs * 2.0 * np.pi * sig**2 >= MIN_HALOS
        if keep.mean() < 0.5:
            print(f"{mlo:>6.1f}-{mhi:<6.1f}{n:>11,}{share:>10.1f}   "
                  f"only {100*keep.mean():.0f}% of area above {MIN_HALOS:g} halos/kernel",
                  flush=True)
            continue

        def fld(vals):
            return np.where(keep, gaussian_filter(dep(vals), sig)
                            / np.maximum(cs, 1e-30), np.nan)

        real = 100.0 * fld(r)
        sd = float(np.nanstd(real))
        ok = keep & np.isfinite(real) & np.isfinite(xhi) & (xhi > 0) & (delta > 0)
        cx = np.corrcoef(real[ok], np.log10(xhi[ok]))[0, 1]
        cd = np.corrcoef(real[ok], np.log10(delta[ok]))[0, 1]

        mo = np.argsort(mb, kind="stable")
        mbnd = np.searchsorted(mb[mo], np.arange(nb + 1))
        nulls = np.empty(N_NULL)
        for k in range(N_NULL):
            rp = np.empty_like(r)
            for b in range(nb):
                idx = mo[mbnd[b]:mbnd[b + 1]]
                if idx.size:
                    rp[idx] = r[idx][rng.permutation(idx.size)]
            nulls[k] = np.nanstd(100.0 * fld(rp))
        print(f"{mlo:>6.1f}-{mhi:<6.1f}{n:>11,}{share:>10.1f}{sd:>9.3f}"
              f"{nulls.mean():>9.3f}{sd/max(nulls.mean(),1e-30):>7.2f}"
              f"{cx:>11.3f}{cd:>12.3f}", flush=True)


if __name__ == "__main__":
    main()
