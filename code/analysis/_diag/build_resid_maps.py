#!/usr/bin/env python3
"""Build the number-weighted, mass-controlled escape residual map.

Per halo, r_i = f_esc,i - fhat(M_i), with fhat the median f_esc of its 0.1 dex
mass bin over the whole box. Deposit sum(r) and count on the slab grid; the
plotted field is smooth(sum r) / smooth(count), a number-weighted mean residual
that carries none of the bright-end shot noise that swamps the photon-weighted
ratio of the paper's current bottom row.

Also re-runs both nulls on exactly the field that gets plotted, rather than on
the cell-median statistic that motivated it: a permutation over all slab halos,
and one restricted to each mass bin so any leftover mass dependence survives in
the null and only an environment effect at fixed mass can beat it.

Usage: python build_resid_maps.py --snap 111 [--kernel-cmpc 10]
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
N_NULL = 16


def field(rsum: np.ndarray, cnt: np.ndarray, sig: float) -> np.ndarray:
    rs = gaussian_filter(rsum, sig)
    cs = gaussian_filter(cnt, sig)
    floor = 1e-4 * float(cs.max())
    return np.where(cs > floor, rs / np.maximum(cs, 1e-30), np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=int, default=111)
    ap.add_argument("--variant", default="dtm")
    ap.add_argument("--dex", type=float, default=0.1)
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--kernel-cmpc", type=float, default=10.0)
    args = ap.parse_args()
    snap = args.snap
    rng = np.random.default_rng(0)

    with np.load(CACHE / f"showcase_slab_snap{snap:03d}_{args.variant}.npz") as c:
        grid_m = np.asarray(c["grid_m"], float)
        boxsize = float(c["boxsize"])
        z0 = float(c["z0"])
        depth = float(c["depth"])
        axis = int(c["axis"])
        npix = int(c["npix"])
        redshift = float(c["redshift"])
    box = boxsize / 1000.0 / HUBBLE
    pix = box / npix
    ax_x, ax_y = [a for a in (0, 1, 2) if a != axis]
    edges = np.linspace(0.0, boxsize, npix + 1)
    sig = args.kernel_cmpc / pix
    assert sig >= 1.0

    tab = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(tab, "r") as fh:
        gpos = np.asarray(fh["Group/GroupPos"], dtype=np.float32)
    gid_l, ne_l, ni_l, m_l = [], [], [], []
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{args.variant}.hdf5", "r") as cat:
        for grp in (cat, cat.get("outside_only")):
            if grp is None:
                continue
            gid = np.asarray(grp["gid"], dtype=np.int64)
            ok = (gid >= 0) & (gid < gpos.shape[0])
            gid_l.append(gid[ok])
            ne_l.append(np.asarray(grp["Ndot_esc_corr"], dtype=np.float64)[ok])
            ni_l.append(np.asarray(grp["Ndot_int_corr"], dtype=np.float64)[ok])
            m_l.append(np.asarray(grp["M_200"], dtype=np.float64)[ok])
    gid, nesc = np.concatenate(gid_l), np.concatenate(ne_l)
    nint, m200 = np.concatenate(ni_l), np.concatenate(m_l)
    del gid_l, ne_l, ni_l, m_l

    good = (nint > 0) & (m200 > 0)
    logm = np.log10(np.where(good, m200, 1.0) * 1e10 / HUBBLE)
    fesc = np.where(good, nesc / np.where(nint > 0, nint, 1.0), np.nan)
    lo = np.floor(logm[good].min() / args.dex) * args.dex
    hi = np.ceil(logm[good].max() / args.dex) * args.dex
    bedges = np.arange(lo, hi + args.dex, args.dex)
    which = np.clip(np.digitize(logm, bedges) - 1, 0, bedges.size - 2)
    nb = bedges.size - 1
    cnt_m = np.bincount(which[good], minlength=nb)[:nb]
    med_bin = np.full(nb, np.nan)
    o = np.argsort(which[good], kind="stable")
    ws, fs_ = which[good][o], fesc[good][o]
    bn = np.searchsorted(ws, np.arange(nb + 1))
    for b in np.nonzero(cnt_m >= args.min_count)[0]:
        med_bin[b] = np.median(fs_[bn[b]:bn[b + 1]])
    use = np.isfinite(med_bin)
    centers = 0.5 * (bedges[:-1] + bedges[1:])
    resid = fesc - np.interp(logm, centers[use], med_bin[use])

    pos = gpos[gid]
    del gpos
    dz = np.mod(pos[:, axis].astype(np.float64) - z0 + 0.5 * boxsize, boxsize) - 0.5 * boxsize
    sel = good & (np.abs(dz) < 0.5 * depth) & np.isfinite(resid)
    xs, ys = pos[sel, ax_x].astype(np.float64), pos[sel, ax_y].astype(np.float64)
    r, mb = resid[sel], which[sel]
    print(f"[snap{snap:03d}] z={redshift:.3f}  {r.size:,} halos  "
          f"kernel={args.kernel_cmpc:g} cMpc ({sig:.1f} px)", flush=True)

    def deposit(vals):
        return np.histogram2d(xs, ys, bins=(edges, edges), weights=vals)[0]

    rsum = deposit(r)
    cnt = deposit(np.ones_like(r))
    # Raw escape fraction too, so the simpler map (local mean f_esc, no mass
    # control) can be compared against the residual one.
    fsum = deposit(fesc[sel])
    assert np.isfinite(rsum).all() and np.isfinite(cnt).all()
    real = field(rsum, cnt, sig)
    real_sd = float(np.nanstd(real))

    delta = gaussian_filter(grid_m, sig)
    delta = np.where(delta > 0, delta / delta.mean(), np.nan)
    fin = np.isfinite(real) & np.isfinite(delta)
    ld = np.log10(np.maximum(delta[fin], 1e-6))
    real_r = float(np.corrcoef(real[fin], ld)[0, 1])
    print(f"    plotted field: sd={real_sd:.5f}  corr(logdelta)={real_r:+.4f}",
          flush=True)

    mb_order = np.argsort(mb, kind="stable")
    mb_bounds = np.searchsorted(mb[mb_order], np.arange(nb + 1))
    for mode in ("global", "massbin"):
        sds, rs = np.empty(N_NULL), np.empty(N_NULL)
        for k in range(N_NULL):
            if mode == "global":
                rp = rng.permutation(r)
            else:
                rp = np.empty_like(r)
                for b in range(nb):
                    idx = mb_order[mb_bounds[b]:mb_bounds[b + 1]]
                    if idx.size:
                        rp[idx] = r[idx][rng.permutation(idx.size)]
            fn = field(deposit(rp), cnt, sig)
            sds[k] = np.nanstd(fn)
            f2 = np.isfinite(fn) & np.isfinite(delta)
            rs[k] = np.corrcoef(fn[f2], np.log10(np.maximum(delta[f2], 1e-6)))[0, 1]
        print(f"    null={mode:<8} sd={sds.mean():.5f}+-{sds.std():.5f} "
              f"({(real_sd-sds.mean())/max(sds.std(),1e-30):+7.1f} sigma)  "
              f"corr={rs.mean():+.4f}+-{rs.std():.4f} "
              f"({(real_r-rs.mean())/max(rs.std(),1e-30):+7.1f} sigma)", flush=True)

    raw = field(fsum, cnt, sig)
    fin2 = np.isfinite(raw) & np.isfinite(real) & np.isfinite(delta)
    ld2 = np.log10(np.maximum(delta[fin2], 1e-6))
    print(f"    raw <f_esc> map: sd={float(np.nanstd(raw)):.5f}  "
          f"corr(logdelta)={np.corrcoef(raw[fin2], ld2)[0, 1]:+.4f}  "
          f"corr(residual map)={np.corrcoef(raw[fin2], real[fin2])[0, 1]:+.4f}",
          flush=True)

    out = CACHE / f"residmap_snap{snap:03d}_{args.variant}.npz"
    np.savez_compressed(out, grid_rsum=rsum, grid_cnt=cnt, grid_fsum=fsum, boxsize=boxsize,
                        npix=npix, redshift=redshift, axis=axis, z0=z0,
                        depth=depth, fhat_centers=centers[use],
                        fhat_values=med_bin[use], n_halos=r.size)
    print(f"[out] {out}", flush=True)


if __name__ == "__main__":
    main()
