#!/usr/bin/env python3
"""Does fig00's bottom row show structure once f_esc(M) is divided out?

The uncontrolled field of the paper figure mixes two things: where the leaky
halos are, and where the halos of leaky *masses* are. Since f_esc(M) is strong
and mass traces environment, the second can only dilute the first (measured:
no excess over a shuffle null at any kernel, see _diag_smooth_scan.py).

Here each halo is given an expectation from the population relation alone,
    Nexp_i = fhat(M_i) * Nint_i,
with fhat the photon-weighted f_esc in its mass bin over the whole box. The
mass-controlled field is then smooth(Nesc) / smooth(Nexp), which is 1 wherever
the local halos leak exactly as their masses predict. Same paired-shuffle null
as before: move each pixel's (Nesc, Nexp) pair together to another occupied
position, destroying only the spatial arrangement.

Usage: python _diag_mass_controlled_field.py [--snap 111]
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
KERNELS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def spread(num: np.ndarray, den: np.ndarray, sig_pix: float) -> float:
    """Per-cent sd of the smoothed ratio field about its own mean."""
    ns = gaussian_filter(num, sig_pix)
    ds = gaussian_filter(den, sig_pix)
    floor = 1e-6 * float(np.nanmax(ds))
    f = np.where(ds > floor, ns / np.maximum(ds, 1e-30), np.nan)
    ref = float(np.nanmean(f))
    return float(np.nanstd(100.0 * (f / max(ref, 1e-30) - 1.0)))


def paired_null(num: np.ndarray, den: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    idx = np.nonzero(den > 0)
    perm = rng.permutation(idx[0].size)
    n0 = np.zeros_like(num)
    d0 = np.zeros_like(den)
    n0[idx] = num[idx][perm]
    d0[idx] = den[idx][perm]
    return n0, d0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=int, default=111)
    ap.add_argument("--variant", default="dtm")
    ap.add_argument("--dex", type=float, default=0.1, help="mass bin width for fhat")
    ap.add_argument("--min-count", type=int, default=50)
    args = ap.parse_args()
    snap = args.snap
    rng = np.random.default_rng(0)

    # ------------------------------------------------ slab geometry from cache
    with np.load(CACHE / f"showcase_slab_snap{snap:03d}_{args.variant}.npz") as c:
        grid_nesc_ref = np.asarray(c["grid_nesc"], float)
        grid_nint_ref = np.asarray(c["grid_nint"], float)
        boxsize = float(c["boxsize"])          # ckpc/h
        z0 = float(c["z0"])
        depth = float(c["depth"])              # ckpc/h
        axis = int(c["axis"])
        npix = int(c["npix"])
        redshift = float(c["redshift"])
    box_cmpc = boxsize / 1000.0 / HUBBLE
    pix = box_cmpc / npix
    assert 0.05 < pix < 0.5, f"pixel size {pix} cMpc looks wrong"
    ax_x, ax_y = [a for a in (0, 1, 2) if a != axis]
    edges = np.linspace(0.0, boxsize, npix + 1)
    half = 0.5 * depth
    print(f"[geom] snap{snap:03d} z={redshift:.3f} npix={npix} pixel={pix:.3f} cMpc "
          f"axis={axis} z0={z0:.0f} depth={depth:.0f} ckpc/h", flush=True)

    # ------------------------------------------------------- halos (cheap pass)
    tab = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(tab, "r") as fh:
        gpos = np.asarray(fh["Group/GroupPos"], dtype=np.float32)
    print(f"[halo] GroupPos {gpos.shape} loaded", flush=True)

    cat_path = CATALOG_DIR / f"ion_{snap:03d}_{args.variant}.hdf5"
    gid_l, nesc_l, nint_l, m200_l = [], [], [], []
    with h5py.File(cat_path, "r") as cat:
        for grp in (cat, cat.get("outside_only")):
            if grp is None:
                continue
            gid = np.asarray(grp["gid"], dtype=np.int64)
            ok = (gid >= 0) & (gid < gpos.shape[0])
            gid_l.append(gid[ok])
            nesc_l.append(np.asarray(grp["Ndot_esc_corr"], dtype=np.float64)[ok])
            nint_l.append(np.asarray(grp["Ndot_int_corr"], dtype=np.float64)[ok])
            m200_l.append(np.asarray(grp["M_200"], dtype=np.float64)[ok])
    gid = np.concatenate(gid_l)
    nesc = np.concatenate(nesc_l)
    nint = np.concatenate(nint_l)
    m200 = np.concatenate(m200_l)
    del gid_l, nesc_l, nint_l, m200_l
    print(f"[halo] catalog rows usable: {gid.size:,}", flush=True)

    # ------------------------------- fhat(M): whole-box photon-weighted f_esc(M)
    # M_200 is in 1e10 Msun/h code units.
    good = (nint > 0) & (m200 > 0)
    logm = np.full(m200.shape, np.nan)
    logm[good] = np.log10(m200[good] * 1e10 / HUBBLE)
    lo = np.floor(np.nanmin(logm[good]) / args.dex) * args.dex
    hi = np.ceil(np.nanmax(logm[good]) / args.dex) * args.dex
    bedges = np.arange(lo, hi + args.dex, args.dex)
    which = np.digitize(logm, bedges) - 1
    nb = bedges.size - 1
    sesc = np.bincount(which[good], weights=nesc[good], minlength=nb)[:nb]
    sint = np.bincount(which[good], weights=nint[good], minlength=nb)[:nb]
    cnt = np.bincount(which[good], minlength=nb)[:nb]
    use = (cnt >= args.min_count) & (sint > 0)
    centers = 0.5 * (bedges[:-1] + bedges[1:])
    fhat_bin = np.divide(sesc, sint, out=np.zeros(nb), where=sint > 0)
    print(f"[fhat] {int(use.sum())}/{nb} mass bins used, "
          f"logM {centers[use].min():.2f}-{centers[use].max():.2f}, "
          f"fhat {fhat_bin[use].min():.3f}-{fhat_bin[use].max():.3f}", flush=True)
    for i in np.linspace(0, int(use.sum()) - 1, 8).astype(int):
        j = np.nonzero(use)[0][i]
        print(f"       logM={centers[j]:6.2f}  N={cnt[j]:>9,}  fhat={fhat_bin[j]:.4f}",
              flush=True)
    # np.interp propagates NaN, and logm is NaN wherever nint<=0 or m200<=0.
    # Left unfixed those halos deposit NaN weights, gaussian_filter smears the
    # NaN over a whole kernel, and the masked-out area silently shrinks the
    # measured spread at large kernels (it read 0.57 at 5 cMpc before this).
    f_glob = float(nesc[good].sum() / nint[good].sum())
    fhat = np.where(good, np.interp(np.where(good, logm, 0.0),
                                    centers[use], fhat_bin[use]), f_glob)
    nexp = fhat * np.where(nint > 0, nint, 0.0)
    assert np.isfinite(nexp).all(), "non-finite expectation weights"

    # ------------------------------------------------------------ slab deposit
    pos = gpos[gid]
    del gpos
    dz = np.mod(pos[:, axis].astype(np.float64) - z0 + 0.5 * boxsize, boxsize) - 0.5 * boxsize
    sel = np.abs(dz) < half
    xs = pos[sel, ax_x].astype(np.float64)
    ys = pos[sel, ax_y].astype(np.float64)
    print(f"[halo] {int(sel.sum()):,} halos in slab", flush=True)

    def dep(w):
        return np.histogram2d(xs, ys, bins=(edges, edges), weights=w[sel])[0]

    g_esc = dep(nesc)
    g_int = dep(nint)
    g_exp = dep(nexp)
    for name, g in (("nesc", g_esc), ("nint", g_int), ("nexp", g_exp)):
        assert np.isfinite(g).all(), f"non-finite pixels in {name} grid"

    # cross-check against the production cache: same geometry, same numbers
    for name, a, b in (("nesc", g_esc, grid_nesc_ref), ("nint", g_int, grid_nint_ref)):
        rel = abs(a.sum() - b.sum()) / max(b.sum(), 1e-30)
        print(f"[check] {name} total vs cache: rel diff {rel:.3e}", flush=True)

    occ = g_int > 0
    print(f"[check] occupied pixels {int(occ.sum()):,} / {npix*npix:,} "
          f"({100*occ.mean():.2f}%)", flush=True)
    tot_f = g_esc.sum() / g_int.sum()
    tot_r = g_esc.sum() / g_exp.sum()
    print(f"[check] slab f_esc={tot_f:.4f}   slab Nesc/Nexp={tot_r:.4f} "
          f"(should be near 1 if the box relation applies to the slab)", flush=True)

    # ------------------------------------------------------------------ scan
    e0, d0 = paired_null(g_esc, g_int, rng)
    e1, d1 = paired_null(g_esc, g_exp, rng)
    print(f"\n{'kernel/cMpc':>12}"
          f"{'raw sd/%':>10}{'null':>9}{'ratio':>8}"
          f"{'   |':>4}{'mctrl sd/%':>12}{'null':>9}{'ratio':>8}", flush=True)
    for k in KERNELS:
        s = k / pix
        assert s >= 1.0 or k > min(KERNELS), "kernel under one pixel"
        r_raw = spread(g_esc, g_int, s)
        u_raw = spread(e0, d0, s)
        r_mc = spread(g_esc, g_exp, s)
        u_mc = spread(e1, d1, s)
        print(f"{k:>12.1f}{r_raw:>10.3f}{u_raw:>9.3f}{r_raw/max(u_raw,1e-30):>8.2f}"
              f"{'   |':>4}{r_mc:>12.3f}{u_mc:>9.3f}{r_mc/max(u_mc,1e-30):>8.2f}",
              flush=True)

    out = CACHE / f"masscontrol_snap{snap:03d}_{args.variant}.npz"
    np.savez_compressed(out, grid_nesc=g_esc, grid_nint=g_int, grid_nexp=g_exp,
                        boxsize=boxsize, npix=npix, redshift=redshift, axis=axis,
                        z0=z0, depth=depth, fhat_centers=centers[use],
                        fhat_values=fhat_bin[use])
    print(f"\n[out] {out}", flush=True)


if __name__ == "__main__":
    main()
