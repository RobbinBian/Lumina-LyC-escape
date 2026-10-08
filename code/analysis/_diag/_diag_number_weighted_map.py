#!/usr/bin/env python3
"""Is the escape field structured once the bright-end shot noise is removed?

The paper's bottom row plots smooth(Nesc)/smooth(Nint), a photon-weighted
ratio. Inside one kernel that ratio is set by the few most luminous halos, so
its noise floor is the bright end of the luminosity function (~6% at 10 cMpc)
and the dark blobs in the panel are single halos smeared to the kernel size.
Both earlier null tests used that same estimator, so their null result bounds
only the photon-weighted field.

This measures a different field: per halo, the residual against the population
relation, r_i = f_esc,i - fhat(M_i); per cell, the *median* of r over the halos
in it. With ~10^3 halos per 10 cMpc cell the noise floor drops by nearly an
order of magnitude, and this is the number-weighted quantity in which fig22
already detects an environment effect at fixed mass.

Null: keep every halo position, permute the residuals among halos. Detection
needs both a variance excess over that null and a correlation with the density
field measured on the same cells.

Usage: python _diag_number_weighted_map.py [--snap 111]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
from config import get_simpath  # noqa: E402
from plot_showcase_slab_multiz import HUBBLE  # noqa: E402

CACHE = Path("/home/yuanbian/project/LyC/figures/_intermediate_cache/showcase_slab")
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CELLS = (2.0, 5.0, 10.0, 20.0)
N_NULL = 32


def cell_medians(cell: np.ndarray, val: np.ndarray, ncell2: int, n_min: int):
    """Median of val per cell id, and the count, for cells with >= n_min."""
    order = np.argsort(cell, kind="stable")
    cs, vs = cell[order], val[order]
    bounds = np.searchsorted(cs, np.arange(ncell2 + 1))
    counts = np.diff(bounds)
    med = np.full(ncell2, np.nan)
    for c in np.nonzero(counts >= n_min)[0]:
        med[c] = np.median(vs[bounds[c]:bounds[c + 1]])
    return med, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=int, default=111)
    ap.add_argument("--variant", default="dtm")
    ap.add_argument("--dex", type=float, default=0.1)
    ap.add_argument("--min-count", type=int, default=50, help="halos per mass bin")
    ap.add_argument("--n-min", type=int, default=20, help="halos per spatial cell")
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
    print(f"[geom] snap{snap:03d} z={redshift:.3f} box={box:.1f} cMpc", flush=True)

    tab = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(tab, "r") as fh:
        gpos = np.asarray(fh["Group/GroupPos"], dtype=np.float32)
    cat_path = CATALOG_DIR / f"ion_{snap:03d}_{args.variant}.hdf5"
    gid_l, ne_l, ni_l, m_l = [], [], [], []
    with h5py.File(cat_path, "r") as cat:
        for grp in (cat, cat.get("outside_only")):
            if grp is None:
                continue
            gid = np.asarray(grp["gid"], dtype=np.int64)
            ok = (gid >= 0) & (gid < gpos.shape[0])
            gid_l.append(gid[ok])
            ne_l.append(np.asarray(grp["Ndot_esc_corr"], dtype=np.float64)[ok])
            ni_l.append(np.asarray(grp["Ndot_int_corr"], dtype=np.float64)[ok])
            m_l.append(np.asarray(grp["M_200"], dtype=np.float64)[ok])
    gid = np.concatenate(gid_l)
    nesc = np.concatenate(ne_l)
    nint = np.concatenate(ni_l)
    m200 = np.concatenate(m_l)
    del gid_l, ne_l, ni_l, m_l

    good = (nint > 0) & (m200 > 0)
    logm = np.log10(np.where(good, m200, 1.0) * 1e10 / HUBBLE)
    fesc = np.where(good, nesc / np.where(nint > 0, nint, 1.0), np.nan)

    # fhat(M): number-of-halos binning, photon-weighted level inside the bin.
    lo = np.floor(logm[good].min() / args.dex) * args.dex
    hi = np.ceil(logm[good].max() / args.dex) * args.dex
    bedges = np.arange(lo, hi + args.dex, args.dex)
    which = np.digitize(logm, bedges) - 1
    nb = bedges.size - 1
    cnt = np.bincount(which[good], minlength=nb)[:nb]
    # median f_esc per mass bin, the number-weighted analogue of fhat
    med_bin = np.full(nb, np.nan)
    ordm = np.argsort(which[good], kind="stable")
    wsort = which[good][ordm]
    fsort = fesc[good][ordm]
    bnds = np.searchsorted(wsort, np.arange(nb + 1))
    for b in np.nonzero(cnt >= args.min_count)[0]:
        med_bin[b] = np.median(fsort[bnds[b]:bnds[b + 1]])
    use = np.isfinite(med_bin)
    centers = 0.5 * (bedges[:-1] + bedges[1:])
    print(f"[fhat] {int(use.sum())}/{nb} mass bins, median f_esc "
          f"{np.nanmin(med_bin):.3f}-{np.nanmax(med_bin):.3f}", flush=True)
    fhat = np.interp(logm, centers[use], med_bin[use])
    resid = fesc - fhat
    mass_bin = np.clip(which, 0, nb - 1)

    pos = gpos[gid]
    del gpos
    dz = np.mod(pos[:, axis].astype(np.float64) - z0 + 0.5 * boxsize, boxsize) - 0.5 * boxsize
    sel = good & (np.abs(dz) < 0.5 * depth) & np.isfinite(resid)
    xs = pos[sel, ax_x].astype(np.float64) / 1000.0 / HUBBLE
    ys = pos[sel, ax_y].astype(np.float64) / 1000.0 / HUBBLE
    r = resid[sel]
    # Mass bin of each surviving halo, for the mass-matched null below.
    mb = mass_bin[sel]
    mb_order = np.argsort(mb, kind="stable")
    mb_bounds = np.searchsorted(mb[mb_order], np.arange(nb + 1))
    print(f"[halo] {r.size:,} slab halos with a residual; "
          f"resid mean={r.mean():+.4f} sd={r.std():.4f}", flush=True)

    for L in CELLS:
        ncell = int(np.floor(box / L))
        ix = np.clip((xs / L).astype(np.int64), 0, ncell - 1)
        iy = np.clip((ys / L).astype(np.int64), 0, ncell - 1)
        cell = ix * ncell + iy
        med, counts = cell_medians(cell, r, ncell * ncell, args.n_min)
        ok = np.isfinite(med)
        real_sd = float(np.std(med[ok]))

        # density on the same cells, from the cached 4096^2 gas grid
        starts = np.ceil(np.arange(ncell) * L / pix).astype(int)
        starts = np.clip(starts, 0, npix - 1)
        gm = np.add.reduceat(np.add.reduceat(grid_m, starts, axis=0), starts, axis=1)
        delta = (gm / gm.mean()).ravel()
        ld = np.log10(np.maximum(delta, 1e-6))

        real_r = float(np.corrcoef(med[ok], ld[ok])[0, 1])
        print(
            f"[cell {L:>4.1f} cMpc] n_used={int(ok.sum()):>6,}/{ncell*ncell:<6,} "
            f"median_halos={int(np.median(counts[counts>0])):>5,}  "
            f"sd real={real_sd:.5f}  corr real={real_r:+.4f}",
            flush=True,
        )
        # Two nulls. "global" permutes the residual over every slab halo, so it
        # also destroys any leftover dependence of the residual on halo mass,
        # and a dense cell hosting a heavier mass function would beat it without
        # any environmental effect at all. "massbin" permutes only within each
        # 0.1 dex mass bin, keeping that dependence intact, so an excess over it
        # is an environment effect at fixed mass. Only the second one counts.
        for mode in ("global", "massbin"):
            null_sd = np.empty(N_NULL)
            null_r = np.empty(N_NULL)
            for k in range(N_NULL):
                if mode == "global":
                    rp = rng.permutation(r)
                else:
                    rp = np.empty_like(r)
                    for b in range(nb):
                        idx = mb_order[mb_bounds[b]:mb_bounds[b + 1]]
                        if idx.size:
                            rp[idx] = r[idx][rng.permutation(idx.size)]
                mnull, _ = cell_medians(cell, rp, ncell * ncell, args.n_min)
                okn = np.isfinite(mnull)
                null_sd[k] = np.std(mnull[okn])
                null_r[k] = np.corrcoef(mnull[okn], ld[okn])[0, 1]
            z_sd = (real_sd - null_sd.mean()) / max(null_sd.std(), 1e-30)
            z_r = (real_r - null_r.mean()) / max(null_r.std(), 1e-30)
            print(
                f"    null={mode:<8} sd={null_sd.mean():.5f}+-{null_sd.std():.5f} "
                f"({z_sd:+7.1f} sigma)   corr={null_r.mean():+.4f}"
                f"+-{null_r.std():.4f} ({z_r:+7.1f} sigma)",
                flush=True,
            )


if __name__ == "__main__":
    main()
