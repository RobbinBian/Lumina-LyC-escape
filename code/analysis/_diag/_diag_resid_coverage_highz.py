#!/usr/bin/env python3
"""Predict the residual-row masked area at a high-z column before building a slab.

Re-spacing fig00 uniformly in 1 - Q_HII wants a first column that is still
essentially neutral, and the candidates are snap 048 (z = 10.01, 1 - Q = 0.948)
and snap 057 (z = 8.90, 0.882). The residual row masks any pixel whose kernel
encloses fewer than --resid-min-halos halos, and halo counts fall steeply with
redshift, so the higher column can arrive mostly gray. A slab build costs about
seven hours, so measure the masked fraction from the group positions alone
first.

Only the halo pass matters here, and that needs GroupPos plus the catalog gids,
not the gas. Slab geometry is copied from an existing cache with z0 overridden
to the pinned centre, so this is the same grid the real build would produce.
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
GEOMETRY_FROM = "showcase_slab_snap121_dtm.npz"


def block_reduce(a: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return a
    n = a.shape[0] // f
    return a[: n * f, : n * f].reshape(n, f, n, f).sum(axis=(1, 3))


def one(snap: int, variant: str, geom: dict, args) -> None:
    boxsize = geom["boxsize"]
    z0 = args.center * boxsize
    depth = geom["depth"]
    axis = geom["axis"]
    npix = geom["npix"]
    box = boxsize / 1000.0 / HUBBLE
    ax_x, ax_y = [a for a in (0, 1, 2) if a != axis]
    edges = np.linspace(0.0, boxsize, npix + 1)

    tab = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(tab, "r") as fh:
        gpos = np.asarray(fh["Group/GroupPos"], dtype=np.float32)
        z = float(fh["Header"].attrs["Redshift"])

    gid_l, ni_l, m_l = [], [], []
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5", "r") as cat:
        for grp in (cat, cat.get("outside_only")):
            if grp is None:
                continue
            gid = np.asarray(grp["gid"], dtype=np.int64)
            ok = (gid >= 0) & (gid < gpos.shape[0])
            gid_l.append(gid[ok])
            ni_l.append(np.asarray(grp["Ndot_int_corr"], dtype=np.float64)[ok])
            m_l.append(np.asarray(grp["M_200"], dtype=np.float64)[ok])
    gid = np.concatenate(gid_l)
    nint, m200 = np.concatenate(ni_l), np.concatenate(m_l)

    good = (nint > 0) & (m200 > 0)
    pos = gpos[gid]
    del gpos
    dz = np.mod(pos[:, axis].astype(np.float64) - z0 + 0.5 * boxsize, boxsize)
    dz -= 0.5 * boxsize
    sel = good & (np.abs(dz) < 0.5 * depth)
    xs = pos[sel, ax_x].astype(np.float64)
    ys = pos[sel, ax_y].astype(np.float64)
    cnt = np.histogram2d(xs, ys, bins=(edges, edges))[0]

    f = max(1, npix // args.npix_out)
    cnt_r = block_reduce(cnt, f)
    pix = box / cnt_r.shape[0]
    assert 0.05 <= pix <= 0.5, f"pixel size {pix:.4f} cMpc is out of range"
    sig = args.kernel_cmpc / pix
    assert sig >= 1.0, f"kernel {sig:.2f} px is under one pixel"

    cs = gaussian_filter(cnt_r, sig)
    n_kernel = cs * 2.0 * np.pi * sig**2
    masked = float(np.mean(n_kernel < args.resid_min_halos))
    print(
        f"snap{snap:03d}  z={z:6.3f}  {int(sel.sum()):>9,} halos in slab  "
        f"n_kernel: median={np.median(n_kernel):8.1f} p01={np.percentile(n_kernel, 1):7.1f}  "
        f"masked={100.0 * masked:6.2f}%",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snaps", type=int, nargs="+", default=[48, 57, 74, 86, 97, 121])
    ap.add_argument("--variant", default="dtm")
    ap.add_argument("--center", type=float, default=0.785434)
    ap.add_argument("--kernel-cmpc", type=float, default=5.0)
    ap.add_argument("--npix-out", type=int, default=2048)
    ap.add_argument("--resid-min-halos", type=float, default=50.0)
    args = ap.parse_args()

    with np.load(CACHE / GEOMETRY_FROM) as c:
        geom = {
            "boxsize": float(c["boxsize"]),
            "depth": float(c["depth"]),
            "axis": int(c["axis"]),
            "npix": int(c["npix"]),
        }
    print(
        f"[geom] box={geom['boxsize']:.0f} ckpc/h depth={geom['depth']:.0f} "
        f"axis={geom['axis']} npix={geom['npix']} center={args.center} "
        f"kernel={args.kernel_cmpc:g} cMpc min_halos={args.resid_min_halos:g}",
        flush=True,
    )
    for snap in args.snaps:
        one(snap, args.variant, geom, args)


if __name__ == "__main__":
    main()
