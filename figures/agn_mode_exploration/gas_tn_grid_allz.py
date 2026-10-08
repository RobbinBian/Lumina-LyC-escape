#!/usr/bin/env python3
"""Neutral fraction at fixed temperature AND fixed density, versus accretion rate.

The phase-split version of this measurement had to define a "cold" population
by a temperature cut, and that label does not survive contact with the data:
the gas below 10^4.5 K in these halos sits at a median 1.8e4 K and 0.44x the
star-formation density threshold, so it is warm neutral medium, not cold gas.
The genuinely cold dense gas is the star-forming phase, which the effective
equation of state hands to COLT as exactly transparent.

Selecting cells by their neutral fraction and then reporting that neutral
fraction would be circular. Holding the two confounders fixed instead is not:
heating moves gas to higher T, evacuation moves it to lower n, and only a
changed radiation field can lower x_HI at fixed (T, n). So this accumulates,
over non-EoS gas within 0.25 R200 of every unthrottled band halo,

    mass[lambda_bin, logT_bin, logn_bin]
    mass * x_HI[lambda_bin, logT_bin, logn_bin]

and the ratio gives x_HI(lambda | T, n): the same cell of temperature-density
space, followed across accretion rate.
"""
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIMDIR = Path("/home/yuanbian/project/LyC/simtree/above")
SNAPS = (57, 74, 92, 97, 111, 116, 121)
MASS_LO, MASS_HI = 10.5, 11.5
RCUT = 0.25
CHUNK = 60_000_000
GAMMA_M1, PROTONMASS, BOLTZMANN, UNIT_V2 = 2.0 / 3.0, 1.67262192e-24, 1.380649e-16, 1.0e10
MU = 4.0 / (8.0 - 5.0 * 0.24)
H_FRAC = 0.76
RHO_CGS = 1.989e43 / 3.085678e21**3

# 0.05 dex over a wider (T, n) range, to match the on-page cell size of the
# published Thesan/Lumina phase diagrams. Those use roughly 0.05-0.1 dex, but
# across a 6-dex temperature axis; plotting only 2.2 dex at 0.1 dex made each
# cell about three times larger on the page. Widening the range also stops the
# distribution being clipped at its own edges.
#
# 1.1e8 gas cells enter the cube per snapshot (the halo-band, aperture and
# non-EoS cuts remove all but that fraction of the snapshot), so this grid
# averages ~1100 cells per bin, with 1e4+ through the mass-bearing ridge.
# 0.01 dex was considered and rejected: it would leave ~90 cells per bin on
# average and single digits over most of the plane, and the bottom row plots a
# ratio, whose noise is set by the sparsest of the two sums.
LAM_EDGES = np.logspace(-2.2, -0.4, 19)
LOGT_EDGES = np.arange(3.00, 6.51, 0.05)
LOGN_EDGES = np.arange(-3.00, 1.01, 0.05)

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def process(s):
    out = DATA / f"gas_tn_grid_f05_snap{s:03d}.npz"
    if out.exists():
        log(f"snap{s:03d}: cached, skipping")
        return
    snap, fof = SIMDIR / f"snap_{s:03d}.hdf5", SIMDIR / f"fof_subhalo_tab_{s:03d}.hdf5"
    with h5py.File(fof, "r") as f:
        h = float(f["Parameters"].attrs["HubbleParam"])
        z = float(f["Header"].attrs["Redshift"])
        box = float(f["Header"].attrs["BoxSize"])
        m200 = f["Group/Group_M_Crit200"][:].astype(np.float64) * 1e10 / h
        band = np.nonzero((m200 >= 10.0**MASS_LO) & (m200 < 10.0**MASS_HI))[0]
        hi = int(band.max()) + 1
        lent = f["Group/GroupLenType"][:hi]
        offt = f["Group/GroupOffsetType"][:hi]
        pos_g = f["Group/GroupPos"][:hi].astype(np.float64)
        r200 = f["Group/Group_R_Crit200"][:hi].astype(np.float64)
    lent0, offt0 = lent[:, 0].astype(np.int64), offt[:, 0].astype(np.int64)
    lent5, offt5 = lent[:, 5].astype(np.int64), offt[:, 5].astype(np.int64)
    del lent, offt
    gids = band[(lent5[band] > 0) & (lent0[band] > 50)]

    with h5py.File(snap, "r") as f:
        bm = f["PartType5"]["BH_Mass"][:].astype(np.float64)
        bmdot = f["PartType5"]["BH_Mdot"][:].astype(np.float64)
        bbondi = f["PartType5"]["BH_MdotBondi"][:].astype(np.float64)
        bedd = f["PartType5"]["BH_MdotEddington"][:].astype(np.float64)
    idx = np.array([offt5[g] + int(np.argmax(bm[offt5[g]:offt5[g] + lent5[g]])) for g in gids])
    lam = np.where(bedd[idx] > 0, bmdot[idx] / bedd[idx], 0.0)
    S = np.where(bbondi[idx] > 0, bmdot[idx] / bbondi[idx], np.nan)
    del bm, bmdot, bbondi, bedd
    keep = np.isfinite(S) & (S > 0.95) & (lam > 0)
    gids, lam = gids[keep], lam[keep]
    log(f"snap{s:03d} z={z:.3f}: {gids.size} unthrottled band halos")

    # Each halo carries its own lambda bin; -1 means outside the plotted range.
    lam_bin_of_halo = np.digitize(lam, LAM_EDGES) - 1
    lam_bin_of_halo[(lam < LAM_EDGES[0]) | (lam >= LAM_EDGES[-1])] = -1

    a_now = 1.0 / (1.0 + z)
    INT2POS = box / 2.0**32
    order = np.argsort(offt0[gids])
    g_s = gids[order]
    off_s, end_s = offt0[g_s], offt0[g_s] + lent0[g_s]
    pos_s, rcut_s = pos_g[g_s], RCUT * r200[g_s]
    lb_s = lam_bin_of_halo[order]
    lo_i, hi_i = int(off_s[0]), int(end_s[-1])
    log(f"snap{s:03d}: gas scan [{lo_i:,},{hi_i:,})")

    shape = (LAM_EDGES.size - 1, LOGT_EDGES.size - 1, LOGN_EDGES.size - 1)
    m_sum = np.zeros(shape)
    mhi_sum = np.zeros(shape)
    n_dens_conv = H_FRAC * RHO_CGS * h**2 / PROTONMASS / a_now**3

    with h5py.File(snap, "r") as f:
        p0 = f["PartType0"]
        for start in range(lo_i, hi_i, CHUNK):
            stop = min(start + CHUNK, hi_i)
            gidx = np.arange(start, stop)
            j = np.searchsorted(off_s, gidx, side="right") - 1
            ok = (j >= 0) & (gidx < end_s[np.clip(j, 0, None)])
            if not ok.any():
                continue
            loc = np.nonzero(ok)[0]
            j = j[ok]
            good_lb = lb_s[j] >= 0
            if not good_lb.any():
                continue
            loc, j = loc[good_lb], j[good_lb]
            xyz = p0["IntCoordinates"][start:stop][loc].astype(np.float64) * INT2POS
            dx = xyz - pos_s[j]
            dx -= box * np.round(dx / box)
            near = np.sqrt((dx**2).sum(axis=1)) < rcut_s[j]
            if not near.any():
                continue
            loc, j = loc[near], j[near]
            sfr_c = p0["StarFormationRate"][start:stop][loc]
            nn = sfr_c <= 0
            if not nn.any():
                continue
            loc, j = loc[nn], j[nn]
            mass = p0["Masses"][start:stop][loc].astype(np.float64)
            hii = p0["HII_Fraction"][start:stop][loc].astype(np.float64)
            dens = p0["Density"][start:stop][loc].astype(np.float64)
            u = p0["InternalEnergy"][start:stop][loc].astype(np.float64)
            T = GAMMA_M1 * u * UNIT_V2 * MU * PROTONMASS / BOLTZMANN
            logT = np.log10(np.maximum(T, 1.0))
            logn = np.log10(np.maximum(dens * n_dens_conv, 1e-30))
            it = np.digitize(logT, LOGT_EDGES) - 1
            iN = np.digitize(logn, LOGN_EDGES) - 1
            inside = ((it >= 0) & (it < shape[1]) & (iN >= 0) & (iN < shape[2]))
            if not inside.any():
                continue
            flat = ((lb_s[j][inside] * shape[1] + it[inside]) * shape[2] + iN[inside])
            np.add.at(m_sum.reshape(-1), flat, mass[inside])
            np.add.at(mhi_sum.reshape(-1), flat, (mass * (1.0 - hii))[inside])
            log(f"  snap{s:03d} chunk {start:,}: {inside.sum():,} cells binned")

    np.savez(out, z=z, lam_edges=LAM_EDGES, logT_edges=LOGT_EDGES,
             logn_edges=LOGN_EDGES, m_sum=m_sum, mhi_sum=mhi_sum,
             n_halo=np.bincount(lam_bin_of_halo[lam_bin_of_halo >= 0],
                                minlength=shape[0]))
    log(f"snap{s:03d}: saved")


for s in SNAPS:
    process(s)
log("all snapshots done")
