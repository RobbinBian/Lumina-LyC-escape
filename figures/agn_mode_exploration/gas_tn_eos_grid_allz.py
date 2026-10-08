#!/usr/bin/env python3
"""The effective-EoS (star-forming) gas of the same halos, on the same
(lambda, T, n) grid as gas_tn_grid_allz.py.

That scan deliberately excludes SFR > 0 cells, because their neutral fraction
is exactly zero by construction (the thermochemistry update skips them under
the transparent-EoS convention) and any x_HI measured on them would be the
convention, not physics. But excluding them from the MASS picture hides the
majority phase: the EoS gas holds a median 0.68 (z=4.75) to 0.89 (z=8.9) of
the aperture gas mass. The phase-triptych figure therefore needs this cube to
draw an honest top row (all gas) while keeping the bottom row (x_HI) on the
non-EoS phase only.

Only m_sum is accumulated -- there is no HI to sum by construction. The
temperature entering the grid is computed from the stored Utherm, which for
these cells is the effective-EoS energy, i.e. a model temperature for the
subgrid two-phase mixture rather than a physical one.

The density axis extends to n_H = 10^2 (vs 10^1 for the non-EoS cube):
star-forming gas reaches well past the threshold, and cropping it at 10 would
silently drop mass. The first 80 columns coincide bin-for-bin with the
non-EoS grid, so the plotting code can add the two cubes over the shared
range. Mass falling outside even this wider grid is counted and printed.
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

LAM_EDGES = np.logspace(-2.2, -0.4, 19)
LOGT_EDGES = np.arange(3.00, 6.51, 0.05)
LOGN_EDGES = np.arange(-3.00, 2.01, 0.05)

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def process(s):
    out = DATA / f"gas_tn_grid_f05_eos_snap{s:03d}.npz"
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
    m_outside = 0.0      # EoS mass in the aperture but off the (T, n) grid
    m_total = 0.0        # all EoS mass in the aperture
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
            eos = sfr_c > 0            # <-- inverted selection vs the non-EoS scan
            if not eos.any():
                continue
            loc, j = loc[eos], j[eos]
            mass = p0["Masses"][start:stop][loc].astype(np.float64)
            dens = p0["Density"][start:stop][loc].astype(np.float64)
            u = p0["InternalEnergy"][start:stop][loc].astype(np.float64)
            T = GAMMA_M1 * u * UNIT_V2 * MU * PROTONMASS / BOLTZMANN
            logT = np.log10(np.maximum(T, 1.0))
            logn = np.log10(np.maximum(dens * n_dens_conv, 1e-30))
            it = np.digitize(logT, LOGT_EDGES) - 1
            iN = np.digitize(logn, LOGN_EDGES) - 1
            inside = ((it >= 0) & (it < shape[1]) & (iN >= 0) & (iN < shape[2]))
            m_total += mass.sum()
            m_outside += mass[~inside].sum()
            if not inside.any():
                continue
            flat = ((lb_s[j][inside] * shape[1] + it[inside]) * shape[2] + iN[inside])
            np.add.at(m_sum.reshape(-1), flat, mass[inside])
            log(f"  snap{s:03d} chunk {start:,}: {inside.sum():,} EoS cells binned")

    if m_total > 0:
        log(f"snap{s:03d}: EoS mass off-grid {m_outside/m_total:.3%} of {m_total:.4g}")
    np.savez(out, z=z, lam_edges=LAM_EDGES, logT_edges=LOGT_EDGES,
             logn_edges=LOGN_EDGES, m_sum=m_sum,
             m_total=m_total, m_outside=m_outside,
             n_halo=np.bincount(lam_bin_of_halo[lam_bin_of_halo >= 0],
                                minlength=shape[0]))
    log(f"snap{s:03d}: saved")


for s in SNAPS:
    process(s)
log("all snapshots done")
