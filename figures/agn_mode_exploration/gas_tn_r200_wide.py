#!/usr/bin/env python3
"""Wide-range phase tally for the RT-fid-style triptych: ALL gas of the band
halos out to R200, EoS phase included, with a radius accumulator.

Motivated by the Kannan/RT-style figures whose (n, T) plane is a full
continent coloured by radius. Three of the differences from our nuclear
tally are choices, not data limits, and this scan undoes them: the aperture
grows from 0.25 R200 to R200, the SFR > 0 (effective-EoS) cut is dropped so
the dense ridge appears, and the grid opens to logT in [2, 8], logn in
[-5, 2.5]. The genuine limit stays: FoF membership reaches only the halo
outskirts (n ~ 1e-4), so the true IGM continent below that needs non-member
gas and is out of scope.

Accumulates, per (lambda bin, T, n) cell:
    m_sum   -- gas mass
    mr_sum  -- mass * (r / R200), for a mass-weighted mean radius colour
    mhi_sum -- mass * x_HI (EoS cells contribute zero by the snapshot's own
               HII_Fraction = 1 convention)

Same halo selection as gas_tn_grid_allz.py: 10^10.5-11.5 Msun, brightest BH,
Mdot/MdotBondi > 0.95, lambda from BH_Mdot/BH_MdotEddington. Snapshot 121.
"""
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIMDIR = Path("/home/yuanbian/project/LyC/simtree/above")
SNAP = 121
MASS_LO, MASS_HI = 10.5, 11.5
RCUT = 1.0
CHUNK = 60_000_000
GAMMA_M1, PROTONMASS, BOLTZMANN, UNIT_V2 = 2.0 / 3.0, 1.67262192e-24, 1.380649e-16, 1.0e10
MU = 4.0 / (8.0 - 5.0 * 0.24)
H_FRAC = 0.76
RHO_CGS = 1.989e43 / 3.085678e21**3

LAM_EDGES = np.logspace(-2.2, -0.4, 19)
LOGT_EDGES = np.arange(2.00, 8.01, 0.05)
LOGN_EDGES = np.arange(-5.00, 2.51, 0.05)

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def main():
    out = DATA / f"gas_tn_r200_wide_snap{SNAP:03d}.npz"
    snap, fof = SIMDIR / f"snap_{SNAP:03d}.hdf5", SIMDIR / f"fof_subhalo_tab_{SNAP:03d}.hdf5"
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
    log(f"snap{SNAP:03d} z={z:.3f}: {gids.size} unthrottled band halos")

    lam_bin_of_halo = np.digitize(lam, LAM_EDGES) - 1
    lam_bin_of_halo[(lam < LAM_EDGES[0]) | (lam >= LAM_EDGES[-1])] = -1

    a_now = 1.0 / (1.0 + z)
    INT2POS = box / 2.0**32
    order = np.argsort(offt0[gids])
    g_s = gids[order]
    off_s, end_s = offt0[g_s], offt0[g_s] + lent0[g_s]
    pos_s, r200_s = pos_g[g_s], r200[g_s]
    rcut_s = RCUT * r200_s
    lb_s = lam_bin_of_halo[order]
    lo_i, hi_i = int(off_s[0]), int(end_s[-1])
    log(f"gas scan [{lo_i:,},{hi_i:,})")

    shape = (LAM_EDGES.size - 1, LOGT_EDGES.size - 1, LOGN_EDGES.size - 1)
    m_sum = np.zeros(shape)
    mr_sum = np.zeros(shape)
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
            r = np.sqrt((dx**2).sum(axis=1))
            near = r < rcut_s[j]
            if not near.any():
                continue
            loc, j, r = loc[near], j[near], r[near]
            rfrac = r / r200_s[j]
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
            np.add.at(mr_sum.reshape(-1), flat, (mass * rfrac)[inside])
            np.add.at(mhi_sum.reshape(-1), flat,
                      (mass * np.clip(1.0 - hii, 0.0, 1.0))[inside])
            log(f"  chunk {start:,}: {int(inside.sum()):,} cells binned")

    np.savez(out, z=z, lam_edges=LAM_EDGES, logT_edges=LOGT_EDGES,
             logn_edges=LOGN_EDGES, m_sum=m_sum, mr_sum=mr_sum,
             mhi_sum=mhi_sum,
             n_halo=np.bincount(lam_bin_of_halo[lam_bin_of_halo >= 0],
                                minlength=shape[0]))
    log(f"saved {out}")


main()
