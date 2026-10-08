#!/usr/bin/env python3
"""Thermal-phase split of the LyC-blocking gas vs accretion rate, all redshifts.

Replaces the single-redshift, matched-sample box/bar version of fig21i with
the same per-halo measurement made at every SNAPS epoch, so the figure can
show median curves per redshift over all halos instead of two hand-matched
samples with the answer printed on top.

Every band halo (10^10.5-11.5 Msun) whose dominant black hole is not
pressure-throttled (Mdot/MdotBondi > 0.95); no matching, no subsampling.
Per halo, over non-EoS gas within 0.25 R200, split at T = 10^4.5 K:

    f_cold      cold mass / (cold + hot) mass
    xhi_cold    mass-weighted 1 - HII_Fraction of the cold phase
    xhi_hot     same for the hot phase

The split matters because heating gas out of the cold phase and ionizing it
where it sits produce the same drop in the aperture-averaged x_HI but
opposite signatures here: heating moves mass from cold to hot at fixed
per-phase ionization, photoionization drops xhi_cold at fixed f_cold.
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
T_SPLIT = 10.0**4.5
CHUNK = 60_000_000
GAMMA_M1, PROTONMASS, BOLTZMANN, UNIT_V2 = 2.0 / 3.0, 1.67262192e-24, 1.380649e-16, 1.0e10
MU = 4.0 / (8.0 - 5.0 * 0.24)

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def snap_path(s):
    for fn in (f"snap_{s:03d}.hdf5", f"snap_{s}.hdf5"):
        p = SIMDIR / fn
        if p.exists():
            return p
    raise FileNotFoundError(s)


def process(s):
    out = DATA / f"gas_phase_allhalos_snap{s:03d}.npz"
    if out.exists():
        log(f"snap{s:03d}: cached, skipping")
        return
    snap, fof = snap_path(s), SIMDIR / f"fof_subhalo_tab_{s:03d}.hdf5"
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
    log(f"snap{s:03d} z={z:.3f}: {gids.size} band halos with a BH")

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
    log(f"snap{s:03d}: {gids.size} unthrottled")

    INT2POS = box / 2.0**32
    order = np.argsort(offt0[gids])
    g_s = gids[order]
    off_s, end_s = offt0[g_s], offt0[g_s] + lent0[g_s]
    pos_s, rcut_s = pos_g[g_s], RCUT * r200[g_s]
    lo_i, hi_i = int(off_s[0]), int(end_s[-1])
    log(f"snap{s:03d}: gas scan [{lo_i:,},{hi_i:,}) = {hi_i-lo_i:,} cells")

    n = gids.size
    m_cold = np.zeros(n)
    m_hot = np.zeros(n)
    s_xhi_cold = np.zeros(n)
    s_xhi_hot = np.zeros(n)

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
            u = p0["InternalEnergy"][start:stop][loc].astype(np.float64)
            T = GAMMA_M1 * u * UNIT_V2 * MU * PROTONMASS / BOLTZMANN
            xhi = 1.0 - hii
            cold = T < T_SPLIT
            if cold.any():
                np.add.at(m_cold, order[j][cold], mass[cold])
                np.add.at(s_xhi_cold, order[j][cold], (mass * xhi)[cold])
            hot = ~cold
            if hot.any():
                np.add.at(m_hot, order[j][hot], mass[hot])
                np.add.at(s_xhi_hot, order[j][hot], (mass * xhi)[hot])
            log(f"  snap{s:03d} chunk {start:,}: {nn.sum():,} non-EoS in aperture")

    m_all = m_cold + m_hot
    good = (m_all > 0) & (m_cold > 0) & (m_hot > 0)
    np.savez(out, z=z, gid=gids[good], lam=lam[good],
             f_cold=(m_cold / np.maximum(m_all, 1e-30))[good],
             xhi_cold=(s_xhi_cold / np.maximum(m_cold, 1e-30))[good],
             xhi_hot=(s_xhi_hot / np.maximum(m_hot, 1e-30))[good])
    log(f"snap{s:03d}: saved {int(good.sum())} halos")


for s in SNAPS:
    process(s)
log("all snapshots done")
