#!/usr/bin/env python3
"""Gas properties of the LyC-blocking region vs accretion rate, all redshifts.

Same measurement as gas_props_allhalos.py (snap116 only), extended to every
SNAPS epoch so the trends can be shown as one median curve per redshift in
the fig21c house style rather than a single-redshift density map.

Every band halo (10^10.5-11.5 Msun) with an unthrottled black hole; no
matching, no subsampling. Per halo, over gas within 0.25 R200:
    eos_frac        EoS (SFR>0) mass fraction of the aperture
    xhi_noneos      mass-weighted 1 - HII_Fraction of non-EoS gas
    logdens_noneos  mass-weighted log10 density of non-EoS gas
    logT            mass-weighted log10 T of non-EoS gas
Saved per halo, so medians (or anything else) can be re-derived without
re-scanning 1.4e10 gas cells.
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
    out = DATA / f"gas_props_allhalos_snap{s:03d}.npz"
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

    a_now = 1.0 / (1.0 + z)
    INT2POS = box / 2.0**32
    order = np.argsort(offt0[gids])
    g_s = gids[order]
    off_s, end_s = offt0[g_s], offt0[g_s] + lent0[g_s]
    pos_s, rcut_s = pos_g[g_s], RCUT * r200[g_s]
    lo_i, hi_i = int(off_s[0]), int(end_s[-1])
    log(f"snap{s:03d}: gas scan [{lo_i:,},{hi_i:,}) = {hi_i-lo_i:,} cells")

    n = gids.size
    m_tot = np.zeros(n); m_eos = np.zeros(n); m_non = np.zeros(n)
    s_xhi = np.zeros(n); s_ldn = np.zeros(n); s_T = np.zeros(n)

    with h5py.File(snap, "r") as f:
        p0 = f["PartType0"]
        for start in range(lo_i, hi_i, CHUNK):
            stop = min(start + CHUNK, hi_i)
            gidx = np.arange(start, stop)
            j = np.searchsorted(off_s, gidx, side="right") - 1
            ok = (j >= 0) & (gidx < end_s[np.clip(j, 0, None)])
            if not ok.any():
                continue
            loc = np.nonzero(ok)[0]; j = j[ok]
            xyz = p0["IntCoordinates"][start:stop][loc].astype(np.float64) * INT2POS
            dx = xyz - pos_s[j]
            dx -= box * np.round(dx / box)
            near = np.sqrt((dx**2).sum(axis=1)) < rcut_s[j]
            if not near.any():
                continue
            loc, j = loc[near], j[near]
            mass = p0["Masses"][start:stop][loc].astype(np.float64)
            sfr_c = p0["StarFormationRate"][start:stop][loc]
            np.add.at(m_tot, order[j], mass)
            is_eos = sfr_c > 0
            if is_eos.any():
                np.add.at(m_eos, order[j][is_eos], mass[is_eos])
            nn = ~is_eos
            if nn.any():
                jn, mn, locn = j[nn], mass[nn], loc[nn]
                hii = p0["HII_Fraction"][start:stop][locn].astype(np.float64)
                dens = p0["Density"][start:stop][locn].astype(np.float64)
                u = p0["InternalEnergy"][start:stop][locn].astype(np.float64)
                T = GAMMA_M1 * u * UNIT_V2 * MU * PROTONMASS / BOLTZMANN
                np.add.at(m_non, order[jn], mn)
                np.add.at(s_xhi, order[jn], mn * (1.0 - hii))
                np.add.at(s_ldn, order[jn], mn * np.log10(np.maximum(dens, 1e-30)))
                np.add.at(s_T, order[jn], mn * T)
            log(f"  snap{s:03d} chunk {start:,}: {near.sum():,} in aperture")

    good = (m_tot > 0) & (m_non > 0)
    np.savez(out, z=z, gid=gids[good], lam=lam[good],
             eos_frac=(m_eos / np.maximum(m_tot, 1e-30))[good],
             xhi_noneos=(s_xhi / np.maximum(m_non, 1e-30))[good],
             logdens_noneos=(s_ldn / np.maximum(m_non, 1e-30))[good],
             logT=np.log10(np.maximum((s_T / np.maximum(m_non, 1e-30))[good], 1.0)))
    log(f"snap{s:03d}: saved {int(good.sum())} halos")


for s in SNAPS:
    process(s)
log("all snapshots done")
