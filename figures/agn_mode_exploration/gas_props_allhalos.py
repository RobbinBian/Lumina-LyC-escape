#!/usr/bin/env python3
"""Gas properties of the LyC-blocking region vs accretion rate: ALL halos.

No matching and no subsampling. Every band halo (10^10.5-11.5 Msun) hosting
an unthrottled black hole is measured, so the method reduces to one line:
"gas within 0.25 R200 of every halo in the band".

Single sequential pass over PartType0 with per-halo accumulation, rather
than 4.7e5 random per-halo slice reads, which is what makes the full sample
affordable. Mass-weighted sums are accumulated per halo and divided at the
end:
    eos_frac        EoS (SFR>0) mass fraction of the aperture
    xhi_noneos      mass-weighted 1 - HII_Fraction of non-EoS gas
    logdens_noneos  mass-weighted log10 density of non-EoS gas
    logT            mass-weighted log10 T of non-EoS gas

The argument this supports needs no control sample: collisional ionization
requires the gas to be hot, whatever sets lambda_Edd.
"""
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
RCUT = 0.25
CHUNK = 60_000_000
GAMMA_M1, PROTONMASS, BOLTZMANN, UNIT_V2 = 2.0 / 3.0, 1.67262192e-24, 1.380649e-16, 1.0e10
MU = 4.0 / (8.0 - 5.0 * 0.24)
Z = 4.9999


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


b = np.load("data/bh_band_snap116.npz")
c = np.load("data/fof116_cols.npz")
gids_all, lam_all, S_all = b["gid"].astype(np.int64), b["lam"], b["S"]
box = float(c["box"])
lent0, offt0, pos_g, r200 = c["lent0"], c["offt0"], c["pos"], c["r200"]

live = np.isfinite(S_all) & (S_all > 0.95) & (lam_all > 0) & (lent0[gids_all] > 50)
gids = gids_all[live]
lam = lam_all[live]
log(f"{gids.size} halos (all of them, no sampling)")

order = np.argsort(offt0[gids])
g_sorted = gids[order]
off_sorted = offt0[g_sorted]
end_sorted = off_sorted + lent0[g_sorted]
pos_sorted = pos_g[g_sorted]
rcut_sorted = RCUT * r200[g_sorted]
lo_i, hi_i = int(off_sorted[0]), int(end_sorted[-1])
log(f"gas scan range [{lo_i:,}, {hi_i:,}) = {hi_i-lo_i:,} cells")

n = gids.size
m_tot = np.zeros(n)      # all cells in aperture
m_eos = np.zeros(n)      # EoS cells in aperture
m_non = np.zeros(n)      # non-EoS mass
s_xhi = np.zeros(n)      # sum m * x_HI  (non-EoS)
s_ldn = np.zeros(n)      # sum m * log10 rho
s_T = np.zeros(n)        # sum m * T

INT2POS = box / 2.0**32
with h5py.File(SNAP, "r") as f:
    p0 = f["PartType0"]
    for start in range(lo_i, hi_i, CHUNK):
        stop = min(start + CHUNK, hi_i)
        gidx = np.arange(start, stop)
        j = np.searchsorted(off_sorted, gidx, side="right") - 1
        ok = (j >= 0) & (gidx < end_sorted[np.clip(j, 0, None)])
        if not ok.any():
            log(f"  chunk {start:,}-{stop:,}: none in band")
            continue
        loc = np.nonzero(ok)[0]
        j = j[ok]
        xyz = p0["IntCoordinates"][start:stop][loc].astype(np.float64) * INT2POS
        dx = xyz - pos_sorted[j]
        dx -= box * np.round(dx / box)
        r = np.sqrt((dx**2).sum(axis=1))
        near = r < rcut_sorted[j]
        if not near.any():
            log(f"  chunk {start:,}-{stop:,}: {ok.sum()} in band, none in aperture")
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
            jn, mn = j[nn], mass[nn]
            locn = loc[nn]
            hii = p0["HII_Fraction"][start:stop][locn].astype(np.float64)
            dens = p0["Density"][start:stop][locn].astype(np.float64)
            u = p0["InternalEnergy"][start:stop][locn].astype(np.float64)
            T = GAMMA_M1 * u * UNIT_V2 * MU * PROTONMASS / BOLTZMANN
            np.add.at(m_non, order[jn], mn)
            np.add.at(s_xhi, order[jn], mn * (1.0 - hii))
            np.add.at(s_ldn, order[jn], mn * np.log10(np.maximum(dens, 1e-30)))
            np.add.at(s_T, order[jn], mn * T)
        log(f"  chunk {start:,}-{stop:,}: {near.sum():,} cells in aperture")

good = (m_tot > 0) & (m_non > 0)
np.savez("data/gas_props_allhalos_snap116.npz",
         gid=gids[good], lam=lam[good],
         eos_frac=(m_eos / np.maximum(m_tot, 1e-30))[good],
         xhi_noneos=(s_xhi / np.maximum(m_non, 1e-30))[good],
         logdens_noneos=(s_ldn / np.maximum(m_non, 1e-30))[good],
         logT=np.log10(np.maximum((s_T / np.maximum(m_non, 1e-30))[good], 1.0)))
log(f"saved {int(good.sum())} halos")
