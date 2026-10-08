#!/usr/bin/env python3
"""Gas properties of the LyC-blocking region vs black-hole accretion rate.

No matching, no paired samples: halos are drawn at random within each
lambda_Edd bin and each one's gas is measured directly. The reader needs
only one sentence of method ("up to N halos drawn at random per accretion-
rate bin"), instead of cell sizes, per-cell quotas and a pairing seed.

The argument this supports does not need a control sample at all: if the
gas were being collisionally ionized, its temperature would have to rise.
That is a constraint on ionization physics, independent of whatever drives
lambda_Edd.

Per halo, over gas within 0.25 R200 (the region whose opacity sets the
halo escape fraction), separating the effective-EoS cells (SFR > 0, which
COLT treats as transparent) from the rest:
    eos_frac        EoS mass fraction of the aperture
    xhi_noneos      mass-weighted 1 - HII_Fraction of non-EoS gas
    logdens_noneos  mass-weighted log10 density of non-EoS gas
    logT            mass-weighted log10 T of non-EoS gas
"""
import json
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
PER_BIN = 120
LAM_EDGES = np.logspace(-2.6, -0.3, 26)
RCUT = 0.25
GAMMA_M1, PROTONMASS, BOLTZMANN, UNIT_V2 = 2.0 / 3.0, 1.67262192e-24, 1.380649e-16, 1.0e10


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


b = np.load("data/bh_band_snap116.npz")
c = np.load("data/fof116_cols.npz")
gids_all, lam_all, S_all = b["gid"].astype(np.int64), b["lam"], b["S"]
box = float(c["box"])
lent0, offt0, pos_g, r200 = c["lent0"], c["offt0"], c["pos"], c["r200"]

h = 0.6766
a_now = 1.0 / (1.0 + 4.9999)
live = np.isfinite(S_all) & (S_all > 0.95) & (lam_all > 0) & (lent0[gids_all] > 50)
rng = np.random.default_rng(1)
pick = []
for a_, b_ in zip(LAM_EDGES[:-1], LAM_EDGES[1:]):
    m = np.nonzero(live & (lam_all >= a_) & (lam_all < b_))[0]
    if m.size == 0:
        continue
    pick += list(rng.choice(m, min(PER_BIN, m.size), replace=False))
pick = np.array(pick)
log(f"{pick.size} halos drawn (up to {PER_BIN} per lambda bin)")

INT2POS = box / 2.0**32
MU = 4.0 / (8.0 - 5.0 * 0.24)
rows = []
order = np.argsort(offt0[gids_all[pick]])
with h5py.File(SNAP, "r") as f:
    f0 = f["PartType0"]
    for n, k in enumerate(order):
        i = pick[k]
        g = gids_all[i]
        sl = slice(offt0[g], offt0[g] + lent0[g])
        u = f0["InternalEnergy"][sl].astype(np.float64)
        mass = f0["Masses"][sl].astype(np.float64)
        hii = f0["HII_Fraction"][sl].astype(np.float64)
        dens = f0["Density"][sl].astype(np.float64)
        sfr_c = f0["StarFormationRate"][sl]
        xyz = f0["IntCoordinates"][sl].astype(np.float64) * INT2POS
        dx = xyz - pos_g[g]
        dx -= box * np.round(dx / box)
        r = np.sqrt((dx**2).sum(axis=1))
        cen = r < RCUT * r200[g]
        if cen.sum() < 20:
            continue
        eos = sfr_c > 0
        ncen = cen & ~eos
        if ncen.sum() < 10:
            continue
        T = GAMMA_M1 * u * UNIT_V2 * MU * PROTONMASS / BOLTZMANN
        w = mass[ncen]
        rows.append(dict(
            gid=int(g), lam=float(lam_all[i]),
            eos_frac=float(mass[cen & eos].sum() / mass[cen].sum()),
            xhi_noneos=float(np.average(1.0 - hii[ncen], weights=w)),
            logdens_noneos=float(np.average(np.log10(dens[ncen]), weights=w)),
            logT=float(np.log10(np.average(T[ncen], weights=w))),
        ))
        if (n + 1) % 200 == 0:
            log(f"{n+1}/{pick.size}")

json.dump(rows, open("data/gas_props_vs_lambda_snap116.json", "w"))
log(f"saved {len(rows)} halos")
