#!/usr/bin/env python3
"""Part C: is the central gas of rapid accretors collisionally or photo-ionized?

Part B showed that at matched (M200, SFR) the non-EoS central gas of rapid
accretors is 14x less neutral at the same density, with a LOWER RT photon
density. The photon density is not a clean source probe (in M1, freely
streaming gas has N = F/c while optically thick gas piles photons up), so
temperature is the discriminator:

  photoionized  -> T ~ 10^4 K
  collisionally ionized -> T > 10^4.5 K

Quasar-mode thermal feedback injects 0.02 dm c^2 into the ~128 neighbouring
cells, so rapid accretors have injected more. If their central gas is hot,
the ionization is thermal-feedback driven, not radiation driven.

Also correlates the ionization with each halo's cumulative injected
quasar-mode energy (BH_CumEgyInjection_QM) at fixed (M200, SFR).
"""
import os
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
BAND_NPZ = "bh_p5_band_snap116.npz"
FOFC = "fof116_cols.npz"
LAM_SLOW, LAM_RAPID = 0.02, 0.08
K_PER_SIDE_PER_CELL = 12
RCUT = 0.25

# code internal energy -> K, fully ionized primordial mu
GAMMA_MINUS1 = 2.0 / 3.0
PROTONMASS = 1.67262192e-24
BOLTZMANN = 1.380649e-16
UNIT_V2 = 1.0e10  # (km/s)^2 -> (cm/s)^2


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


d = np.load(BAND_NPZ)
gids_band, lam_band, S_band = d["gid"].astype(np.int64), d["lam"], d["S"]
qm_band = d["bh_cumegyinjection_qm"]
m200 = d["m200"]

c = np.load(FOFC)
box = float(c["box"])
lent0, offt0, sfr, pos, r200 = c["lent0"], c["offt0"], c["sfr"], c["pos"], c["r200"]
log("loaded cached FoF columns")

sel_ok = ((sfr[gids_band] > 0) & (r200[gids_band] > 0) & (lent0[gids_band] > 100)
          & np.isfinite(S_band) & (S_band > 0.95))
slow = sel_ok & (lam_band > 0) & (lam_band <= LAM_SLOW)
rapid = sel_ok & (lam_band >= LAM_RAPID)

lm, ls = np.log10(m200), np.log10(sfr[gids_band])
rng = np.random.default_rng(42)  # same draw as part B
pick_s, pick_r = [], []
for m0 in np.arange(10.5, 11.5, 0.1):
    in_m = (lm >= m0) & (lm < m0 + 0.1)
    for s0 in np.arange(-1.5, 3.0, 0.5):
        in_c = in_m & (ls >= s0) & (ls < s0 + 0.5)
        cs, cr = np.nonzero(in_c & slow)[0], np.nonzero(in_c & rapid)[0]
        if cs.size >= 2 and cr.size >= 2:
            k = min(K_PER_SIDE_PER_CELL, cs.size, cr.size)
            pick_s += list(rng.choice(cs, k, replace=False))
            pick_r += list(rng.choice(cr, k, replace=False))
pick_s, pick_r = np.array(pick_s), np.array(pick_r)
log(f"matched picks: {pick_s.size} slow + {pick_r.size} rapid")

INT2POS = box / 2.0**32


def diag(f0, idx):
    gid = gids_band[idx]
    a, ln = offt0[gid], lent0[gid]
    sl = slice(a, a + ln)
    u = f0["InternalEnergy"][sl].astype(np.float64)
    mass = f0["Masses"][sl].astype(np.float64)
    hii = f0["HII_Fraction"][sl].astype(np.float64)
    sfr_c = f0["StarFormationRate"][sl]
    ic = f0["IntCoordinates"][sl].astype(np.float64) * INT2POS
    dx = ic - pos[gid]
    dx -= box * np.round(dx / box)
    r = np.sqrt((dx**2).sum(axis=1))
    cen = r < RCUT * r200[gid]
    ncen = cen & (sfr_c <= 0)
    if ncen.sum() < 10:
        return None
    # mu: fully ionized H+He primordial
    mu = 4.0 / (8.0 - 5.0 * (1.0 - 0.76))
    T = GAMMA_MINUS1 * u * UNIT_V2 * mu * PROTONMASS / BOLTZMANN
    w = mass[ncen]
    Tn = T[ncen]
    return dict(
        gid=int(gid), lam=float(lam_band[idx]), qm=float(qm_band[idx]),
        m200=float(m200[idx]), sfr=float(sfr[gid]),
        logT=float(np.log10(np.average(Tn, weights=w))),
        f_T45=float(w[Tn > 10**4.5].sum() / w.sum()),
        f_T5=float(w[Tn > 1e5].sum() / w.sum()),
        xhi=float(np.average(1.0 - hii[ncen], weights=w)),
    )


rows = []
order = np.concatenate([pick_s, pick_r])
side = np.array(["slow"] * pick_s.size + ["rapid"] * pick_r.size)
srt = np.argsort(offt0[gids_band[order]])
with h5py.File(SNAP, "r") as f:
    f0 = f["PartType0"]
    for j, k in enumerate(srt):
        rec = diag(f0, order[k])
        if rec is not None:
            rec["side"] = side[k]
            rows.append(rec)
        if (j + 1) % 50 == 0:
            log(f"{j+1}/{order.size}")
log(f"rows: {len(rows)}")

import json
json.dump(rows, open("partC_rows_snap116.json", "w"))


def med(s, k):
    v = [r[k] for r in rows if r["side"] == s]
    return np.median(v) if v else np.nan


print("\n=== non-EoS gas within 0.25 R200, matched (M200, SFR) ===", flush=True)
print(f"{'quantity':>10} {'slow':>12} {'rapid':>12}")
for k in ("logT", "f_T45", "f_T5", "xhi"):
    print(f"{k:>10} {med('slow',k):12.4g} {med('rapid',k):12.4g}", flush=True)

qs = np.array([r["qm"] for r in rows])
xh = np.array([r["xhi"] for r in rows])
lt = np.array([r["logT"] for r in rows])
ok = qs > 0
if ok.sum() > 20:
    print(f"\nSpearman-ish rank corr over all {int(ok.sum())} matched halos:", flush=True)
    from scipy.stats import spearmanr
    print(f"  cumulative QM energy vs x_HI : rho = {spearmanr(qs[ok], xh[ok]).correlation:+.3f}")
    print(f"  cumulative QM energy vs logT : rho = {spearmanr(qs[ok], lt[ok]).correlation:+.3f}")
    print(f"  logT vs x_HI                 : rho = {spearmanr(lt, xh).correlation:+.3f}")
log("done")
