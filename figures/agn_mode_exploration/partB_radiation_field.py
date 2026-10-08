#!/usr/bin/env python3
"""Part B: is the local RT radiation field elevated in rapid accretors?

Matched comparison at snap 116 (z=5.0), intermediate band (10^10.5-10^11.5).
Within 0.1-dex M200 x 0.5-dex SFR cells, take halos clearly below
(lambda <= 0.02) and clearly above (lambda >= 0.06) the fitted break
(lambda_0 = 0.049 at this z), and for each read its contiguous PartType0
slice: PhotonDensity (6 RT bins), Density, Masses, HII_Fraction,
StarFormationRate, IntCoordinates.

Per halo, within r < 0.25 R200 of the group position:
  - mass-weighted mean PhotonDensity per bin over NON-EoS cells
  - mass-weighted x_HI = 1 - HII_Fraction of non-EoS cells
  - EoS (SFR>0) mass fraction
Then compare the matched medians across the break.

Discriminator: AGN-radiation channel predicts elevated central photon
density and lower non-EoS x_HI in rapid accretors at matched (M, SFR);
the EoS-phase channel predicts the difference carried by the EoS fraction
with similar radiation in the non-EoS gas.
"""
import os
import time

import h5py
import hdf5plugin  # noqa: F401  -- StarFormationRate uses a plugin filter
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
FOF = "/home/yuanbian/project/LyC/simtree/above/fof_subhalo_tab_116.hdf5"
BAND_NPZ = "bh_p5_band_snap116.npz"
NG_READ = 20_000_000
LAM_SLOW, LAM_RAPID = 0.02, 0.08
K_PER_SIDE_PER_CELL = 12
RCUT = 0.25  # x R200


def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)


d = np.load(BAND_NPZ)
gids_band, lam_band, S_band = d["gid"].astype(np.int64), d["lam"], d["S"]
log(f"band halos with BH from part A: {gids_band.size}")

FOFC = "fof116_cols.npz"
if os.path.exists(FOFC):
    c = np.load(FOFC)
    h, box = float(c["h"]), float(c["box"])
    lent0, offt0, sfr, pos, r200 = c["lent0"], c["offt0"], c["sfr"], c["pos"], c["r200"]
    log("loaded cached FoF columns")
else:
    with h5py.File(FOF, "r") as g:
        h = float(g["Parameters"].attrs["HubbleParam"])
        box = float(g["Header"].attrs["BoxSize"])
        n = min(NG_READ, int(g["Header"].attrs["Ngroups_Total"]))
        lent0 = g["Group/GroupLenType"][:n, 0].astype(np.int64)
        log("read GroupLenType[:,0]")
        offt0 = g["Group/GroupOffsetType"][:n, 0].astype(np.int64)
        log("read GroupOffsetType[:,0]")
        sfr = g["Group/GroupSFR"][:n].astype(np.float64)
        log("read GroupSFR")
        pos = g["Group/GroupPos"][:n].astype(np.float64)
        log("read GroupPos")
        r200 = g["Group/Group_R_Crit200"][:n].astype(np.float64)
        log("read Group_R_Crit200")
    np.savez(FOFC, h=h, box=box, lent0=lent0, offt0=offt0, sfr=sfr, pos=pos, r200=r200)
    log("cached FoF columns")

m200 = d["m200"]
lam = lam_band
sel_ok = ((sfr[gids_band] > 0) & (r200[gids_band] > 0) & (lent0[gids_band] > 100)
          & np.isfinite(S_band) & (S_band > 0.95))  # pressure-criterion-untouched only
slow = sel_ok & (lam > 0) & (lam <= LAM_SLOW)
rapid = sel_ok & (lam >= LAM_RAPID)
log(f"candidates: slow {int(slow.sum())}, rapid {int(rapid.sum())}")

# matched cells: 0.1 dex in M200, 0.5 dex in SFR
lm = np.log10(m200)
ls = np.log10(sfr[gids_band])
rng = np.random.default_rng(42)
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

INT2POS = box / 2.0**32  # IntCoordinates -> ckpc/h


def halo_diagnostics(f0, idx):
    gid = gids_band[idx]
    a, ln = offt0[gid], lent0[gid]
    sl = slice(a, a + ln)
    pd = f0["PhotonDensity"][sl].astype(np.float64)
    dens = f0["Density"][sl].astype(np.float64)
    mass = f0["Masses"][sl].astype(np.float64)
    hii = f0["HII_Fraction"][sl].astype(np.float64)
    sfr_c = f0["StarFormationRate"][sl]
    ic = f0["IntCoordinates"][sl].astype(np.float64) * INT2POS
    dx = ic - pos[gid]
    dx -= box * np.round(dx / box)
    r = np.sqrt((dx**2).sum(axis=1))
    cen = r < RCUT * r200[gid]
    if cen.sum() < 20:
        return None
    eos = sfr_c > 0
    ncen = cen & ~eos
    if ncen.sum() < 10:
        return None
    w = mass[ncen]
    out = dict(
        gid=int(gid), lam=float(lam[idx]), S=float(S_band[idx]), m200=float(m200[idx]), sfr=float(sfr[gid]),
        n_cen=int(cen.sum()),
        eos_frac=float(mass[cen & eos].sum() / mass[cen].sum()),
        xhi_noneos=float(np.average(1.0 - hii[ncen], weights=w)),
        logdens_noneos=float(np.average(np.log10(dens[ncen]), weights=w)),
    )
    for b in range(6):
        out[f"pd{b}"] = float(np.average(pd[ncen, b], weights=w))
    return out


rows = []
order = np.concatenate([pick_s, pick_r])
side = np.array(["slow"] * pick_s.size + ["rapid"] * pick_r.size)
srt = np.argsort(offt0[gids_band[order]])  # sequential file access
with h5py.File(SNAP, "r") as f:
    f0 = f["PartType0"]
    for j, k in enumerate(srt):
        rec = halo_diagnostics(f0, order[k])
        if rec is not None:
            rec["side"] = side[k]
            rows.append(rec)
        if (j + 1) % 25 == 0:
            log(f"halos processed {j+1}/{order.size}")

log(f"final rows: {len(rows)}")
import json
with open("partB_rows_snap116.json", "w") as fh:
    json.dump(rows, fh)

# summary
def med(rows, side, key):
    v = [r[key] for r in rows if r["side"] == side]
    return np.median(v) if v else np.nan

print("\n=== matched medians (non-EoS gas within 0.25 R200) ===", flush=True)
keys = ["eos_frac", "xhi_noneos", "logdens_noneos"] + [f"pd{b}" for b in range(6)]
print(f"{'quantity':>16} {'slow':>12} {'rapid':>12} {'rapid/slow':>11}")
for k in keys:
    s_, r_ = med(rows, "slow", k), med(rows, "rapid", k)
    rat = r_ / s_ if (s_ not in (0.0,) and np.isfinite(s_)) else np.nan
    print(f"{k:>16} {s_:12.4g} {r_:12.4g} {rat:11.3f}", flush=True)
log("done")
