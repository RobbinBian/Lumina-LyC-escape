#!/usr/bin/env python3
"""Nuclear concentration of recent star formation vs accretion rate, all z.

Repeats nuclear_concentration.py (single snap116 check) across every SNAPS
epoch the paper's fig21c/f use, so the mechanism is not asserted from one
redshift. For each snapshot: every halo in the 10^10.5-10^11.5 band hosting
a black hole, no matching, no subsampling. For each such halo,

    f_nuc = M_star^young(< aperture of BH) / M_star^young(whole halo)

young = age < 10 Myr. The aperture is that snapshot's OWN median BH_Hsml
(the BH_Density kernel scale, DesNumNgbBlackHole=128 neighbours), not a
fixed 1 kpc: BH_Hsml shrinks from 999 pc at z=4.75 to 665 pc at z=8.90
(cosmic mean density grows as (1+z)^3), so a fixed aperture would drift
away from "the black hole's own accretion scale" at higher z -- checked
directly, and confirmed to bias the earlier fixed-1kpc run toward showing
spuriously higher nuclear concentration at high z, in the same direction as
the R200-shrinkage effect. Values are pre-measured and cached in
data/bh_hsml_per_snap.json. Only halos whose dominant BH is not pressure-
throttled (Mdot/MdotBondi > 0.95) are kept, exactly as in fig21g-j.

Per snapshot this saves a compact lambda-binned table (frac_any, aggregate
f_nuc, N) rather than full per-halo arrays, since the multi-z plot only needs
the binned curves.
"""
import json
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
SIMDIR = Path("/home/yuanbian/project/LyC/simtree/above")
SNAPS = (57, 74, 92, 97, 111, 116, 121)
MASS_LO, MASS_HI = 10.5, 11.5
YOUNG_MYR = 10.0
CHUNK = 40_000_000
LAM_EDGES = np.logspace(-2.6, -0.3, 26)
APERTURE_BY_SNAP = {int(k): v["hsml_median_kpc"]
                    for k, v in json.load(open(DATA / "bh_hsml_per_snap.json")).items()}

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def snap_path(s):
    for fn in (f"snap_{s:03d}.hdf5", f"snap_{s}.hdf5"):
        p = SIMDIR / fn
        if p.exists():
            return p
    raise FileNotFoundError(s)


def process_snapshot(s):
    out = DATA / f"nuclear_conc_binned_snap{s:03d}_hsmlap.npz"
    if out.exists():
        log(f"snap{s:03d}: cached, skipping")
        return

    aperture_kpc = APERTURE_BY_SNAP[s]
    snap = snap_path(s)
    fof = SIMDIR / f"fof_subhalo_tab_{s:03d}.hdf5"
    log(f"snap{s:03d}: {snap.name}  aperture={aperture_kpc*1000:.0f} pc (own BH_Hsml median)")

    with h5py.File(fof, "r") as f:
        h = float(f["Parameters"].attrs["HubbleParam"])
        Om0 = float(f["Parameters"].attrs["Omega0"])
        OmL = float(f["Parameters"].attrs["OmegaLambda"])
        z = float(f["Header"].attrs["Redshift"])
        box = float(f["Header"].attrs["BoxSize"])
        m200_full = f["Group/Group_M_Crit200"][:].astype(np.float64) * 1e10 / h
        log(f"snap{s:03d}: read M200 ({m200_full.size} groups)")
        mask = (m200_full >= 10.0**MASS_LO) & (m200_full < 10.0**MASS_HI)
        band_idx_full = np.nonzero(mask)[0]
        if band_idx_full.size == 0:
            log(f"snap{s:03d}: no halos in band, skipping")
            return
        hi = int(band_idx_full.max()) + 1
        lent = f["Group/GroupLenType"][:hi]
        offt = f["Group/GroupOffsetType"][:hi]
        sfr = f["Group/GroupSFR"][:hi].astype(np.float64)
        pos_all = f["Group/GroupPos"][:hi].astype(np.float64)
        log(f"snap{s:03d}: read Len/Offset/SFR/Pos for {hi} groups")
    lent0, offt0 = lent[:, 0].astype(np.int64), offt[:, 0].astype(np.int64)
    lent4, offt4 = lent[:, 4].astype(np.int64), offt[:, 4].astype(np.int64)
    lent5, offt5 = lent[:, 5].astype(np.int64), offt[:, 5].astype(np.int64)
    del lent, offt

    gids = band_idx_full[(lent5[band_idx_full] > 0)]
    if gids.size == 0:
        log(f"snap{s:03d}: no band halos host a BH, skipping")
        return
    log(f"snap{s:03d}: {gids.size} band halos with a BH")

    a_now = 1.0 / (1.0 + z)
    with h5py.File(snap, "r") as f:
        bm = f["PartType5"]["BH_Mass"][:].astype(np.float64)
        bmdot = f["PartType5"]["BH_Mdot"][:].astype(np.float64)
        bbondi = f["PartType5"]["BH_MdotBondi"][:].astype(np.float64)
        bedd = f["PartType5"]["BH_MdotEddington"][:].astype(np.float64)
        bpos_all = f["PartType5"]["IntCoordinates"][:]
    idx = np.array([offt5[g] + int(np.argmax(bm[offt5[g]:offt5[g] + lent5[g]])) for g in gids])
    lam = np.where(bedd[idx] > 0, bmdot[idx] / bedd[idx], 0.0)
    S = np.where(bbondi[idx] > 0, bmdot[idx] / bbondi[idx], np.nan)
    bh_pos = bpos_all[idx].astype(np.float64)
    del bm, bmdot, bbondi, bedd, bpos_all
    log(f"snap{s:03d}: BH lambda/S computed")

    INT2POS = box / 2.0**32
    bh_pos = bh_pos * INT2POS

    H0_Gyr = 100.0 * h / 977.79
    t_of_a = lambda a: (2.0 / (3.0 * H0_Gyr * np.sqrt(OmL))) * np.arcsinh(np.sqrt(OmL / Om0) * a**1.5)
    t_now = t_of_a(a_now)
    a_cut = float((np.sinh((t_now - YOUNG_MYR / 1000.0) * 1.5 * H0_Gyr * np.sqrt(OmL))
                   / np.sqrt(OmL / Om0)) ** (2.0 / 3.0))
    log(f"snap{s:03d}: z={z:.4f} t={t_now:.4f} Gyr a_cut={a_cut:.6f}")

    order = np.argsort(offt4[gids])
    g_sorted = gids[order]
    off_sorted = offt4[g_sorted]
    end_sorted = off_sorted + lent4[g_sorted]
    bh_sorted = bh_pos[order]
    lo_i, hi_i = int(off_sorted[0]) if off_sorted.size else 0, int(end_sorted[-1]) if end_sorted.size else 0

    m_young_nuc = np.zeros(gids.size)
    m_young_tot = np.zeros(gids.size)

    if hi_i > lo_i:
        with h5py.File(snap, "r") as f:
            p4 = f["PartType4"]
            for start in range(lo_i, hi_i, CHUNK):
                stop = min(start + CHUNK, hi_i)
                aform = p4["GFM_StellarFormationTime"][start:stop]
                sel = aform > a_cut
                if not sel.any():
                    continue
                idx_local = np.nonzero(sel)[0]
                gidx = start + idx_local
                pos = p4["IntCoordinates"][start:stop][sel].astype(np.float64) * INT2POS
                mass = p4["Masses"][start:stop][sel].astype(np.float64) * 1e10 / h

                j = np.searchsorted(off_sorted, gidx, side="right") - 1
                ok = (j >= 0) & (gidx < end_sorted[np.clip(j, 0, None)])
                if not ok.any():
                    continue
                j, pos, mass = j[ok], pos[ok], mass[ok]

                dx = pos - bh_sorted[j]
                dx -= box * np.round(dx / box)
                r_kpc = np.sqrt((dx**2).sum(axis=1)) / h * a_now

                np.add.at(m_young_tot, order[j], mass)
                near = r_kpc < aperture_kpc
                np.add.at(m_young_nuc, order[j][near], mass[near])
            log(f"snap{s:03d}: PartType4 scan done [{lo_i},{hi_i})")

    live = (m_young_tot > 0) & np.isfinite(S) & (S > 0.95) & (lam > 0)
    f_nuc = np.where(live, m_young_nuc / np.maximum(m_young_tot, 1e-30), np.nan)
    lam_l = lam[live]

    xc = np.sqrt(LAM_EDGES[1:] * LAM_EDGES[:-1])
    frac_any = np.full(xc.size, np.nan)
    agg = np.full(xc.size, np.nan)
    n_halo = np.zeros(xc.size, dtype=np.int64)
    for i, (a_, b_) in enumerate(zip(LAM_EDGES[:-1], LAM_EDGES[1:])):
        m = (lam_l >= a_) & (lam_l < b_)
        n_halo[i] = m.sum()
        if m.sum() >= 30:
            frac_any[i] = np.mean(f_nuc[live][m] > 0)
            agg[i] = m_young_nuc[live][m].sum() / m_young_tot[live][m].sum()

    np.savez(out, z=z, lam_edges=LAM_EDGES, frac_any=frac_any, agg=agg, n_halo=n_halo,
             n_live=int(live.sum()), n_band=int(gids.size), aperture_kpc=aperture_kpc)
    log(f"snap{s:03d}: saved ({int(live.sum())} unsuppressed live halos)")


for s in SNAPS:
    process_snapshot(s)
log("all snapshots done")
