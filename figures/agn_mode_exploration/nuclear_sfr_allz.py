#!/usr/bin/env python3
"""Nuclear star formation rate vs accretion rate, all z, in absolute units.

Answers directly (no ratio, no proxy via halo-total SFR): how much star
formation, in Msun/yr, is happening within 1 BH_Hsml of the black hole,
summed from the StarFormationRate field of gas cells in that aperture --
same physical quantity and units as GroupSFR, just restricted to the
nuclear aperture instead of the whole halo. This replaces the earlier
compound f_nuc x total-SFR reasoning with a single directly-measured number.

Same halo band (10^10.5-11.5 Msun), same pressure-unsuppressed selection
(Mdot/MdotBondi > 0.95), same per-snapshot BH_Hsml aperture as
nuclear_concentration_allz.py / fig21j.
"""
import json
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
CHUNK = 100_000_000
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
    out = DATA / f"nuclear_sfr_binned_snap{s:03d}.npz"
    if out.exists():
        log(f"snap{s:03d}: cached, skipping")
        return

    aperture_kpc = APERTURE_BY_SNAP[s]
    snap = snap_path(s)
    fof = SIMDIR / f"fof_subhalo_tab_{s:03d}.hdf5"
    log(f"snap{s:03d}: {snap.name}  aperture={aperture_kpc*1000:.0f} pc")

    with h5py.File(fof, "r") as f:
        h = float(f["Parameters"].attrs["HubbleParam"])
        z = float(f["Header"].attrs["Redshift"])
        box = float(f["Header"].attrs["BoxSize"])
        m200_full = f["Group/Group_M_Crit200"][:].astype(np.float64) * 1e10 / h
        mask = (m200_full >= 10.0**MASS_LO) & (m200_full < 10.0**MASS_HI)
        band_idx_full = np.nonzero(mask)[0]
        hi = int(band_idx_full.max()) + 1
        lent = f["Group/GroupLenType"][:hi]
        offt = f["Group/GroupOffsetType"][:hi]
    lent0, offt0 = lent[:, 0].astype(np.int64), offt[:, 0].astype(np.int64)
    lent5, offt5 = lent[:, 5].astype(np.int64), offt[:, 5].astype(np.int64)
    del lent, offt

    gids = band_idx_full[(lent5[band_idx_full] > 0)]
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
    INT2POS = box / 2.0**32
    bh_pos = bpos_all[idx].astype(np.float64) * INT2POS
    del bm, bmdot, bbondi, bedd, bpos_all
    log(f"snap{s:03d}: BH lambda/S computed")

    order = np.argsort(offt0[gids])
    g_sorted = gids[order]
    off_sorted = offt0[g_sorted]
    end_sorted = off_sorted + lent0[g_sorted]
    bh_sorted = bh_pos[order]
    lo_i = int(off_sorted[0]) if off_sorted.size else 0
    hi_i = int(end_sorted[-1]) if end_sorted.size else 0
    log(f"snap{s:03d}: gas scan range [{lo_i:,}, {hi_i:,}) = {hi_i-lo_i:,} cells")

    sfr_nuc = np.zeros(gids.size)

    if hi_i > lo_i:
        with h5py.File(snap, "r") as f:
            p0 = f["PartType0"]
            for start in range(lo_i, hi_i, CHUNK):
                stop = min(start + CHUNK, hi_i)
                sfr_chunk = p0["StarFormationRate"][start:stop]
                sel = sfr_chunk > 0
                if not sel.any():
                    log(f"  chunk {start:,}-{stop:,}: no star-forming cells")
                    continue
                idx_local = np.nonzero(sel)[0]
                gidx = start + idx_local
                sfr_v = sfr_chunk[sel].astype(np.float64)
                pos = p0["IntCoordinates"][start:stop][sel].astype(np.float64) * INT2POS

                j = np.searchsorted(off_sorted, gidx, side="right") - 1
                ok = (j >= 0) & (gidx < end_sorted[np.clip(j, 0, None)])
                if not ok.any():
                    log(f"  chunk {start:,}-{stop:,}: {sel.sum()} SF cells, none in band")
                    continue
                j, pos, sfr_v = j[ok], pos[ok], sfr_v[ok]

                dx = pos - bh_sorted[j]
                dx -= box * np.round(dx / box)
                r_kpc = np.sqrt((dx**2).sum(axis=1)) / h * a_now
                near = r_kpc < aperture_kpc

                np.add.at(sfr_nuc, order[j][near], sfr_v[near])
                log(f"  chunk {start:,}-{stop:,}: {sel.sum()} SF cells, {ok.sum()} in band, {near.sum()} nuclear")

    live = np.isfinite(S) & (S > 0.95) & (lam > 0)
    xc = np.sqrt(LAM_EDGES[1:] * LAM_EDGES[:-1])
    med_sfr_nuc = np.full(xc.size, np.nan)
    n_halo = np.zeros(xc.size, dtype=np.int64)
    for i, (a_, b_) in enumerate(zip(LAM_EDGES[:-1], LAM_EDGES[1:])):
        m = live & (lam >= a_) & (lam < b_)
        n_halo[i] = m.sum()
        if m.sum() >= 30:
            med_sfr_nuc[i] = np.median(sfr_nuc[m])

    np.savez(out, z=z, lam_edges=LAM_EDGES, med_sfr_nuc=med_sfr_nuc, n_halo=n_halo,
             n_live=int(live.sum()), aperture_kpc=aperture_kpc)
    log(f"snap{s:03d}: saved")


for s in SNAPS:
    process_snapshot(s)
log("all snapshots done")
