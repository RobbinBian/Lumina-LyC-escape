#!/usr/bin/env python3
"""Per-halo nuclear SFR for every snapshot, for the fig21k plane at all z.

nuclear_sfr_allz.py stored only lambda-binned medians, so the (lambda,
nuclear SFR, f_esc) plane could be built for snap116 alone. This repeats
that scan and keeps the per-halo values, which is what the plane needs.
Same aperture convention (each snapshot's own median BH_Hsml) and same
unthrottled-BH selection as fig21g-j.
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


def process(s):
    out = DATA / f"nuclear_sfr_perhalo_snap{s:03d}.npz"
    if out.exists():
        log(f"snap{s:03d}: cached, skipping")
        return
    ap = APERTURE_BY_SNAP[s]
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
    lent0, offt0 = lent[:, 0].astype(np.int64), offt[:, 0].astype(np.int64)
    lent5, offt5 = lent[:, 5].astype(np.int64), offt[:, 5].astype(np.int64)
    del lent, offt
    gids = band[lent5[band] > 0]
    log(f"snap{s:03d} z={z:.3f}: {gids.size} halos, aperture={ap*1000:.0f} pc")

    with h5py.File(snap, "r") as f:
        bm = f["PartType5"]["BH_Mass"][:].astype(np.float64)
        bmdot = f["PartType5"]["BH_Mdot"][:].astype(np.float64)
        bbondi = f["PartType5"]["BH_MdotBondi"][:].astype(np.float64)
        bedd = f["PartType5"]["BH_MdotEddington"][:].astype(np.float64)
        bpos = f["PartType5"]["IntCoordinates"][:]
    idx = np.array([offt5[g] + int(np.argmax(bm[offt5[g]:offt5[g] + lent5[g]])) for g in gids])
    lam = np.where(bedd[idx] > 0, bmdot[idx] / bedd[idx], 0.0)
    S = np.where(bbondi[idx] > 0, bmdot[idx] / bbondi[idx], np.nan)
    INT2POS = box / 2.0**32
    bh_pos = bpos[idx].astype(np.float64) * INT2POS
    del bm, bmdot, bbondi, bedd, bpos
    keep = np.isfinite(S) & (S > 0.95) & (lam > 0)
    gids, lam, bh_pos = gids[keep], lam[keep], bh_pos[keep]
    log(f"snap{s:03d}: {gids.size} unthrottled")

    a_now = 1.0 / (1.0 + z)
    order = np.argsort(offt0[gids])
    g_s = gids[order]
    off_s, end_s = offt0[g_s], offt0[g_s] + lent0[g_s]
    bh_s = bh_pos[order]
    lo_i, hi_i = int(off_s[0]), int(end_s[-1])
    sfr_nuc = np.zeros(gids.size)

    with h5py.File(snap, "r") as f:
        p0 = f["PartType0"]
        for start in range(lo_i, hi_i, CHUNK):
            stop = min(start + CHUNK, hi_i)
            sfr_c = p0["StarFormationRate"][start:stop]
            sel = sfr_c > 0
            if not sel.any():
                continue
            gidx = start + np.nonzero(sel)[0]
            v = sfr_c[sel].astype(np.float64)
            j = np.searchsorted(off_s, gidx, side="right") - 1
            ok = (j >= 0) & (gidx < end_s[np.clip(j, 0, None)])
            if not ok.any():
                continue
            j, v = j[ok], v[ok]
            pos = p0["IntCoordinates"][start:stop][sel][ok].astype(np.float64) * INT2POS
            dx = pos - bh_s[j]
            dx -= box * np.round(dx / box)
            r = np.sqrt((dx**2).sum(axis=1)) / h * a_now
            near = r < ap
            np.add.at(sfr_nuc, order[j][near], v[near])
            log(f"  snap{s:03d} chunk {start:,}: {near.sum():,} nuclear cells")

    np.savez(out, z=z, gid=gids, lam=lam, sfr_nuc=sfr_nuc, aperture_kpc=ap)
    log(f"snap{s:03d}: saved {gids.size} halos")


for s in SNAPS:
    process(s)
log("all snapshots done")
