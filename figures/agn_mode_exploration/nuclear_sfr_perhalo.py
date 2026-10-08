#!/usr/bin/env python3
"""Per-halo nuclear SFR at snap116, for the (lambda, nuclear SFR, f_esc) plane.

nuclear_sfr_allz.py only stored lambda-binned medians; the heatmap needs the
per-halo values, so this repeats that measurement for one snapshot and keeps
every halo's number.
"""
import json, time
import h5py, hdf5plugin  # noqa: F401
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
CHUNK = 100_000_000
APERTURE = json.load(open("data/bh_hsml_per_snap.json"))["116"]["hsml_median_kpc"]
Z = 4.9999


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


b = np.load("data/bh_band_snap116.npz")
c = np.load("data/fof116_cols.npz")
gids_all, lam_all, S_all = b["gid"].astype(np.int64), b["lam"], b["S"]
box = float(c["box"])
lent0, offt0 = c["lent0"], c["offt0"]
h, a_now = 0.6766, 1.0 / (1.0 + Z)

live = np.isfinite(S_all) & (S_all > 0.95) & (lam_all > 0)
gids, lam = gids_all[live], lam_all[live]
log(f"{gids.size} halos, aperture={APERTURE*1000:.0f} pc")

with h5py.File(SNAP, "r") as f:
    bm = f["PartType5"]["BH_Mass"][:].astype(np.float64)
    bpos = f["PartType5"]["IntCoordinates"][:]
lent5, offt5 = c["lent5"], c["offt5"]
idx = np.array([offt5[g] + int(np.argmax(bm[offt5[g]:offt5[g] + lent5[g]])) for g in gids])
INT2POS = box / 2.0**32
bh_pos = bpos[idx].astype(np.float64) * INT2POS
del bm, bpos

order = np.argsort(offt0[gids])
off_s, end_s = offt0[gids[order]], offt0[gids[order]] + lent0[gids[order]]
bh_s = bh_pos[order]
lo_i, hi_i = int(off_s[0]), int(end_s[-1])
sfr_nuc = np.zeros(gids.size)

with h5py.File(SNAP, "r") as f:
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
        near = r < APERTURE
        np.add.at(sfr_nuc, order[j][near], v[near])
        log(f"  chunk {start:,}: {near.sum():,} nuclear cells")

np.savez("data/nuclear_sfr_perhalo_snap116.npz", gid=gids, lam=lam, sfr_nuc=sfr_nuc)
log(f"saved {gids.size} halos")
