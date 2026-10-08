#!/usr/bin/env python3
"""Nuclear concentration of recent star formation vs black-hole accretion rate.

For every halo in the 10^10.5-10^11.5 band that hosts a black hole, we take
all star particles younger than 10 Myr and ask what fraction of their mass
lies within 1 physical kpc of the black hole:

    f_nuc = M_star^young(< 1 kpc of BH) / M_star^young(whole halo)

Total recent star formation divides out, so no matching, no cell binning and
no subsampling is needed: the confound that rapid accretors might simply form
more stars is removed by construction rather than by pairing halos.

1 kpc physical is the scale BH_Density itself is measured on (BH_Hsml median
~967 pc at z=5.0); stellar gravitational softening is 296 physical pc, so
nothing finer is resolved and nothing finer is claimed.

Single sequential pass over PartType4 in chunks, filtering to young stars
first (~1% of particles), which is far cheaper than 4.7e5 random halo slices.
"""
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
FOF = "/home/yuanbian/project/LyC/simtree/above/fof_subhalo_tab_116.hdf5"
APERTURE_KPC = 1.0
YOUNG_MYR = 10.0
CHUNK = 40_000_000


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


b = np.load("data/bh_band_snap116.npz")
c = np.load("data/fof116_cols.npz")
s = np.load("data/fof116_stars.npz")
gids = b["gid"].astype(np.int64)
lam, S = b["lam"], b["S"]
lent4, offt4 = s["lent4"], s["offt4"]
lent5, offt5 = c["lent5"], c["offt5"]
box = float(c["box"])

with h5py.File(FOF, "r") as f:
    h = float(f["Parameters"].attrs["HubbleParam"])
    Om0 = float(f["Parameters"].attrs["Omega0"])
    OmL = float(f["Parameters"].attrs["OmegaLambda"])
    z = float(f["Header"].attrs["Redshift"])
a_now = 1.0 / (1.0 + z)
H0_Gyr = 100.0 * h / 977.79
t_of_a = lambda a: (2.0 / (3.0 * H0_Gyr * np.sqrt(OmL))) * np.arcsinh(np.sqrt(OmL / Om0) * a**1.5)
t_now = t_of_a(a_now)
a_cut = float(((np.sinh((t_now - YOUNG_MYR / 1000.0) * 1.5 * H0_Gyr * np.sqrt(OmL))
                / np.sqrt(OmL / Om0))) ** (2.0 / 3.0))
log(f"z={z:.4f}, t={t_now:.4f} Gyr, young means a_form > {a_cut:.6f}")

INT2POS = box / 2.0**32

# black-hole position per band halo
with h5py.File(SNAP, "r") as f:
    bm = f["PartType5"]["BH_Mass"][:].astype(np.float64)
    bpos_all = f["PartType5"]["IntCoordinates"][:]
bh_idx = np.array([offt5[g] + int(np.argmax(bm[offt5[g]:offt5[g] + lent5[g]])) for g in gids])
bh_pos = bpos_all[bh_idx].astype(np.float64) * INT2POS
del bm, bpos_all
log("black-hole positions done")

# halo lookup for a star index: gid_of[star] via searchsorted on sorted offsets
order = np.argsort(offt4[gids])
g_sorted = gids[order]
off_sorted = offt4[g_sorted]
end_sorted = off_sorted + lent4[g_sorted]
bh_sorted = bh_pos[order]
lo_idx, hi_idx = off_sorted[0], end_sorted[-1]
log(f"scanning PartType4 [{lo_idx}, {hi_idx})")

m_young_nuc = np.zeros(gids.size)
m_young_tot = np.zeros(gids.size)

with h5py.File(SNAP, "r") as f:
    p4 = f["PartType4"]
    for start in range(lo_idx, hi_idx, CHUNK):
        stop = min(start + CHUNK, hi_idx)
        aform = p4["GFM_StellarFormationTime"][start:stop]
        sel = aform > a_cut          # young, and >0 excludes wind particles
        if not sel.any():
            log(f"chunk {start}-{stop}: none young")
            continue
        idx_local = np.nonzero(sel)[0]
        gidx = start + idx_local
        pos = p4["IntCoordinates"][start:stop][sel].astype(np.float64) * INT2POS
        mass = p4["Masses"][start:stop][sel].astype(np.float64) * 1e10 / h

        j = np.searchsorted(off_sorted, gidx, side="right") - 1
        ok = (j >= 0) & (gidx < end_sorted[np.clip(j, 0, None)])
        if not ok.any():
            log(f"chunk {start}-{stop}: {sel.sum()} young, none in band")
            continue
        j, pos, mass = j[ok], pos[ok], mass[ok]

        dx = pos - bh_sorted[j]
        dx -= box * np.round(dx / box)
        r_kpc = np.sqrt((dx**2).sum(axis=1)) / h * a_now

        np.add.at(m_young_tot, order[j], mass)
        near = r_kpc < APERTURE_KPC
        np.add.at(m_young_nuc, order[j][near], mass[near])
        log(f"chunk {start}-{stop}: {sel.sum()} young, {ok.sum()} in band")

np.savez("data/nuclear_concentration_snap116.npz",
         gid=gids, lam=lam, S=S,
         m_young_nuc=m_young_nuc, m_young_tot=m_young_tot)
log("saved")

has = m_young_tot > 0
f_nuc = np.where(has, m_young_nuc / np.maximum(m_young_tot, 1e-30), np.nan)
print(f"\nhalos with any young stars: {has.sum()} / {gids.size}")
live = has & np.isfinite(S) & (S > 0.95) & (lam > 0)
e = np.logspace(-3.0, -0.5, 12)
xc = np.sqrt(e[1:] * e[:-1])
print(f"\n{'lambda':>9} {'N':>7} {'med f_nuc':>10} {'16%':>8} {'84%':>8}")
for a_, b_, x in zip(e[:-1], e[1:], xc):
    m = live & (lam >= a_) & (lam < b_)
    if m.sum() < 30:
        continue
    q = np.percentile(f_nuc[m], [16, 50, 84])
    print(f"{x:9.4f} {m.sum():7d} {q[1]:10.3f} {q[0]:8.3f} {q[2]:8.3f}")
