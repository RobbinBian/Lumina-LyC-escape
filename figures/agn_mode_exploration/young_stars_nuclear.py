#!/usr/bin/env python3
"""Is young stellar mass concentrated near the black hole in rapid accretors?

Tests the confound raised: gas inflow could simultaneously feed the BH
(raising BH_Density, hence lambda) AND trigger a nuclear starburst whose own
young stars photoionize the surrounding gas -- with the black hole just a
bystander tracer of the inflow, not the ionizing agent.

Aperture: 1 physical kpc around the dominant black hole's own position,
matching the scale BH_Density itself is measured on (BH_Hsml median ~967 pc,
16-84% range 659-1445 pc at z=5.0) -- NOT a smaller "nuclear" scale, because
stellar gravitational softening is 296 physical pc at this redshift and
BH_Density's own kernel already sits nowhere near it. Any claim finer than
~1 kpc is not resolved.

Sample: the exact slow/rapid matched halos from matched_rows_snap116.json
(same M200 x SFR matching as fig21h/i), so this is apples-to-apples with the
gas diagnostics already measured for the same halos.
"""
import json
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
FOF = "/home/yuanbian/project/LyC/simtree/above/fof_subhalo_tab_116.hdf5"
APERTURE_KPC_PHYS = 1.0
YOUNG_MYR = 10.0


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


rows = json.load(open("data/matched_rows_snap116.json"))
gids_all = np.array([r["gid"] for r in rows], dtype=np.int64)

with h5py.File(FOF, "r") as g:
    h = float(g["Parameters"].attrs["HubbleParam"])
    Om0 = float(g["Parameters"].attrs["Omega0"])
    OmL = float(g["Parameters"].attrs["OmegaLambda"])
    z = float(g["Header"].attrs["Redshift"])
    box = float(g["Header"].attrs["BoxSize"])
    n = int(gids_all.max()) + 1
    lent4 = g["Group/GroupLenType"][:n, 4].astype(np.int64)
    offt4 = g["Group/GroupOffsetType"][:n, 4].astype(np.int64)
    lent5 = g["Group/GroupLenType"][:n, 5].astype(np.int64)
    offt5 = g["Group/GroupOffsetType"][:n, 5].astype(np.int64)
log(f"z={z:.4f} h={h:.4f} Om0={Om0:.5f} OmL={OmL:.5f}")

a_now = 1.0 / (1.0 + z)


def cosmic_time_Gyr(a):
    # flat LCDM closed form
    H0_Gyr = 100.0 * h * 1.0227e-3  # km/s/Mpc -> 1/Gyr  (1/(km/s/Mpc) = 977.8 Gyr)
    return (2.0 / (3.0 * H0_Gyr * np.sqrt(OmL))) * np.arcsinh(np.sqrt(OmL / Om0) * a**1.5)


t_now = cosmic_time_Gyr(a_now)
log(f"cosmic time at z={z:.3f}: {t_now:.4f} Gyr")

with h5py.File(SNAP, "r") as f:
    bm = f["PartType5"]["BH_Mass"][:].astype(np.float64)
    bpos_int = f["PartType5"]["IntCoordinates"][:]
    p4 = f["PartType4"]
    star_mass = p4["Masses"]
    star_a = p4["GFM_StellarFormationTime"]
    star_pos = p4["IntCoordinates"]
    log("opened PartType4/5")

    INT2POS = box / 2.0**32

    def bh_pos_of(gid):
        a, ln = offt5[gid], lent5[gid]
        k = a + int(np.argmax(bm[a:a + ln]))
        return bpos_int[k].astype(np.float64) * INT2POS

    results = {}
    for gid in gids_all:
        a4, l4 = offt4[gid], lent4[gid]
        if l4 == 0:
            results[int(gid)] = (0.0, 0.0)
            continue
        sl = slice(a4, a4 + l4)
        sa = star_a[sl].astype(np.float64)  # scale factor at formation; <0 = wind particle
        real = sa > 0
        if real.sum() == 0:
            results[int(gid)] = (0.0, 0.0)
            continue
        pos = star_pos[sl][real].astype(np.float64) * INT2POS
        mass = star_mass[sl][real].astype(np.float64) * 1e10 / h  # Msun

        bhp = bh_pos_of(gid)
        dx = pos - bhp
        dx -= box * np.round(dx / box)
        r_ckpc_h = np.sqrt((dx**2).sum(axis=1))
        r_phys_kpc = r_ckpc_h / h * a_now
        in_ap = r_phys_kpc < APERTURE_KPC_PHYS

        age_Gyr = t_now - cosmic_time_Gyr(sa[real])
        young = in_ap & (age_Gyr * 1000.0 < YOUNG_MYR)

        results[int(gid)] = (float(mass[in_ap].sum()), float(mass[young].sum()))
        if len(results) % 100 == 0:
            log(f"{len(results)}/{gids_all.size} halos")

log(f"done, {len(results)} halos")
json.dump(results, open("data/young_stars_1kpc_snap116.json", "w"))

for r in rows:
    m_tot, m_young = results.get(r["gid"], (np.nan, np.nan))
    r["m_star_1kpc"] = m_tot
    r["m_young_1kpc"] = m_young

gv = lambda s, k: np.array([r[k] for r in rows if r["side"] == s and np.isfinite(r[k])])
print("\n=== stellar mass within 1 physical kpc of the black hole ===")
print(f"{'quantity':>18} {'slow (med)':>12} {'rapid (med)':>12} {'ratio':>8}")
for k in ("m_star_1kpc", "m_young_1kpc"):
    s_, r_ = gv("slow", k), gv("rapid", k)
    ms, mr = np.median(s_), np.median(r_)
    print(f"{k:>18} {ms:12.4e} {mr:12.4e} {mr/ms if ms>0 else float('nan'):8.2f}")

s_, r_ = gv("slow", "m_young_1kpc"), gv("rapid", "m_young_1kpc")
print(f"\nfraction of halos with ANY young (<10Myr) mass within 1 kpc of BH:")
print(f"  slow:  {np.mean(s_ > 0):.3f}  (n={s_.size})")
print(f"  rapid: {np.mean(r_ > 0):.3f}  (n={r_.size})")

from scipy.stats import mannwhitneyu
if (s_ > 0).sum() > 5 and (r_ > 0).sum() > 5:
    u = mannwhitneyu(s_, r_, alternative="two-sided")
    print(f"\nMann-Whitney U (m_young_1kpc, slow vs rapid): p = {u.pvalue:.4f}")
