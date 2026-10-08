#!/usr/bin/env python3
"""Rebuild the particle-level evidence data in one pass (snap 116, z=5.0).

Consolidates what parts A-D did separately, so PartType0 is read once rather
than three times, and writes the products next to this script rather than to
an ephemeral scratch area.

Selections are identical to the original runs, so the numbers quoted in
Section 4.1 reproduce exactly:
  band      10^10.5 <= M200 < 10^11.5, dominant BH per FoF group
  matched   0.1-dex M200 x 0.5-dex SFR cells, >=2 per side, <=12 drawn per side
  sides     slow lambda <= 0.02, rapid lambda >= 0.08, both with S > 0.95
  aperture  r < 0.25 R200, non-EoS (SFR == 0) cells only
"""
import json
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

t0 = time.time()
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
FOF = "/home/yuanbian/project/LyC/simtree/above/fof_subhalo_tab_116.hdf5"
CAT = "/home/yuanbian/orcd/pool/LyC/catalogs/ion_116_dustfree.hdf5"

NG_READ = 20_000_000
BAND = (10.5, 11.5)
LAM_SLOW, LAM_RAPID = 0.02, 0.08
S_MIN = 0.95
K_PER_CELL = 12
RCUT = 0.25
MU_ION = 4.0 / (8.0 - 5.0 * (1.0 - 0.76))
GAMMA_M1, PROTONMASS, BOLTZMANN, UNIT_V2 = 2.0 / 3.0, 1.67262192e-24, 1.380649e-16, 1.0e10


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


# ---- FoF columns -----------------------------------------------------------
fof_npz = DATA / "fof116_cols.npz"
if fof_npz.exists():
    c = np.load(fof_npz)
    box = float(c["box"])
    lent0, offt0, lent5, offt5, sfr, pos, r200, m200_all = (
        c["lent0"], c["offt0"], c["lent5"], c["offt5"], c["sfr"], c["pos"], c["r200"], c["m200_all"])
    log("loaded cached FoF columns")
else:
    with h5py.File(FOF, "r") as g:
        h = float(g["Parameters"].attrs["HubbleParam"])
        box = float(g["Header"].attrs["BoxSize"])
        n = min(NG_READ, int(g["Header"].attrs["Ngroups_Total"]))
        lent = g["Group/GroupLenType"][:n]
        log("read GroupLenType")
        offt = g["Group/GroupOffsetType"][:n]
        log("read GroupOffsetType")
        sfr = g["Group/GroupSFR"][:n].astype(np.float64)
        pos = g["Group/GroupPos"][:n].astype(np.float64)
        r200 = g["Group/Group_R_Crit200"][:n].astype(np.float64)
        m200_all = g["Group/Group_M_Crit200"][:n].astype(np.float64) * 1e10 / h
        log("read SFR/Pos/R200/M200")
    lent0, offt0 = lent[:, 0].astype(np.int64), offt[:, 0].astype(np.int64)
    lent5, offt5 = lent[:, 5].astype(np.int64), offt[:, 5].astype(np.int64)
    del lent, offt
    np.savez(fof_npz, box=box, lent0=lent0, offt0=offt0, lent5=lent5, offt5=offt5,
             sfr=sfr, pos=pos, r200=r200, m200_all=m200_all)
    log("cached FoF columns")

# ---- black holes -----------------------------------------------------------
bh_npz = DATA / "bh_band_snap116.npz"
if bh_npz.exists():
    b = np.load(bh_npz)
    gids, lam, S, mbh, qm, m200 = b["gid"], b["lam"], b["S"], b["mbh"], b["qm"], b["m200"]
    log("loaded cached BH arrays")
else:
    with h5py.File(SNAP, "r") as f:
        p5 = {k: f["PartType5"][k][:].astype(np.float64) for k in
              ("BH_Mass", "BH_Mdot", "BH_MdotBondi", "BH_MdotEddington",
               "BH_CumEgyInjection_QM", "BH_CumEgyInjection_RM")}
    log(f"read PartType5 ({p5['BH_Mass'].size} BHs)")
    print("  BHs with any kinetic-mode injection:",
          int((p5["BH_CumEgyInjection_RM"] > 0).sum()), "/", p5["BH_Mass"].size, flush=True)
    lm_all = np.log10(np.maximum(m200_all, 1.0))
    band = (lm_all >= BAND[0]) & (lm_all < BAND[1]) & (lent5 > 0)
    gids = np.nonzero(band)[0]
    idx = np.array([offt5[g] + int(np.argmax(p5["BH_Mass"][offt5[g]:offt5[g] + lent5[g]]))
                    for g in gids])
    mdot, bondi, medd = p5["BH_Mdot"][idx], p5["BH_MdotBondi"][idx], p5["BH_MdotEddington"][idx]
    lam = np.where(medd > 0, mdot / medd, 0.0)
    S = np.where(bondi > 0, mdot / bondi, np.nan)
    mbh, qm, m200 = p5["BH_Mass"][idx], p5["BH_CumEgyInjection_QM"][idx], m200_all[gids]
    np.savez(bh_npz, gid=gids, lam=lam, S=S, mbh=mbh, qm=qm, m200=m200)
    log(f"cached BH arrays for {gids.size} band halos")

# ---- catalog f_esc join (panel a) ------------------------------------------
join_npz = DATA / "fesc_join_snap116.npz"
if join_npz.exists():
    j = np.load(join_npz)
    lam_j, S_j, fe_j = j["lam"], j["S"], j["fesc"]
    log("loaded cached f_esc join")
else:
    with h5py.File(CAT, "r") as f:
        cg = np.asarray(f["gid"][:], dtype=np.int64)
        fe = np.clip(np.asarray(f["f_esc"][:], dtype=np.float64), 0, 1)
    _, i1, i2 = np.intersect1d(gids, cg, return_indices=True)
    lam_j, S_j, fe_j = lam[i1], S[i1], fe[i2]
    np.savez(join_npz, lam=lam_j, S=S_j, fesc=fe_j)
    log(f"cached f_esc join ({lam_j.size} halos)")

# ---- matched halo diagnostics ----------------------------------------------
rows_json = DATA / "matched_rows_snap116.json"
if rows_json.exists():
    rows = json.load(open(rows_json))
    log(f"loaded cached matched rows ({len(rows)})")
else:
    ok = ((sfr[gids] > 0) & (r200[gids] > 0) & (lent0[gids] > 100)
          & np.isfinite(S) & (S > S_MIN))
    slow = ok & (lam > 0) & (lam <= LAM_SLOW)
    rapid = ok & (lam >= LAM_RAPID)
    lm, ls = np.log10(m200), np.log10(np.maximum(sfr[gids], 1e-30))
    rng = np.random.default_rng(42)
    ps, pr = [], []
    for m0 in np.arange(BAND[0], BAND[1], 0.1):
        in_m = (lm >= m0) & (lm < m0 + 0.1)
        for s0 in np.arange(-1.5, 3.0, 0.5):
            in_c = in_m & (ls >= s0) & (ls < s0 + 0.5)
            cs, cr = np.nonzero(in_c & slow)[0], np.nonzero(in_c & rapid)[0]
            if cs.size >= 2 and cr.size >= 2:
                k = min(K_PER_CELL, cs.size, cr.size)
                ps += list(rng.choice(cs, k, replace=False))
                pr += list(rng.choice(cr, k, replace=False))
    ps, pr = np.array(ps), np.array(pr)
    log(f"matched picks: {ps.size} slow + {pr.size} rapid")

    I2P = box / 2.0**32
    order = np.concatenate([ps, pr])
    side = np.array(["slow"] * ps.size + ["rapid"] * pr.size)
    rows = []
    with h5py.File(SNAP, "r") as f:
        f0 = f["PartType0"]
        for j_, k in enumerate(np.argsort(offt0[gids[order]])):
            i = order[k]
            g = gids[i]
            sl = slice(offt0[g], offt0[g] + lent0[g])
            u = f0["InternalEnergy"][sl].astype(np.float64)
            mass = f0["Masses"][sl].astype(np.float64)
            hii = f0["HII_Fraction"][sl].astype(np.float64)
            dens = f0["Density"][sl].astype(np.float64)
            sf = f0["StarFormationRate"][sl]
            xyz = f0["IntCoordinates"][sl].astype(np.float64) * I2P
            dx = xyz - pos[g]
            dx -= box * np.round(dx / box)
            r = np.sqrt((dx**2).sum(axis=1))
            cen = r < RCUT * r200[g]
            eos = sf > 0
            ncen = cen & ~eos
            if ncen.sum() < 10 or cen.sum() < 20:
                continue
            T = GAMMA_M1 * u * UNIT_V2 * MU_ION * PROTONMASS / BOLTZMANN
            w, Tn, xn = mass[ncen], T[ncen], 1.0 - hii[ncen]
            cold = Tn < 10**4.5
            rec = dict(
                side=str(side[k]), gid=int(g), lam=float(lam[i]), S=float(S[i]),
                mbh=float(mbh[i]), qm=float(qm[i]), m200=float(m200[i]), sfr=float(sfr[g]),
                eos_frac=float(mass[cen & eos].sum() / mass[cen].sum()),
                logdens_noneos=float(np.average(np.log10(dens[ncen]), weights=w)),
                xhi_noneos=float(np.average(xn, weights=w)),
                logT=float(np.log10(np.average(Tn, weights=w))),
                fcold=float(w[cold].sum() / w.sum()),
                xhi_cold=float(np.average(xn[cold], weights=w[cold])) if cold.sum() else np.nan,
                xhi_hot=float(np.average(xn[~cold], weights=w[~cold])) if (~cold).sum() else np.nan,
            )
            rows.append(rec)
            if (j_ + 1) % 50 == 0:
                log(f"halos {j_+1}/{order.size}")
    json.dump(rows, open(rows_json, "w"))
    log(f"cached matched rows ({len(rows)})")

# ---- summary ---------------------------------------------------------------
g_ = lambda s, k: np.array([r[k] for r in rows if r["side"] == s and np.isfinite(r[k])])
print("\n=== matched medians (non-EoS gas, r < 0.25 R200) ===", flush=True)
print(f"{'quantity':>16} {'slow':>12} {'rapid':>12} {'ratio':>9}")
for k in ("eos_frac", "logdens_noneos", "xhi_noneos", "logT", "fcold", "xhi_cold", "xhi_hot"):
    s_, r_ = np.median(g_("slow", k)), np.median(g_("rapid", k))
    print(f"{k:>16} {s_:12.5g} {r_:12.5g} {r_/s_:9.3f}", flush=True)
log("done")
