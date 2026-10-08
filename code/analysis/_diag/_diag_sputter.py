"""How much dust does thermal sputtering actually remove, fast vs slow accretors?

COLT zeroes dust wherever T > T_sputter = 1e6 K (vars.cc:445, io.cc:797). This
rebuilds COLT ICs for a controlled sample of massive-band halos at z = 4.75,
recomputes the cell temperatures exactly as COLT does, and reports the share of
the dust mass that the cut removes. Dust mass per cell goes as DTM * Z * rho * V,
and the DTM factor is common to every cell so it cancels in the fraction.
"""
import sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
import numpy as np, h5py, hdf5plugin  # noqa: F401
from pathlib import Path
from config import get_groupcat_path, get_simpath, TABLES_DIR
from build_ics import build_ic_for_halo

SNAP = 121
N_PER_HALF = 25
OUT = Path("/orcd/pool/008/yuanbian/LyC/ics_sputter"); OUT.mkdir(parents=True, exist_ok=True)
T_SPUTTER, GAMMA, X0 = 1.0e6, 5.0/3.0, 0.76
MH, KB = 1.6726219e-24, 1.380649e-16

with h5py.File(get_groupcat_path(SNAP), "r") as g:
    h = float(g["Parameters"].attrs.get("HubbleParam", 0.6766))
    m200 = np.asarray(g["Group/Group_M_Crit200"][:], dtype=np.float64) * 1e10 / h
    bh_mdot = np.asarray(g["Group/GroupBHMdot"][:], dtype=np.float64)
    bh_mass = np.asarray(g["Group/GroupBHMass"][:], dtype=np.float64)
run = np.load(Path(TABLES_DIR) / f"runlist_snap{SNAP:03d}.npy", mmap_mode="r")
run = np.asarray(run, dtype=np.int64)

MDOT_UNIT = 1e10 / (0.978e9 / h)                      # 1e10 Msun / (0.978 Gyr/h) -> Msun/yr
EDD = 1.0 / (0.2 * 4.5e7)                             # eps_r = 0.2, t_Edd coefficient
lam = np.full(m200.shape, np.nan)
ok_bh = (bh_mass > 0) & (bh_mdot > 0)
lam[ok_bh] = (bh_mdot[ok_bh] * MDOT_UNIT) / (EDD * bh_mass[ok_bh] * 1e10 / h)

sel = np.zeros(m200.shape, bool); sel[run] = True
band = sel & (m200 >= 10**11.5) & np.isfinite(lam) & (lam > 0)
gids = np.nonzero(band)[0]
cut = float(np.median(lam[gids]))
slow = gids[lam[gids] < cut]; fast = gids[lam[gids] >= cut]
rng = np.random.default_rng(0)
pick = {"slow": rng.choice(slow, min(N_PER_HALF, slow.size), replace=False),
        "fast": rng.choice(fast, min(N_PER_HALF, fast.size), replace=False)}
print(f"massive band: {gids.size} halos, median lambda_Edd = {cut:.4g}", flush=True)

simpath = get_simpath(SNAP)
for tag, sample in pick.items():
    tot_all = tot_hot = tot_sfr = tot_sfr_hot = 0.0
    nfile = 0
    for gid in sample:
        try:
            p = build_ic_for_halo(simpath, SNAP, int(gid), str(OUT), verbose=False)
        except Exception as e:
            print(f"  gid {gid}: build failed {e}", flush=True); continue
        if p is None: continue
        with h5py.File(p, "r") as f:
            Z = np.asarray(f["Z"]); rho = np.asarray(f["rho"]); V = np.asarray(f["V"])
            e = np.asarray(f["e_int"]); xe = np.asarray(f["x_e"]); sfr = np.asarray(f["SFR"])
        Xc = X0 * (1.0 - np.clip(Z, 0, 0.999999999))
        mu = 4.0 / (1.0 + Xc * (3.0 + 4.0 * xe))
        T = (GAMMA - 1.0) * MH / KB * e * mu
        dm = np.clip(Z, 0, None) * rho * V                # dust mass up to the common DTM
        hot = T > T_SPUTTER; isf = sfr > 0
        tot_all += dm.sum(); tot_hot += dm[hot].sum()
        tot_sfr += dm[isf].sum(); tot_sfr_hot += dm[isf & hot].sum()
        nfile += 1
    print(f"\n=== {tag} accretors (n={nfile}) ===", flush=True)
    print(f"  dust mass with T > 1e6 K (sputtered): {100*tot_hot/tot_all:.3f}%", flush=True)
    print(f"  dust mass in star-forming cells:      {100*tot_sfr/tot_all:.3f}%", flush=True)
    if tot_sfr > 0:
        print(f"    of which sputtered:                 {100*tot_sfr_hot/tot_sfr:.3f}%", flush=True)
