"""How far below T_sputter do the EoS (star-forming) cells actually sit?"""
import sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import numpy as np, h5py, hdf5plugin  # noqa: F401
from pathlib import Path
import thesan_python.colt_thesan as ct
from config import get_groupcat_path, get_simpath, TABLES_DIR

SNAP, N, RMAX = 121, 25, 2.0
GAMMA, X0, MH, KB = 5.0/3.0, 0.76, 1.6726219e-24, 1.380649e-16
with h5py.File(get_groupcat_path(SNAP), "r") as g:
    h = float(g["Parameters"].attrs.get("HubbleParam", 0.6766))
    m200 = np.asarray(g["Group/Group_M_Crit200"][:], float) * 1e10 / h
    bm, bd = (np.asarray(g[f"Group/GroupBH{k}"][:], float) for k in ("Mass", "Mdot"))
run = np.asarray(np.load(Path(TABLES_DIR)/f"runlist_snap{SNAP:03d}.npy", mmap_mode="r"), dtype=np.int64)
lam = np.full(m200.shape, np.nan); ok = (bm > 0) & (bd > 0)
lam[ok] = (bd[ok]*1e10/(0.978e9/h)) / ((1/(0.2*4.5e7))*bm[ok]*1e10/h)
sel = np.zeros(m200.shape, bool); sel[run] = True
gids = np.nonzero(sel & (m200 >= 10**11.5) & np.isfinite(lam) & (lam > 0))[0]
pick = np.random.default_rng(0).choice(gids, N, replace=False)

base = get_simpath(SNAP); cosmo = ct._get_cosmology_and_units(base, SNAP)
Ts, Tn, wS = [], [], []
for gid in pick:
    try:
        c, r200 = ct._get_halo_center_and_r200(base, SNAP, int(gid), "halo", cosmo)
        gd = ct._load_gas_data(base, SNAP, int(gid), "halo", cosmo, c, RMAX*r200)
        if gd is None: continue
    except Exception as e:
        print(f"  gid {gid}: {e}"); continue
    Z, e, xe, s = gd["Z"], gd["e_int"], gd["x_e"], gd["SFR"]
    Xc = X0*(1.0-np.clip(Z, 0, 0.999999999))
    T = (GAMMA-1.0)*MH/KB*e*(4.0/(1.0+Xc*(3.0+4.0*xe)))
    S = s > 0
    Ts.append(T[S]); Tn.append(T[~S]); wS.append(np.clip(Z,0,None)[S])
Ts = np.concatenate(Ts); Tn = np.concatenate(Tn)
print(f"产星(EoS)网格: n={Ts.size:,}")
for q in (50, 90, 99, 99.9, 100):
    print(f"   T 第 {q:>5}% 分位 = {np.percentile(Ts, q):.3e} K")
print(f"   超过 1e6 K 的网格数 = {int((Ts > 1e6).sum())}  ({100*(Ts>1e6).mean():.4f}%)")
print(f"   最高 T / T_sputter  = {Ts.max()/1e6:.3f}")
print(f"\n非产星网格: n={Tn.size:,}, 中位 T = {np.median(Tn):.3e} K, >1e6 占 {100*(Tn>1e6).mean():.2f}%")
