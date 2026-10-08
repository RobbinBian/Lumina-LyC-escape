"""Dust mass removed by thermal sputtering (T > 1e6 K), fast vs slow accretors.

Reads the same gas cells COLT is given (same centre, same rmax cut) and adds the
cell masses the IC writer drops, so dust mass can be weighted as Z * m_cell.
Temperature follows COLT exactly (io.cc:682-683) with hydrogen_fraction = 0.76,
and constant_temperature_SFR / T_floor / T_ceiling are all off in our config.
"""
import sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import numpy as np, h5py, hdf5plugin  # noqa: F401
from pathlib import Path
import thesan_python.colt_thesan as ct
from thesan_python import snapshot
from config import get_groupcat_path, get_simpath, TABLES_DIR

SNAP, N_PER_HALF, RMAX_FACTOR = 121, 25, 2.0
T_SPUTTER, GAMMA, X0 = 1.0e6, 5.0/3.0, 0.76
MH, KB = 1.6726219e-24, 1.380649e-16

with h5py.File(get_groupcat_path(SNAP), "r") as g:
    h = float(g["Parameters"].attrs.get("HubbleParam", 0.6766))
    m200 = np.asarray(g["Group/Group_M_Crit200"][:], dtype=np.float64) * 1e10 / h
    bh_mdot = np.asarray(g["Group/GroupBHMdot"][:], dtype=np.float64)
    bh_mass = np.asarray(g["Group/GroupBHMass"][:], dtype=np.float64)
run = np.asarray(np.load(Path(TABLES_DIR) / f"runlist_snap{SNAP:03d}.npy", mmap_mode="r"), dtype=np.int64)

MDOT_UNIT = 1e10 / (0.978e9 / h)
EDD = 1.0 / (0.2 * 4.5e7)
lam = np.full(m200.shape, np.nan)
ok = (bh_mass > 0) & (bh_mdot > 0)
lam[ok] = (bh_mdot[ok] * MDOT_UNIT) / (EDD * bh_mass[ok] * 1e10 / h)
sel = np.zeros(m200.shape, bool); sel[run] = True
gids = np.nonzero(sel & (m200 >= 10**11.5) & np.isfinite(lam) & (lam > 0))[0]
cut = float(np.median(lam[gids]))
rng = np.random.default_rng(0)
pick = {"slow": rng.choice(gids[lam[gids] < cut], N_PER_HALF, replace=False),
        "fast": rng.choice(gids[lam[gids] >= cut], N_PER_HALF, replace=False)}
print(f"massive band: {gids.size} halos, median lambda_Edd = {cut:.4g}", flush=True)

base = get_simpath(SNAP)
cosmo = ct._get_cosmology_and_units(base, SNAP)
for tag, sample in pick.items():
    tot = hot = sfr_m = sfr_hot = 0.0; n = 0
    for gid in sample:
        try:
            centre, r200 = ct._get_halo_center_and_r200(base, SNAP, int(gid), "halo", cosmo)
            rmax = RMAX_FACTOR * r200
            gd = ct._load_gas_data(base, SNAP, int(gid), "halo", cosmo, centre, rmax)
            if gd is None: continue
            d = snapshot.loadHalo(base, SNAP, int(gid), "gas", fields=["Coordinates", "Masses"])
            dr = ct.minimal_image(np.asarray(d["Coordinates"], float) - centre, cosmo["box_phys_kpc"])
            keep = np.linalg.norm(dr, axis=1) <= rmax
            m = np.asarray(d["Masses"], float)[keep] * (1e10 / h)
            Z, e, xe, s = gd["Z"], gd["e_int"], gd["x_e"], gd["SFR"]
            if m.size != Z.size:
                print(f"  gid {gid}: size mismatch {m.size} vs {Z.size}", flush=True); continue
        except Exception as exc:
            print(f"  gid {gid}: {type(exc).__name__} {exc}", flush=True); continue
        Xc = X0 * (1.0 - np.clip(Z, 0, 0.999999999))
        T = (GAMMA - 1.0) * MH / KB * e * (4.0 / (1.0 + Xc * (3.0 + 4.0 * xe)))
        dm = np.clip(Z, 0, None) * m
        H = T > T_SPUTTER; S = s > 0
        tot += dm.sum(); hot += dm[H].sum(); sfr_m += dm[S].sum(); sfr_hot += dm[S & H].sum(); n += 1
    print(f"\n=== {tag} (n={n}) ===", flush=True)
    print(f"  dust mass with T > 1e6 K:        {100*hot/tot:7.3f}%", flush=True)
    print(f"  dust mass in star-forming cells: {100*sfr_m/tot:7.3f}%", flush=True)
    if sfr_m > 0:
        print(f"    of which sputtered:            {100*sfr_hot/sfr_m:7.3f}%", flush=True)
    print(f"  non-SF dust sputtered:           {100*(hot-sfr_hot)/max(tot-sfr_m,1e-30):7.3f}%", flush=True)
