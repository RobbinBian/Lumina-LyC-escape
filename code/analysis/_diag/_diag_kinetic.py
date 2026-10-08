"""Which black holes are in the kinetic (ADIOS wind) mode, per halo-mass band?

chi = min[0.002 (M_BH/1e8 Msun)^2, 0.1]; kinetic when lambda_Edd < chi.
Uses individual PartType5 black holes, not the group-summed fields.
"""
import sys; sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import numpy as np, h5py, hdf5plugin  # noqa: F401
from config import get_simpath, get_groupcat_path

SNAP = 121
with h5py.File(get_groupcat_path(SNAP), "r") as g:
    h = float(g["Parameters"].attrs.get("HubbleParam", 0.6766))
    m200 = np.asarray(g["Group/Group_M_Crit200"][:], float) * 1e10 / h
    lentype = g["Group/GroupLenType"][:, 5]
    off = np.concatenate([[0], np.cumsum(lentype)])

with h5py.File(f"{get_simpath(SNAP)}/snap_{SNAP:03d}.hdf5", "r") as f:
    P = f["PartType5"]
    print("PartType5 fields:", sorted(P.keys())[:20], flush=True)
    mbh = np.asarray(P["BH_Mass"][:], float) * 1e10 / h
    mdot = np.asarray(P["BH_Mdot"][:], float)
    has_ck = "BH_CumEgyInjection_QM" in P or "BH_CumEgyInjection_RM" in P
    cum_rm = np.asarray(P["BH_CumEgyInjection_RM"][:], float) if "BH_CumEgyInjection_RM" in P else None

# h cancels in the rate unit: (1e10 Msun/h) / (0.978 Gyr/h). An earlier
# version of this diagnostic divided by h here and so ran 1/h low.
MDOT_UNIT = 1e10 / 0.978e9
EDD = 1.11e-8                                   # Msun/yr per Msun of BH, eps_r = 0.2
lam = np.where(mbh > 0, mdot * MDOT_UNIT / (EDD * mbh), np.nan)
chi = np.minimum(0.002 * (mbh / 1e8) ** 2, 0.1)
kin = lam < chi

# map each BH to its group via GroupLenType offsets
gid_of_bh = np.repeat(np.arange(len(lentype)), lentype)
n = min(gid_of_bh.size, mbh.size)
gid_of_bh, mbhc, lamc, chic, kinc = gid_of_bh[:n], mbh[:n], lam[:n], chi[:n], kin[:n]
mh = m200[gid_of_bh]

print(f"\n{'band':<22}{'N_BH':>9}{'med M_BH':>12}{'med chi':>11}{'med lam':>11}{'kinetic':>10}")
for lo, hi, tag in ((9.5,10.5,"<10^10.5"), (10.5,11.5,"10^10.5-11.5"), (11.5,15.0,">=10^11.5")):
    s = (mh >= 10**lo) & (mh < 10**hi) & np.isfinite(lamc) & (lamc > 0)
    if s.sum()==0: continue
    print(f"{tag:<22}{int(s.sum()):>9,}{np.median(mbhc[s]):>12.3e}"
          f"{np.median(chic[s]):>11.2e}{np.median(lamc[s]):>11.2e}{100*kinc[s].mean():>9.3f}%")
print(f"\nM_BH 达到 chi 触顶 (7.07e8 Msun) 的黑洞数: {int((mbhc>=7.07e8).sum()):,} / {mbhc.size:,}")
if cum_rm is not None:
    c = cum_rm[:n]
    print(f"带非零累积 radio/kinetic 注入能量的黑洞: {int((c>0).sum()):,} ({100*(c>0).mean():.4f}%)")
    for lo, hi, tag in ((10.5,11.5,"10^10.5-11.5"), (11.5,15.0,">=10^11.5")):
        s = (mh >= 10**lo) & (mh < 10**hi)
        if s.sum(): print(f"   {tag}: {100*(c[s]>0).mean():.4f}%  ({int((c[s]>0).sum()):,}/{int(s.sum()):,})")
