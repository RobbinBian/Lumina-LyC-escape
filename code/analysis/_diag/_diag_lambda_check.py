"""Cross-check our lambda_Edd against the code's own BH_MdotEddington field.

Ours: lambda = Mdot * MDOT_UNIT / (EDD_COEFF * M_BH), EDD_COEFF = 1.11e-8 for
eps_r = 0.2. The snapshot carries BH_MdotEddington directly, so the ratio of
the two is a direct test of the conversion (which was wrong by 2x once before).
"""
import sys; sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import numpy as np, h5py, hdf5plugin  # noqa: F401
from config import get_simpath, get_groupcat_path

SNAP = 121
with h5py.File(get_groupcat_path(SNAP), "r") as g:
    h = float(g["Parameters"].attrs.get("HubbleParam", 0.6766))
with h5py.File(f"{get_simpath(SNAP)}/snap_{SNAP:03d}.hdf5", "r") as f:
    P = f["PartType5"]
    mbh = np.asarray(P["BH_Mass"][:], float) * 1e10 / h
    mdot = np.asarray(P["BH_Mdot"][:], float)
    medd = np.asarray(P["BH_MdotEddington"][:], float)
    hdr = dict(f["Header"].attrs)
print(f"h = {h}, eps_r(header Parameters) = 0.2 assumed by us")

# h cancels in the rate unit: (1e10 Msun/h) / (0.978 Gyr/h). An earlier
# version of this diagnostic divided by h here and so ran 1/h low.
MDOT_UNIT = 1e10 / 0.978e9      # code Mdot -> Msun/yr
EDD_COEFF = 1.11e-8                   # Msun/yr per Msun of BH
ok = (mbh > 0) & (mdot > 0) & (medd > 0)
lam_ours = mdot[ok] * MDOT_UNIT / (EDD_COEFF * mbh[ok])
lam_code = mdot[ok] / medd[ok]        # both in code units, ratio is dimensionless
r = lam_ours / lam_code
print(f"\nN = {ok.sum():,}")
for q in (1, 16, 50, 84, 99):
    print(f"  lam_ours / lam_code  第 {q:>2}% = {np.percentile(r, q):.4f}")
print(f"  比值离散度 (84-16)/2/中位 = {(np.percentile(r,84)-np.percentile(r,16))/2/np.median(r):.2e}")
print(f"\n  中位 lam_ours = {np.median(lam_ours):.4e}")
print(f"  中位 lam_code = {np.median(lam_code):.4e}")
print(f"\n若比值恒定 = C，则我们的 eps_r 相当于 0.2 / C = {0.2/np.median(r):.4f}")
