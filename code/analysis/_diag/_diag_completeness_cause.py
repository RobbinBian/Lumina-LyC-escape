"""Why are halos missing from the runlist: no star particle, or too few gas cells?"""
import sys; sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import numpy as np, h5py, hdf5plugin  # noqa: F401
from config import MIN_GAS_CELLS, MIN_STARS, get_groupcat_path

for snap in (97, 121):
    p = get_groupcat_path(snap)
    with h5py.File(p, "r") as f:
        lt = f["Group/GroupLenType"][:, [0, 4]]
        m200 = np.asarray(f["Group/Group_M_Crit200"][:], dtype=np.float64)
        h = float(f["Parameters"].attrs.get("HubbleParam", 0.6766))
        z = float(f["Header"].attrs["Redshift"])
    m200 *= 1.0e10 / h
    ngas, nstar = lt[:, 0], lt[:, 1]
    sel = (nstar >= MIN_STARS) & (ngas >= MIN_GAS_CELLS)
    ok = m200 > 0
    lm = np.full(m200.shape, -np.inf); lm[ok] = np.log10(m200[ok])
    print(f"\n=== snap {snap}  z={z:.3f}  N_group={lt.shape[0]:,} ===")
    print(f"  selected {sel.sum():,} ({100*sel.mean():.2f}%)")
    nostar = nstar < MIN_STARS
    nogas = ngas < MIN_GAS_CELLS
    print(f"  fail star-only {int((nostar & ~nogas).sum()):,}   "
          f"fail gas-only {int((nogas & ~nostar).sum()):,}   both {int((nogas & nostar).sum()):,}")
    print(f"  of all excluded, share with >=1 star (i.e. real lost sources): "
          f"{100*(nogas & ~nostar).sum()/max(1,(~sel).sum()):.4f}%")
    for lo in (8.0, 8.5, 9.0, 9.48, 10.0, 11.0):
        band = ok & (lm >= lo) & (lm < lo + 0.5)
        if band.sum() == 0: continue
        c = sel[band].mean()
        lost = (nogas & ~nostar)[band].sum()
        print(f"  logM {lo:5.2f}-{lo+0.5:5.2f}: N={int(band.sum()):>10,}  "
              f"selected={100*c:6.2f}%   starless={100*nostar[band].mean():6.2f}%   "
              f"has-star-but-few-gas={lost:,}")
