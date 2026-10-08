#!/usr/bin/env python3
"""Bubble pre-ionisation test for the z~7 environmental f_esc signal (v2).

v1 was invalid: the ren_320 Cartesian outputs use their OWN numbering (429
outputs, z=29.4 -> 4.75), not the Flagship snapshot numbering -- discovered by
reading Header/Redshift. HII_Fraction_080 is z=14.42, not z=6.99. The mapping
to the four figure redshifts is 114/184/256/428.

Prediction of the bubble picture: at z~7 (mid-reionisation) the high-density
tertile sits inside ionised bubbles (low x_HI, high bubble covering fraction)
while the low tertile does not; at z=11.9 everything is neutral and at z=4.75
everything is ionised, so the contrast vanishes at both ends -- matching the
f_esc contrast which peaks only at z=6.99.
"""
import numpy as np
import h5py
from scipy.ndimage import uniform_filter

BASE = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_320"
BOX_CMPC = 500.0
R_CMPC = 10.0
# ren index -> figure redshift (verified via Header/Redshift)
INDICES = (114, 184, 256, 428)

for idx in INDICES:
    with h5py.File(f"{BASE}/Density/Density_{idx:03d}.hdf5", "r") as f:
        z = float(f["Header"].attrs["Redshift"])
        dens = np.asarray(f["Density"][:], dtype=np.float64)
    with h5py.File(f"{BASE}/HII_Fraction/HII_Fraction_{idx:03d}.hdf5", "r") as f:
        xhii = np.asarray(f["HII_Fraction"][:], dtype=np.float64)

    n = dens.shape[0]
    cell = BOX_CMPC / n
    side = (4.0 / 3.0 * np.pi * R_CMPC ** 3) ** (1.0 / 3.0)  # volume-matched cube
    sm = uniform_filter(dens, size=max(1, int(round(side / cell))), mode="wrap")

    lo, hi = np.percentile(sm, [100.0 / 3.0, 200.0 / 3.0])
    tert = [sm <= lo, (sm > lo) & (sm <= hi), sm > hi]
    # mass-weighted x_HI per tertile + bubble covering fraction (x_HII > 0.5)
    xhi_mw = [1.0 - (xhii[m] * dens[m]).sum() / dens[m].sum() for m in tert]
    cover = [(xhii[m] > 0.5).mean() for m in tert]
    glob = 1.0 - (xhii * dens).sum() / dens.sum()
    print(f"z={z:6.3f}: global x_HI(mw)={glob:.4f} | tertile x_HI low/mid/high = "
          f"{xhi_mw[0]:.4f}/{xhi_mw[1]:.4f}/{xhi_mw[2]:.4f} | "
          f"bubble cover = {cover[0]:.4f}/{cover[1]:.4f}/{cover[2]:.4f}", flush=True)
