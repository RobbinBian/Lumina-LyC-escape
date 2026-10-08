#!/usr/bin/env python3
"""Median Mdot/MdotBondi per (mass band, lambda bin, snapshot), for fig21c.

fig21c keeps every halo, including the ones whose Bondi rate the pressure
criterion has throttled, so the left part of its x axis is set by the
accretion model rather than by inflow. Rather than assert that in the caption,
the ratio itself is drawn over the panels on a right-hand axis. This script
measures it.

The group catalogue carries GroupBHMdot and GroupBHMass but no Bondi rate, so
the denominator has to come from PartType5. To keep the overlay on exactly the
same x axis as the curves it sits behind, lambda here is built the same way
fig21c builds it, from the group-summed GroupBHMdot over GroupBHMass, and the
ratio is likewise group-summed, sum(BH_Mdot)/sum(BH_MdotBondi) over the FoF
group's black holes.
"""
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ROOT = Path("/home/yuanbian/project/LyC")
SIMDIR = ROOT / "simtree" / "above"
OUT = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series" / "bh_throttle_ratio.npz"
SNAPS = (57, 74, 92, 97, 111, 116, 121)
LAMBDA_EDGES = np.logspace(-3.2, -0.4, 11)
MASS_BANDS = ((9.50, 10.50), (10.50, 11.50), (11.50, 13.50))
MIN_PER_BIN = 25
# Same constants fig21c uses, so the two x axes coincide.
MDOT_UNIT_MSUN_PER_YR = 1.0e10 / (0.978e9)
EDD_COEFF_MSUN_PER_YR = 1.11e-8

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)


payload = {"lam_edges": LAMBDA_EDGES,
           "mass_edges": np.array([b[0] for b in MASS_BANDS] + [MASS_BANDS[-1][1]])}

for snap in SNAPS:
    fof = SIMDIR / f"fof_subhalo_tab_{snap:03d}.hdf5"
    sn = SIMDIR / f"snap_{snap:03d}.hdf5"
    with h5py.File(fof, "r") as f:
        h = float(f["Parameters"].attrs["HubbleParam"])
        z = float(f["Header"].attrs["Redshift"])
        mass_unit = 1.0e10 / h
        m200 = f["Group/Group_M_Crit200"][:].astype(np.float64) * mass_unit
        keep = np.nonzero(m200 >= 10.0 ** MASS_BANDS[0][0])[0]
        hi = int(keep.max()) + 1
        gmdot = f["Group/GroupBHMdot"][:hi].astype(np.float64)
        gmbh = f["Group/GroupBHMass"][:hi].astype(np.float64) * mass_unit
        lent5 = f["Group/GroupLenType"][:hi, 5].astype(np.int64)
        offt5 = f["Group/GroupOffsetType"][:hi, 5].astype(np.int64)
    with h5py.File(sn, "r") as f:
        bmdot = f["PartType5"]["BH_Mdot"][:].astype(np.float64)
        bbondi = f["PartType5"]["BH_MdotBondi"][:].astype(np.float64)
    log(f"snap{snap:03d} z={z:.3f}: {keep.size} halos, {bmdot.size} black holes")

    # Group-summed numerator and denominator, one pass with reduceat over the
    # BH slices, skipping groups that host none.
    has = keep[lent5[keep] > 0]
    starts = offt5[has]
    csum_m = np.concatenate(([0.0], np.cumsum(bmdot)))
    csum_b = np.concatenate(([0.0], np.cumsum(bbondi)))
    ends = starts + lent5[has]
    sum_mdot = csum_m[ends] - csum_m[starts]
    sum_bondi = csum_b[ends] - csum_b[starts]

    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (gmdot[has] * MDOT_UNIT_MSUN_PER_YR) / (EDD_COEFF_MSUN_PER_YR * gmbh[has])
        ratio = np.where(sum_bondi > 0, sum_mdot / sum_bondi, np.nan)
    logm = np.log10(m200[has])
    live = np.isfinite(lam) & (lam > 0) & np.isfinite(ratio)

    med = np.full((len(MASS_BANDS), LAMBDA_EDGES.size - 1), np.nan)
    for bi, (lo_m, hi_m) in enumerate(MASS_BANDS):
        band = live & (logm >= lo_m) & (logm < hi_m)
        for i, (a_, b_) in enumerate(zip(LAMBDA_EDGES[:-1], LAMBDA_EDGES[1:])):
            m = band & (lam >= a_) & (lam < b_)
            if m.sum() >= MIN_PER_BIN:
                med[bi, i] = np.median(ratio[m])
    payload[f"snap{snap:03d}_z"] = np.asarray(z)
    payload[f"snap{snap:03d}_med"] = med
    log(f"snap{snap:03d}: done")

OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez(OUT, **payload)
log(f"[write] {OUT}")
