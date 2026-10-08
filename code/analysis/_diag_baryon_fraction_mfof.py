#!/usr/bin/env python3
"""Is the f_bar = 0.61 at low halo mass real, or an aperture mismatch?

Section 2 of the paper argues that M_halo is untrustworthy below 10^9 Msun,
and offers the baryon fraction as the symptom: the median
(M_gas + M_star)/M_halo rises to 0.61 below 10^8.6 Msun, "where the nominal
halo mass falls below the mass of its own baryons".

But the two sides of that ratio come from different apertures. The pipeline
(merge_catalog.py) takes the baryons from GroupMassType[:, 0] and [:, 4],
which are sums over EVERY particle in the FoF group, while M_halo is
Group_M_Crit200, the mass inside R200c only. For a small group R200c can
enclose far less than the FoF group, so the ratio inflates for reasons that
have nothing to do with the virial mass being noisy.

Oliver's test (2026-08-19): redo it with M_FOF. This script reports the three
combinations so the aperture effect and the resolution effect can be told
apart.

  A  (gas+star)_FoF   / M_Crit200   <- what the paper quotes, mixed aperture
  B  (gas+star)_FoF   / M_FOF       <- Oliver's test, FoF throughout
  C  (gas+star)_Crit200 / M_Crit200 <- SO throughout

Selection matches the paper: at least one star particle and at least four gas
cells in the FoF group.
"""
from __future__ import annotations

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

GROUPCAT = "/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/group_files/fof_subhalo_tab_121.hdf5"
SNAP = "/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots/snap_121.hdf5"
CHUNK = 8_000_000
# Paper's bin edges in log10(Msun).
EDGES = (8.6, 9.0)


def main() -> None:
    with h5py.File(SNAP, "r") as f:
        par = dict(f["Parameters"].attrs)
    h = float(par["HubbleParam"])
    fb_cosmic = float(par["OmegaBaryon"]) / float(par["Omega0"])
    print(f"h = {h}  Omega_b/Omega_m = {fb_cosmic:.4f}", flush=True)

    to_msun = 1.0e10 / h
    cols = {k: [] for k in ("m200", "mfof", "bar_fof", "bar_so", "m200_zero")}

    with h5py.File(GROUPCAT, "r") as f:
        g = f["Group"]
        n = g["GroupMass"].shape[0]
        print(f"z = {float(f['Header'].attrs['Redshift']):.4f}   {n:,} FoF groups", flush=True)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            lt = g["GroupLenType"][s:e]
            sel = (lt[:, 4] >= 1) & (lt[:, 0] >= 4)
            if not sel.any():
                continue
            idx = np.flatnonzero(sel)
            mt = g["GroupMassType"][s:e][idx]
            mt200 = g["Group_MassType_Crit200"][s:e][idx]
            cols["m200"].append(np.asarray(g["Group_M_Crit200"][s:e][idx], np.float64))
            cols["mfof"].append(np.asarray(g["GroupMass"][s:e][idx], np.float64))
            cols["bar_fof"].append(np.asarray(mt[:, 0] + mt[:, 4], np.float64))
            cols["bar_so"].append(np.asarray(mt200[:, 0] + mt200[:, 4], np.float64))
            print(f"  [{e/n:5.1%}] kept {idx.size:,}", flush=True)

    m200 = np.concatenate(cols["m200"]) * to_msun
    mfof = np.concatenate(cols["mfof"]) * to_msun
    bar_fof = np.concatenate(cols["bar_fof"]) * to_msun
    bar_so = np.concatenate(cols["bar_so"]) * to_msun
    print(f"\nselected halos: {m200.size:,}")
    print(f"Group_M_Crit200 == 0: {np.sum(m200 <= 0):,} "
          f"({np.mean(m200 <= 0):.2%} of the selection)")
    print(f"GroupMass       == 0: {np.sum(mfof <= 0):,}")

    def report(binvar, binname):
        lg = np.full(binvar.shape, -np.inf)
        ok = binvar > 0
        lg[ok] = np.log10(binvar[ok])
        masks = [("       < 10^8.6", ok & (lg < EDGES[0])),
                 ("10^8.6 - 10^9.0", ok & (lg >= EDGES[0]) & (lg < EDGES[1])),
                 ("       > 10^9.0", ok & (lg >= EDGES[1]))]
        print(f"\n=== binned by {binname} ===")
        print(f"{'bin':>16} {'N':>12} {'A fof/M200':>11} {'B fof/MFOF':>11} "
              f"{'C so/M200':>10} {'MFOF/M200':>10}")
        for label, m in masks:
            if m.sum() == 0:
                print(f"{label:>16} {'0':>12}")
                continue
            a = np.median(bar_fof[m] / m200[m]) if (m200[m] > 0).all() else np.median(
                bar_fof[m & (m200 > 0)] / m200[m & (m200 > 0)])
            b = np.median(bar_fof[m] / mfof[m])
            mc = m & (m200 > 0)
            c = np.median(bar_so[mc] / m200[mc]) if mc.sum() else np.nan
            r = np.median(mfof[mc] / m200[mc]) if mc.sum() else np.nan
            print(f"{label:>16} {m.sum():>12,} {a:>11.3f} {b:>11.3f} {c:>10.3f} {r:>10.3f}")

    report(m200, "M_Crit200 (paper's x axis)")
    report(mfof, "M_FOF")


if __name__ == "__main__":
    main()
