#!/usr/bin/env python3
"""Reproduce the paper's f_bar numbers from the catalog it actually used,
then redo them with M_FOF (Oliver's test, 2026-08-19).

_diag_baryon_fraction_mfof.py rebuilt the selection straight from the group
catalog and got 37.7M halos against the paper's ~29.6M, so its medians are
not the paper's medians. ion_121_dustfree.hdf5 is the file the quoted numbers
came from, so drive it from there and join GroupMass on gid for M_FOF.
"""
from __future__ import annotations

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CAT = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_121_dustfree.hdf5"
GROUPCAT = "/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/group_files/fof_subhalo_tab_121.hdf5"
EDGES = (8.6, 9.0)


def main() -> None:
    with h5py.File(CAT, "r") as f:
        h = float(f.attrs["HubbleParam"])
        fb = float(f.attrs["OmegaBaryon"]) / float(f.attrs["Omega0"])
        gid = f["gid"][:]
        m200 = np.asarray(f["M_200"][:], np.float64)
        mgas = np.asarray(f["M_gas"][:], np.float64)
        mstar = np.asarray(f["M_stars"][:], np.float64)
    print(f"catalog rows {gid.size:,}   h={h}   Omega_b/Omega_m={fb:.4f}", flush=True)

    with h5py.File(GROUPCAT, "r") as f:
        g = f["Group"]
        mfof_all = np.asarray(g["GroupMass"][:], np.float64)
        mt200 = g["Group_MassType_Crit200"]
        bar_so_all = np.asarray(mt200[:, 0], np.float64) + np.asarray(mt200[:, 4], np.float64)
    mfof = mfof_all[gid]
    bar_so = bar_so_all[gid]
    del mfof_all, bar_so_all

    # Vintage check. gid is an index into the group catalog, so if the ion
    # catalog was merged against a different FoF+SUBFIND run than the one this
    # script joins GroupMass from, gid N is not the same halo in both and the
    # M_FOF numbers below are meaningless. The ion catalog carries its own copy
    # of Group_M_Crit200 as M_200, so compare the two directly.
    with h5py.File(GROUPCAT, "r") as f:
        m200_gc = np.asarray(f["Group"]["Group_M_Crit200"][:], np.float64)[gid]
    d = np.abs(m200_gc - m200)
    scale = np.maximum(np.abs(m200), 1e-30)
    bad = d / scale > 1e-6
    print(f"\nVINTAGE CHECK  M_200(catalog) vs Group_M_Crit200[gid](groupcat)")
    print(f"  rows compared      : {gid.size:,}")
    print(f"  mismatching >1e-6  : {bad.sum():,} ({bad.mean():.3%})")
    print(f"  max rel difference : {(d/scale).max():.3e}")
    if bad.sum():
        raise SystemExit("group catalog vintage does NOT match the ion catalog")
    print("  -> same group catalog vintage, gid join is valid")
    del m200_gc, d, scale, bad

    to_msun = 1.0e10 / h
    m200 *= to_msun; mfof *= to_msun
    bar_fof = (mgas + mstar) * to_msun
    bar_so *= to_msun

    print(f"M_200 == 0 rows: {np.sum(m200 <= 0):,} ({np.mean(m200 <= 0):.3%})")
    print(f"M_FOF == 0 rows: {np.sum(mfof <= 0):,}")
    print(f"rows with (gas+star) > M_200: {np.sum(bar_fof > m200):,} "
          f"({np.mean(bar_fof > m200):.2%})")
    print(f"rows with (gas+star) > M_FOF: {np.sum(bar_fof > mfof):,} "
          f"({np.mean(bar_fof > mfof):.2%})")

    def report(binvar, name, drop_zero_m200):
        lg = np.full(binvar.shape, -np.inf)
        ok = binvar > 0
        lg[ok] = np.log10(binvar[ok])
        base = ok & (m200 > 0) if drop_zero_m200 else ok
        masks = [("       < 10^8.6", base & (lg < EDGES[0])),
                 ("10^8.6 - 10^9.0", base & (lg >= EDGES[0]) & (lg < EDGES[1])),
                 ("       > 10^9.0", base & (lg >= EDGES[1]))]
        tag = "M_200>0 only" if drop_zero_m200 else "all rows"
        print(f"\n=== binned by {name}   ({tag}) ===")
        print(f"{'bin':>16} {'N':>12} {'A fof/M200':>11} {'B fof/MFOF':>11} "
              f"{'C so/M200':>10} {'MFOF/M200':>10}")
        for label, m in masks:
            if not m.any():
                print(f"{label:>16} {0:>12,}"); continue
            print(f"{label:>16} {m.sum():>12,} "
                  f"{np.median(bar_fof[m]/m200[m]):>11.3f} "
                  f"{np.median(bar_fof[m]/mfof[m]):>11.3f} "
                  f"{np.median(bar_so[m]/m200[m]):>10.3f} "
                  f"{np.median(mfof[m]/m200[m]):>10.3f}")

    report(m200, "M_200 (paper's x axis)", True)
    report(mfof, "M_FOF", True)


if __name__ == "__main__":
    main()
