#!/usr/bin/env python3
"""
make_public_catalog.py — build lightweight public release catalog from merged DTM catalogs.

Reads ion_{snap}_dtm.hdf5 and ion_{snap}_dustfree.hdf5 (produced by merge mode),
writes public_release_ion_{snap}.hdf5 with scalar fields only.

Usage:
    python make_public_catalog.py --snap 121
    python make_public_catalog.py --snap 121 --catalogs-dir /path/to/catalogs
"""

import os
import sys
import argparse

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import hdf5plugin  # noqa: F401
import h5py

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from pipeline.config import CATALOGS_DIR, get_simpath
except ImportError:
    from config import CATALOGS_DIR, get_simpath


# Scalar fields to copy from dtm catalog (kept as-is)
DTM_SCALAR_FIELDS = [
    "L_int", "Ndot_int",
    "f_esc", "f_esc_HI", "f_esc_HeI", "f_esc_HeII",
    "f_abs", "l_abs", "f_HI", "f_HeI", "f_HeII", "f_src",
]

# Scalar fields to copy from dustfree catalog (renamed with _df suffix)
DUSTFREE_SCALAR_FIELDS = [
    "f_esc", "f_esc_HI", "f_esc_HeI", "f_esc_HeII",
    "f_abs", "l_abs",
]

# Halo property fields from merged catalog
HALO_PROP_FIELDS = ["M_200", "R_200", "M_gas", "M_stars", "SFR_200"]


def make_public_catalog(snap, catalogs_dir):
    dtm_path = os.path.join(catalogs_dir, f"ion_{snap:03d}_dtm.hdf5")
    dustfree_path = os.path.join(catalogs_dir, f"ion_{snap:03d}_dustfree.hdf5")
    out_path = os.path.join(catalogs_dir, f"public_release_ion_{snap:03d}.hdf5")

    if not os.path.exists(dtm_path):
        print(f"[ERROR] DTM catalog not found: {dtm_path}")
        sys.exit(1)
    if not os.path.exists(dustfree_path):
        print(f"[ERROR] Dustfree catalog not found: {dustfree_path}")
        sys.exit(1)

    print(f"[INFO] Reading {dtm_path}")
    with h5py.File(dtm_path, "r") as fd:
        gids_dtm = fd["gid"][:]
        dtm_data = {}
        for field in DTM_SCALAR_FIELDS:
            if field in fd:
                dtm_data[field] = fd[field][:]
        # L_hat (3-vector per halo)
        if "L_hat" in fd:
            dtm_data["L_hat"] = fd["L_hat"][:]
        # L_flag (string)
        if "L_flag" in fd:
            dtm_data["L_flag"] = [
                x.decode() if isinstance(x, bytes) else x for x in fd["L_flag"][:]
            ]
        # Halo properties
        for field in HALO_PROP_FIELDS:
            if field in fd:
                dtm_data[field] = fd[field][:]
                dtm_data[f"_units_{field}"] = fd[field].attrs.get("units", b"")
        # subhalo_id
        if "subhalo_id" in fd:
            dtm_data["subhalo_id"] = fd["subhalo_id"][:]
        # Simulation attrs
        sim_attrs = dict(fd.attrs)

    print(f"[INFO] Reading {dustfree_path}")
    with h5py.File(dustfree_path, "r") as ff:
        gids_df = ff["gid"][:]
        df_data = {}
        for field in DUSTFREE_SCALAR_FIELDS:
            if field in ff:
                df_data[field] = ff[field][:]

    # Align dustfree to dtm gid order (both should be identical after merge)
    if not np.array_equal(gids_dtm, gids_df):
        print("[WARN] gid arrays differ between dtm and dustfree — cross-matching by gid")
        df_idx = {int(g): i for i, g in enumerate(gids_df)}
        df_reorder = np.array([df_idx.get(int(g), -1) for g in gids_dtm])
        missing = np.sum(df_reorder == -1)
        if missing > 0:
            print(f"[WARN] {missing} halos in dtm catalog have no dustfree match — filling with 0")
        for field in DUSTFREE_SCALAR_FIELDS:
            if field in df_data:
                arr = np.zeros(len(gids_dtm), dtype=df_data[field].dtype)
                valid = df_reorder >= 0
                arr[valid] = df_data[field][df_reorder[valid]]
                df_data[field] = arr

    N = len(gids_dtm)
    print(f"[INFO] Writing {N} halos to {out_path}")

    with h5py.File(out_path, "w") as f:
        # Simulation attributes
        for key, val in sim_attrs.items():
            f.attrs[key] = val
        f.attrs["description"] = (
            f"Public release LyC escape fraction catalog, snap={snap}. "
            "Scalar fields only. Fields ending in _df are dust-free (DTM=0) runs."
        )

        # Identifiers
        f.create_dataset("gid", data=gids_dtm)
        if "subhalo_id" in dtm_data:
            f.create_dataset("subhalo_id", data=dtm_data["subhalo_id"])
        f.create_dataset("snap", data=np.full(N, snap, dtype=np.int32))

        # Halo properties (from dtm catalog, same for both runs)
        for field in HALO_PROP_FIELDS:
            if field in dtm_data:
                ds = f.create_dataset(field, data=dtm_data[field])
                units = dtm_data.get(f"_units_{field}", b"")
                if units:
                    ds.attrs["units"] = units

        # Intrinsic luminosity (same for both DTM runs — from dtm catalog)
        for field in ["L_int", "Ndot_int"]:
            if field in dtm_data:
                f.create_dataset(field, data=dtm_data[field])
        if "L_int" in f:
            f["L_int"].attrs["units"] = b"erg/s"
        if "Ndot_int" in f:
            f["Ndot_int"].attrs["units"] = b"photons/s"

        # Angular momentum direction (from dtm catalog, IC-derived, same for both)
        if "L_hat" in dtm_data:
            f.create_dataset("L_hat", data=dtm_data["L_hat"])
            f["L_hat"].attrs["description"] = b"Unit angular momentum vector (from stellar kinematics)"
        if "L_flag" in dtm_data:
            dt = h5py.string_dtype()
            f.create_dataset("L_flag", data=np.array(dtm_data["L_flag"], dtype=object), dtype=dt)

        # Dust run escape fractions
        for field in DTM_SCALAR_FIELDS:
            if field in dtm_data and field not in ("L_int", "Ndot_int"):
                f.create_dataset(field, data=dtm_data[field])

        # Dust-free run escape fractions (renamed with _df suffix)
        for field in DUSTFREE_SCALAR_FIELDS:
            if field in df_data:
                df_name = field + "_df"
                f.create_dataset(df_name, data=df_data[field])

        # Unit annotations for escape fractions
        if "l_abs" in f:
            f["l_abs"].attrs["units"] = b"cm"
        if "l_abs_df" in f:
            f["l_abs_df"].attrs["units"] = b"cm"
        if "f_esc_HI" in f:
            f["f_esc_HI"].attrs["description"] = b"Ndot-weighted f_esc in HI band (13.6-24.59 eV)"
        if "f_esc_HeI" in f:
            f["f_esc_HeI"].attrs["description"] = b"Ndot-weighted f_esc in HeI band (24.59-54.42 eV)"
        if "f_esc_HeII" in f:
            f["f_esc_HeII"].attrs["description"] = b"Ndot-weighted f_esc in HeII band (>54.42 eV)"

    print(f"[DONE] Public release catalog written: {out_path}")
    print(f"       {N} halos, fields: gid, subhalo_id, snap, halo props, L_int, Ndot_int, "
          f"L_hat, L_flag, f_esc/HI/HeI/HeII, f_abs, l_abs (dust + _df variants)")


def main():
    parser = argparse.ArgumentParser(
        description="Build public release scalar-only catalog from dual-DTM merged catalogs")
    parser.add_argument("--snap", type=int, required=True, help="Snapshot number")
    parser.add_argument("--catalogs-dir", type=str, default=CATALOGS_DIR,
                        help="Directory containing ion_XXX_dtm.hdf5 and ion_XXX_dustfree.hdf5")
    args = parser.parse_args()

    make_public_catalog(args.snap, args.catalogs_dir)


if __name__ == "__main__":
    main()
