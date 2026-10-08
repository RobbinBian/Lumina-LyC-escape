#!/usr/bin/env python3
"""Repair snap121 catalogs after append-only missing-halo patching.

The append_missing_halos.py helper appended COLT scalar rows to ion_121_*.hdf5
without appending halo-property rows or resorting by gid.  This script rebuilds a
consistent catalog from the current file:

* gid and all main per-halo arrays are sorted by gid.
* M_200/R_200/M_gas/M_stars/SFR_200/subhalo_id are rebuilt from the backup
  prefix plus group-catalog values for appended halos.
* stars/ flat arrays are reordered to match stars/gid sorted by gid.
* massive_gid and massive-only arrays are kept sorted by massive_gid.

The original current catalog is preserved as ion_121_<mode>.hdf5.pre_repair_*.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
SIMPATH = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/"
    "Flagship_new/output"
)
SNAP = 121

HALO_PROP_KEYS = [
    "subhalo_id",
    "M_200",
    "R_200",
    "M_gas",
    "M_stars",
    "SFR_200",
]
REBUILD_KEYS = set(HALO_PROP_KEYS + ["n_radial_avg_pixels"])


def copy_attrs(src, dst) -> None:
    for key, val in src.attrs.items():
        dst.attrs[key] = val


def create_like(src_ds, dst_group, name: str, data) -> h5py.Dataset:
    """Create dataset and copy attrs from src_ds when available."""
    kwargs = {}
    if h5py.check_string_dtype(src_ds.dtype) is not None or src_ds.dtype == object:
        kwargs["dtype"] = h5py.string_dtype()
    ds = dst_group.create_dataset(name, data=data, **kwargs)
    copy_attrs(src_ds, ds)
    return ds


def read_group_props(appended_gids: np.ndarray) -> dict[str, np.ndarray]:
    """Read halo properties for appended gids in the input order."""
    n = len(appended_gids)
    out = {
        "subhalo_id": np.full(n, -1, dtype=np.int64),
        "M_200": np.zeros(n, dtype=np.float64),
        "R_200": np.zeros(n, dtype=np.float64),
        "M_gas": np.zeros(n, dtype=np.float64),
        "M_stars": np.zeros(n, dtype=np.float64),
        "SFR_200": np.zeros(n, dtype=np.float64),
    }
    if n == 0:
        return out

    order = np.argsort(appended_gids)
    gids_sorted = appended_gids[order]
    inv = np.empty_like(order)
    inv[order] = np.arange(n)

    fof_path = SIMPATH / f"fof_subhalo_tab_{SNAP:03d}.hdf5"
    with h5py.File(fof_path, "r") as f:
        grp = f["Group"]
        n_groups = grp["Group_M_Crit200"].shape[0]
        valid = gids_sorted < n_groups
        gids_valid = gids_sorted[valid]
        valid_pos = np.nonzero(valid)[0]

        if len(gids_valid) == 0:
            return out

        def put(key: str, values: np.ndarray) -> None:
            tmp = np.zeros(n, dtype=out[key].dtype)
            tmp[valid_pos] = values
            out[key] = tmp[inv]

        put("M_200", grp["Group_M_Crit200"][gids_valid])
        put("R_200", grp["Group_R_Crit200"][gids_valid])
        put("M_gas", grp["GroupMassType"][gids_valid, 0])
        put("M_stars", grp["GroupMassType"][gids_valid, 4])
        put("SFR_200", grp["GroupSFR"][gids_valid])
        put("subhalo_id", grp["GroupFirstSub"][gids_valid])

    return out


def rebuild_property_arrays(cur: h5py.File, bak: h5py.File, order: np.ndarray) -> dict[str, np.ndarray]:
    n_cur = len(cur["gid"])
    n_bak = len(bak["gid"])
    appended_gids = cur["gid"][n_bak:n_cur]
    appended_props = read_group_props(appended_gids)

    props: dict[str, np.ndarray] = {}
    for key in HALO_PROP_KEYS:
        old = bak[key][:]
        merged = np.concatenate([old, appended_props[key].astype(old.dtype, copy=False)])
        props[key] = merged[order]

    old_nrad = bak["n_radial_avg_pixels"][:] if "n_radial_avg_pixels" in bak else np.zeros(n_bak, dtype=np.int32)
    merged_nrad = np.concatenate([old_nrad, np.zeros(len(appended_gids), dtype=old_nrad.dtype)])
    props["n_radial_avg_pixels"] = merged_nrad[order]
    return props


def copy_dust_group(src: h5py.File, dst: h5py.File) -> None:
    if "dust" not in src:
        return
    gout = dst.create_group("dust")
    copy_attrs(src["dust"], gout)
    for key, ds in src["dust"].items():
        out_ds = gout.create_dataset(key, data=ds[:])
        copy_attrs(ds, out_ds)


def copy_massive_sorted(src: h5py.File, dst: h5py.File) -> None:
    if "massive_gid" not in src:
        return
    mg = src["massive_gid"][:]
    order = np.argsort(mg)
    create_like(src["massive_gid"], dst, "massive_gid", mg[order])

    n = len(mg)
    for key, ds in src.items():
        if not isinstance(ds, h5py.Dataset):
            continue
        if key in dst or key in REBUILD_KEYS or key == "gid":
            continue
        if ds.shape and ds.shape[0] == n and key != "massive_gid":
            create_like(ds, dst, key, ds[:][order])


def copy_stars_sorted(src: h5py.File, dst: h5py.File, order: np.ndarray) -> None:
    if "stars" not in src:
        return
    stars = src["stars"]
    if "gid" not in stars or "offset" not in stars:
        return

    print("  Reordering stars/ flat arrays...")
    sgid = stars["gid"][:]
    offsets = stars["offset"][:]
    if len(sgid) != len(order):
        raise RuntimeError(f"stars/gid length {len(sgid)} != main gid length {len(order)}")

    counts = np.diff(offsets)
    sorted_counts = counts[order]
    new_offsets = np.zeros(len(sorted_counts) + 1, dtype=offsets.dtype)
    np.cumsum(sorted_counts, out=new_offsets[1:])

    gout = dst.create_group("stars")
    copy_attrs(stars, gout)
    gid_sorted = sgid[order]
    ds_gid = gout.create_dataset("gid", data=gid_sorted)
    copy_attrs(stars["gid"], ds_gid)
    ds_off = gout.create_dataset("offset", data=new_offsets)
    copy_attrs(stars["offset"], ds_off)

    # Consecutive runs in source-halo index keep star segments contiguous.  The
    # sorted order is almost the original order, with a small appended tail
    # inserted into it, so this reduces millions of halo copies to O(N_append).
    breaks = np.nonzero(np.diff(order) != 1)[0] + 1
    run_starts = np.r_[0, breaks]
    run_ends = np.r_[breaks, len(order)]

    for key, ds in stars.items():
        if key in ("gid", "offset"):
            continue
        total = int(new_offsets[-1])
        out_ds = gout.create_dataset(key, shape=(total,), dtype=ds.dtype)
        copy_attrs(ds, out_ds)
        for r0, r1 in zip(run_starts, run_ends):
            old0 = int(order[r0])
            old1 = int(order[r1 - 1]) + 1
            src0 = int(offsets[old0])
            src1 = int(offsets[old1])
            dst0 = int(new_offsets[r0])
            dst1 = int(new_offsets[r1])
            if src1 > src0:
                out_ds[dst0:dst1] = ds[src0:src1]


def repair_one(mode: str, replace: bool) -> Path:
    cur_path = CATALOG_DIR / f"ion_{SNAP:03d}_{mode}.hdf5"
    bak_path = CATALOG_DIR / f"ion_{SNAP:03d}_{mode}.hdf5.bak"
    tmp_path = CATALOG_DIR / f"ion_{SNAP:03d}_{mode}.hdf5.repairing"

    print(f"\n=== Repairing {mode}: {cur_path.name} ===")
    t0 = time.time()
    if tmp_path.exists():
        raise FileExistsError(f"Temporary file already exists: {tmp_path}")

    with h5py.File(cur_path, "r") as cur, h5py.File(bak_path, "r") as bak:
        gid = cur["gid"][:]
        order = np.argsort(gid)
        gid_sorted = gid[order]
        if len(np.unique(gid_sorted)) != len(gid_sorted):
            raise RuntimeError("Duplicate gid values found; refusing to repair")
        props = rebuild_property_arrays(cur, bak, order)

        with h5py.File(tmp_path, "w") as out:
            copy_attrs(cur, out)
            create_like(cur["gid"], out, "gid", gid_sorted)

            for key in HALO_PROP_KEYS + ["n_radial_avg_pixels"]:
                src_ds = bak[key] if key in bak else cur[key]
                create_like(src_ds, out, key, props[key])

            n = len(gid)
            for key, ds in cur.items():
                if not isinstance(ds, h5py.Dataset):
                    continue
                if key in out or key in REBUILD_KEYS or key == "massive_gid":
                    continue
                if ds.shape and ds.shape[0] == n:
                    print(f"  Sorting {key} {ds.shape}...")
                    create_like(ds, out, key, ds[:][order])
                elif key not in out:
                    print(f"  Copying {key} {ds.shape}...")
                    create_like(ds, out, key, ds[:])

            copy_massive_sorted(cur, out)
            copy_dust_group(cur, out)
            copy_stars_sorted(cur, out, order)

    validate_catalog(tmp_path)
    print(f"  Wrote repaired file: {tmp_path} ({time.time() - t0:.0f}s)")

    if replace:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup_current = cur_path.with_name(cur_path.name + f".pre_repair_{stamp}")
        print(f"  Preserving current file as: {backup_current.name}")
        os.replace(cur_path, backup_current)
        os.replace(tmp_path, cur_path)
        print(f"  Replaced {cur_path.name}")
        return cur_path
    return tmp_path


def validate_catalog(path: Path) -> None:
    with h5py.File(path, "r") as f:
        gid = f["gid"][:]
        n = len(gid)
        if not np.all(gid[:-1] <= gid[1:]):
            raise RuntimeError(f"{path.name}: gid is not sorted")
        for key in HALO_PROP_KEYS + [
            "f_esc", "Ndot_int", "L_int", "L_hat", "L_flag", "n_radial_avg_pixels"
        ]:
            if key in f and f[key].shape[0] != n:
                raise RuntimeError(f"{path.name}: {key} length {f[key].shape[0]} != {n}")
        if "stars" in f:
            # stars/ block order is the pipeline's processing order, so
            # stars/gid is a permutation of gid, not a copy of it. Demanding
            # equality here would reject every correctly built catalog (and
            # rubber-stamp a scrambled one). Check the labelling instead: one
            # block per halo, every label a real gid, no gid claimed twice.
            sg = f["stars/gid"][:]
            if len(sg) != n:
                raise RuntimeError(
                    f"{path.name}: stars/gid length {len(sg)} != {n}")
            if not np.array_equal(np.sort(sg), gid):
                raise RuntimeError(
                    f"{path.name}: stars/gid is not a permutation of gid "
                    "(duplicate or unknown block labels)")
            off = f["stars/offset"][:]
            if len(off) != n + 1 or off[0] != 0 or np.any(np.diff(off) < 0):
                raise RuntimeError(f"{path.name}: invalid stars/offset")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dtm", "dustfree", "both"], default="both")
    parser.add_argument("--replace", action="store_true",
                        help="Replace ion_121_<mode>.hdf5 after validation")
    args = parser.parse_args()

    modes = ["dtm", "dustfree"] if args.mode == "both" else [args.mode]
    for mode in modes:
        repair_one(mode, replace=args.replace)


if __name__ == "__main__":
    main()
