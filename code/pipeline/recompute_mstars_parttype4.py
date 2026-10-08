#!/usr/bin/env python3
"""
Recompute catalog M_stars from raw PartType4 current stellar masses.

The LyC catalog M_stars field was originally copied from
Group/GroupMassType[:, 4].  Some Lumina FoF group catalogs have
GroupMassType[:, 4] == 0 for many groups even when GroupLenType[:, 4] and the
LyC per-star source table show stellar particles.  This utility recomputes
M_stars directly from snapshot PartType4/Masses within Group_R_Crit200.

The original catalog field is preserved as M_stars_groupcat_original before
M_stars is overwritten.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code" / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "code" / "pipeline"))
from config import get_simpath  # noqa: E402


DEFAULT_CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
DEFAULT_SNAPS = (74, 102, 106, 111)
DEFAULT_VARIANTS = ("dtm", "dustfree")
DEFAULT_GROUP_CHUNK = 20_000
UINT32_SCALE = 1.0 / 2.0**32


@dataclass(frozen=True)
class SnapshotInputs:
    snap: int
    simpath: Path
    fof_path: Path
    snap_path: Path


def snapshot_inputs(snap: int, simpath_override: Path | None = None) -> SnapshotInputs:
    simpath = simpath_override or Path(get_simpath(snap))
    fof_path = simpath / f"fof_subhalo_tab_{snap:03d}.hdf5"
    snap_path = simpath / f"snap_{snap:03d}.hdf5"
    if not fof_path.exists():
        raise FileNotFoundError(f"Missing FoF catalog: {fof_path}")
    if not snap_path.exists():
        raise FileNotFoundError(f"Missing snapshot wrapper: {snap_path}")
    return SnapshotInputs(snap=snap, simpath=simpath, fof_path=fof_path, snap_path=snap_path)


def catalog_path(catalog_dir: Path, snap: int, variant: str) -> Path:
    return catalog_dir / f"ion_{snap:03d}_{variant}.hdf5"


def load_variant_gids(catalog_dir: Path, snap: int, variants: tuple[str, ...]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for variant in variants:
        path = catalog_path(catalog_dir, snap, variant)
        if not path.exists():
            print(f"[skip] snap{snap:03d} {variant}: missing {path}", flush=True)
            continue
        with h5py.File(path, "r", rdcc_nbytes=128 * 1024 * 1024) as handle:
            out[variant] = np.asarray(handle["gid"][:], dtype=np.int64)
    if not out:
        raise FileNotFoundError(f"No catalog variants found for snap{snap:03d}")
    return out


def unique_union_gids(gids_by_variant: dict[str, np.ndarray]) -> np.ndarray:
    arrays = [np.asarray(gids, dtype=np.int64) for gids in gids_by_variant.values()]
    if len(arrays) == 1:
        return np.unique(arrays[0])
    return np.unique(np.concatenate(arrays))


def minimal_image(delta: np.ndarray, box_size: float) -> np.ndarray:
    return delta - box_size * np.rint(delta / box_size)


def compute_mstars_for_gids(
    inputs: SnapshotInputs,
    target_gids: np.ndarray,
    group_chunk: int,
) -> np.ndarray:
    target_gids = np.asarray(target_gids, dtype=np.int64)
    if target_gids.ndim != 1 or target_gids.size == 0:
        return np.zeros(0, dtype=np.float64)
    if np.any(target_gids[:-1] > target_gids[1:]):
        order = np.argsort(target_gids)
        sorted_gids = target_gids[order]
    else:
        order = None
        sorted_gids = target_gids

    result_sorted = np.zeros(sorted_gids.size, dtype=np.float64)
    t0 = time.time()

    with h5py.File(inputs.fof_path, "r", rdcc_nbytes=256 * 1024 * 1024) as fof, h5py.File(
        inputs.snap_path, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as snap:
        group = fof["Group"]
        n_groups = int(group["GroupLenType"].shape[0])
        box_size = float(fof["Header"].attrs.get("BoxSize", snap["Header"].attrs["BoxSize"]))
        pt4 = snap["PartType4"]
        coords_ds = pt4["IntCoordinates"]
        mass_ds = pt4["Masses"]
        aform_ds = pt4["GFM_StellarFormationTime"]

        pos = 0
        n_chunks = 0
        n_star_read = 0
        while pos < sorted_gids.size:
            gid_start = int(sorted_gids[pos])
            gid_stop = min(gid_start + group_chunk, n_groups)
            next_pos = int(np.searchsorted(sorted_gids, gid_stop, side="left"))
            if next_pos <= pos:
                gid_stop = int(sorted_gids[pos]) + 1
                next_pos = pos + 1

            gids_chunk = sorted_gids[pos:next_pos]
            group_slice = slice(gid_start, gid_stop)
            local = gids_chunk - gid_start

            lengths = np.asarray(group["GroupLenType"][group_slice, 4], dtype=np.int64)
            offsets = np.asarray(group["GroupOffsetType"][group_slice, 4], dtype=np.int64)
            r200 = np.asarray(group["Group_R_Crit200"][group_slice], dtype=np.float64)
            centers = np.asarray(group["GroupPos"][group_slice], dtype=np.float64) % box_size

            nonempty = lengths > 0
            sums = np.zeros(gid_stop - gid_start, dtype=np.float64)
            if np.any(nonempty):
                star_start = int(offsets[nonempty].min())
                star_stop = int((offsets[nonempty] + lengths[nonempty]).max())
                if star_stop > star_start:
                    coords = np.asarray(coords_ds[star_start:star_stop], dtype=np.float64) * (box_size * UINT32_SCALE)
                    masses = np.asarray(mass_ds[star_start:star_stop], dtype=np.float64)
                    aform = np.asarray(aform_ds[star_start:star_stop], dtype=np.float64)
                    owner = np.full(coords.shape[0], -1, dtype=np.int64)
                    local_groups = np.nonzero(nonempty)[0]
                    local_offsets = offsets[nonempty] - star_start
                    for local_group, local_offset, length in zip(local_groups, local_offsets, lengths[nonempty]):
                        owner[local_offset : local_offset + length] = local_group
                    assigned = owner >= 0

                    delta = minimal_image(coords[assigned] - centers[owner[assigned]], box_size)
                    dist2 = np.einsum("ij,ij->i", delta, delta)
                    valid_star = (aform[assigned] > 0.0) & np.isfinite(masses[assigned]) & (masses[assigned] > 0.0)
                    inside = valid_star & (dist2 <= r200[owner[assigned]] ** 2)
                    if np.any(inside):
                        sums = np.bincount(
                            owner[assigned][inside],
                            weights=masses[assigned][inside],
                            minlength=gid_stop - gid_start,
                        )
                    n_star_read += int(coords.shape[0])

            result_sorted[pos:next_pos] = sums[local]
            pos = next_pos
            n_chunks += 1
            if n_chunks % 100 == 0 or pos == sorted_gids.size:
                print(
                    f"[snap{inputs.snap:03d}] groups {pos:,}/{sorted_gids.size:,}; "
                    f"stars read {n_star_read:,}; elapsed {time.time() - t0:.1f}s",
                    flush=True,
                )

    if order is None:
        return result_sorted
    result = np.empty_like(result_sorted)
    result[order] = result_sorted
    return result


def update_catalog_mstars(
    path: Path,
    recomputed_by_gid: tuple[np.ndarray, np.ndarray],
    dry_run: bool,
) -> dict[str, float | int]:
    union_gids, union_mstars = recomputed_by_gid
    with h5py.File(path, "r+" if not dry_run else "r", rdcc_nbytes=128 * 1024 * 1024) as handle:
        gids = np.asarray(handle["gid"][:], dtype=np.int64)
        old = np.asarray(handle["M_stars"][:], dtype=np.float64)
        loc = np.searchsorted(union_gids, gids)
        if np.any(loc >= union_gids.size) or np.any(union_gids[loc] != gids):
            raise RuntimeError(f"{path}: not all gids were present in recomputed union")
        new = union_mstars[loc]

        zero_old = int(np.count_nonzero(old == 0.0))
        zero_new = int(np.count_nonzero(new == 0.0))
        old_zero_new_positive = int(np.count_nonzero((old == 0.0) & (new > 0.0)))
        old_positive_new_zero = int(np.count_nonzero((old > 0.0) & (new == 0.0)))
        changed = int(np.count_nonzero(~np.isclose(old, new, rtol=1.0e-7, atol=0.0)))

        if not dry_run:
            if "M_stars_groupcat_original" not in handle:
                ds = handle.create_dataset("M_stars_groupcat_original", data=old)
                ds.attrs["units"] = handle["M_stars"].attrs.get("units", "1e10 Msun/h")
                ds.attrs["description"] = (
                    "Original stellar mass copied from FoF GroupMassType[:,4] before "
                    "PartType4/R200 recomputation"
                )
            handle["M_stars"][:] = new
            handle["M_stars"].attrs["units"] = "1e10 Msun/h"
            handle["M_stars"].attrs["description"] = (
                "Current PartType4 stellar mass within Group_R_Crit200, recomputed from "
                "snapshot PartType4/Masses with GFM_StellarFormationTime > 0"
            )
            handle["M_stars"].attrs["source"] = "recompute_mstars_parttype4.py"
            handle["M_stars"].attrs["selection"] = "periodic distance to GroupPos <= Group_R_Crit200"
            handle.attrs["M_stars_recomputed_from_parttype4"] = True
            handle.attrs["M_stars_groupcat_original_dataset"] = "M_stars_groupcat_original"

        return {
            "n_rows": int(gids.size),
            "zero_old": zero_old,
            "zero_new": zero_new,
            "old_zero_new_positive": old_zero_new_positive,
            "old_positive_new_zero": old_positive_new_zero,
            "changed": changed,
            "sum_old": float(np.sum(old)),
            "sum_new": float(np.sum(new)),
        }


def process_snapshot(
    snap: int,
    catalog_dir: Path,
    variants: tuple[str, ...],
    group_chunk: int,
    dry_run: bool,
    simpath_override: Path | None = None,
) -> None:
    print(f"[snap{snap:03d}] start", flush=True)
    inputs = snapshot_inputs(snap, simpath_override=simpath_override)
    gids_by_variant = load_variant_gids(catalog_dir, snap, variants)
    union_gids = unique_union_gids(gids_by_variant)
    print(
        f"[snap{snap:03d}] variants={','.join(gids_by_variant)} union_gids={union_gids.size:,}",
        flush=True,
    )
    mstars = compute_mstars_for_gids(inputs, union_gids, group_chunk=group_chunk)
    recomputed = (union_gids, mstars)
    for variant in variants:
        path = catalog_path(catalog_dir, snap, variant)
        if not path.exists():
            continue
        stats = update_catalog_mstars(path, recomputed, dry_run=dry_run)
        print(
            f"[snap{snap:03d} {variant}] rows={stats['n_rows']:,} "
            f"zero {stats['zero_old']:,}->{stats['zero_new']:,}; "
            f"0->+ {stats['old_zero_new_positive']:,}; +->0 {stats['old_positive_new_zero']:,}; "
            f"changed={stats['changed']:,}; sum {stats['sum_old']:.6e}->{stats['sum_new']:.6e}"
            + (" [dry-run]" if dry_run else ""),
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", type=int, nargs="+", default=list(DEFAULT_SNAPS))
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS), choices=("dtm", "dustfree"))
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--group-chunk", type=int, default=DEFAULT_GROUP_CHUNK)
    parser.add_argument("--dry-run", action="store_true", help="compute and report but do not modify catalogs")
    parser.add_argument("--simpath", type=Path, default=None,
                        help="Override simpath for all --snaps (e.g. snap24 mirror dir)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = tuple(args.variants)
    for snap in args.snaps:
        process_snapshot(
            snap=snap,
            catalog_dir=args.catalog_dir,
            variants=variants,
            group_chunk=int(args.group_chunk),
            dry_run=bool(args.dry_run),
            simpath_override=args.simpath,
        )


if __name__ == "__main__":
    main()
