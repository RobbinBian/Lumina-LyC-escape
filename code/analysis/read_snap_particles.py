"""
Utility: read stellar particle positions and masses for a list of subhalo IDs
from a single-file AREPO snapshot (IntCoordinates format).

Usage
-----
from read_snap_particles import read_stellar_particles

pos, mass = read_stellar_particles(snap_path, fof_path, subhalo_id)
# pos:  (N, 3) float32, centered on stellar COM, units = ckpc/h (comoving)
# mass: (N,) float32, units = 1e10 M_sun/h
"""

from __future__ import annotations

import numpy as np
import h5py

SNAP_PATH = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output/snap_121.hdf5"
FOF_PATH  = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output/fof_subhalo_tab_121.hdf5"

_BOX      = 338300.0   # ckpc/h
_INT_SCALE = _BOX / 2**32   # converts uint32 → ckpc/h


def read_stellar_particles(
    snap_path: str,
    fof_path: str,
    subhalo_id: int,
    min_particles: int = 50,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Read stellar particle positions and masses for a single subhalo.

    Returns
    -------
    pos  : (N, 3) float32, centered on stellar mass COM, units = ckpc/h
    mass : (N,) float32, units = 1e10 M_sun/h
    None if too few particles or no stellar component.
    """
    with h5py.File(fof_path, "r") as fof:
        off = int(fof["Subhalo/SubhaloOffsetType"][subhalo_id, 4])
        n   = int(fof["Subhalo/SubhaloLenType"][subhalo_id, 4])

    if n < min_particles:
        return None

    with h5py.File(snap_path, "r") as snap:
        int_coords = snap["PartType4/IntCoordinates"][off:off + n]   # (n, 3) uint32
        masses     = snap["PartType4/Masses"][off:off + n]           # (n,) float32
        sft        = snap["PartType4/GFM_StellarFormationTime"][off:off + n]  # float32

    # Remove wind particles (sft < 0)
    real_star = sft > 0
    if real_star.sum() < min_particles:
        return None

    pos  = int_coords[real_star].astype(np.float32) * _INT_SCALE   # ckpc/h
    mass = masses[real_star]

    # Center on stellar mass COM
    com  = np.average(pos, axis=0, weights=mass)
    pos -= com

    return pos, mass


def batch_read_stellar_particles(
    snap_path: str,
    fof_path: str,
    subhalo_ids: np.ndarray,
    min_particles: int = 100,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Read stellar particles for multiple subhalos efficiently (sorted I/O).

    Returns dict: subhalo_id → (pos, mass), skipping halos with too few stars.
    """
    order  = np.argsort(subhalo_ids)
    sorted_ids = subhalo_ids[order]

    # Read all offsets and lengths at once
    with h5py.File(fof_path, "r") as fof:
        all_off = fof["Subhalo/SubhaloOffsetType"][sorted_ids, 4]
        all_len = fof["Subhalo/SubhaloLenType"][sorted_ids, 4]

    results: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    with h5py.File(snap_path, "r") as snap:
        ds_coords = snap["PartType4/IntCoordinates"]
        ds_mass   = snap["PartType4/Masses"]
        ds_sft    = snap["PartType4/GFM_StellarFormationTime"]

        for idx, sid in enumerate(sorted_ids):
            off = int(all_off[idx])
            n   = int(all_len[idx])
            if n < min_particles:
                continue

            int_coords = ds_coords[off:off + n]
            masses     = ds_mass[off:off + n]
            sft        = ds_sft[off:off + n]

            real_star = sft > 0
            if real_star.sum() < min_particles:
                continue

            pos = int_coords[real_star].astype(np.float32) * _INT_SCALE
            m   = masses[real_star]
            com = np.average(pos, axis=0, weights=m)
            pos -= com

            results[int(sid)] = (pos, m)

    return results
