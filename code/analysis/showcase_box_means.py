"""Full-box references for the showcase's projected relative fields."""

import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

from showcase_radiation import REN_BASE, REN_INDEX

CACHE_DIR = Path(__file__).resolve().parents[2] / "figures/_intermediate_cache/showcase_slab"
CACHE_VERSION = 2


def photon_rates(group, selection=slice(None)):
    """Intrinsic and escaped rates before the common unresolved-ISM factor."""
    outside = np.asarray(group["Ndot_outside"][selection], dtype=float)
    if group.name == "/outside_only":
        return outside, outside
    intrinsic = np.asarray(group["Ndot_int"][selection], dtype=float)
    escape = np.asarray(group["f_esc"][selection], dtype=float)
    return intrinsic * escape + outside, intrinsic + outside


def _nonnegative(values):
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected finite nonnegative field values")


def _grid_mean(path, field):
    with h5py.File(path, "r") as f:
        header = dict(f["Header"].attrs)
        data = f[field]
        n = int(header["NumPixels"])
        if data.shape != (n, n, n):
            raise ValueError(f"Unexpected grid shape in {path}: {data.shape}")
        total = 0.0
        for start in range(0, n, 16):
            values = np.asarray(data[start:start + 16], dtype=float)
            _nonnegative(values)
            total += values.sum(dtype=np.float64)
    return total / n**3, header


def compute_box_means(catalog_path, tab_path, density_path, energy_path):
    # Density is mass per comoving volume on an equal-volume Cartesian grid.
    # IonEnergy is energy per voxel, not density; the voxel volume cancels
    # only after a projected slab is divided by its line-of-sight weight sum.
    # Field definitions: https://www.thesan-project.com/thesan/cartesian.html
    gas_mean, density_header = _grid_mean(density_path, "Density")
    energy_mean, energy_header = _grid_mean(energy_path, "IonEnergy")
    with h5py.File(tab_path, "r") as tab:
        tab_header = dict(tab["Header"].attrs)
        n_groups = tab["Group/GroupPos"].shape[0]
    for header in (energy_header, tab_header):
        for key in ("BoxSize", "Redshift"):
            if not np.isclose(header[key], density_header[key], rtol=0, atol=0.002):
                raise ValueError(f"Mismatched {key} in full-box inputs")
    if energy_header["NumPixels"] != density_header["NumPixels"]:
        raise ValueError("Gas and radiation grids have different resolutions")
    if not np.isclose(energy_header["HubbleParam"], density_header["HubbleParam"]):
        raise ValueError("Gas and radiation grids have different HubbleParam")

    totals, selected, excluded = {}, {}, {}
    with h5py.File(catalog_path, "r") as cat:
        for name, group in (("root", cat), ("outside_only", cat.get("outside_only"))):
            if group is None:
                continue
            gids, rates = group["gid"], group["Ndot_outside"]
            if gids.shape != rates.shape:
                raise ValueError(f"Inconsistent catalog array shapes in {name}")
            totals[name], selected[name], excluded[name] = 0.0, 0, 0
            for start in range(0, len(gids), 1_000_000):
                gid = np.asarray(gids[start:start + 1_000_000], dtype=np.int64)
                values, _ = photon_rates(group, slice(start, start + 1_000_000))
                keep = (gid >= 0) & (gid < n_groups)
                _nonnegative(values[keep])
                totals[name] += values[keep].sum(dtype=np.float64)
                selected[name] += int(keep.sum())
                excluded[name] += int((~keep).sum())
    boxsize = float(density_header["BoxSize"])
    hubble = float(density_header["HubbleParam"])
    emissivity = sum(totals.values()) / (boxsize / 1000 / hubble)**3
    if min(gas_mean, energy_mean, emissivity) <= 0:
        raise ValueError("Full-box references must be positive")
    return {
        "redshift": float(density_header["Redshift"]),
        "boxsize": boxsize,
        "hubble": hubble,
        "gas_density_code": float(gas_mean),
        "ion_energy_per_voxel": float(energy_mean),
        "escaped_emissivity": float(emissivity),
        "escaped_rates_by_group": totals,
        "selected_counts": selected,
        "excluded_gid_counts": excluded,
    }


def load_box_means(snap, variant, geometry):
    from make_showcase_slab import CATALOG_DIR, get_simpath

    index = REN_INDEX[snap]
    paths = (
        CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5",
        Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5",
        REN_BASE / "Density" / f"Density_{index:03d}.hdf5",
        REN_BASE / "IonEnergy" / f"IonEnergy_{index:03d}.hdf5",
    )
    signatures = []
    for path in paths:
        stat = path.stat()
        signatures.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    cache = CACHE_DIR / f"box_means_snap{snap:03d}_{variant}.json"
    record = json.loads(cache.read_text()) if cache.exists() else {}
    if record.get("version") != CACHE_VERSION or record.get("sources") != signatures:
        record = {"version": CACHE_VERSION, "sources": signatures, "means": compute_box_means(*paths)}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=CACHE_DIR, suffix=".json", delete=False) as f:
            json.dump(record, f, indent=2)
            temporary = f.name
        os.replace(temporary, cache)
    means = record["means"]
    for key in ("boxsize", "redshift"):
        if not np.isclose(means[key], geometry[key], rtol=0, atol=0.002):
            raise ValueError(f"Full-box reference does not match slab {key}")
    return means
