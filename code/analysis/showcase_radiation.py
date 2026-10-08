"""Radiation-grid projections shared by the showcase and its previews."""

from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

REN_BASE = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/"
    "Flagship_new/postprocessing/ren_320"
)
REN_INDEX = {57: 184, 74: 226, 86: 280, 97: 326, 102: 346, 106: 364, 111: 386, 121: 428}
SMOOTH_CMPC = 5.0


def slab_weights(n: int, box: float, center: float, depth: float) -> np.ndarray:
    """Fractional overlap of periodic Cartesian cells with the requested slab."""
    if n <= 0 or not 0 < depth <= box:
        raise ValueError("Expected positive grid size and a slab no deeper than the box")
    center %= box
    edges = np.linspace(0.0, box, n + 1)
    weights = np.zeros(n)
    for shift in (-box, 0.0, box):
        lo, hi = center - depth / 2 + shift, center + depth / 2 + shift
        weights += np.maximum(0.0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))
    np.testing.assert_allclose(weights.sum(), depth, rtol=1e-12)
    return weights / (box / n)


def load_slab(field: str, index: int, geometry: dict):
    if geometry["axis"] != 2:
        raise ValueError("Radiation projections expect the paper's z-axis slab")
    path = REN_BASE / field / f"{field}_{index:03d}.hdf5"
    with h5py.File(path, "r") as f:
        header = dict(f["Header"].attrs)
        data = f[field]
        n = int(header["NumPixels"])
        if data.ndim not in (3, 4) or data.shape[:3] != (n, n, n):
            raise ValueError(f"Unexpected shape in {path}: {data.shape}")
        np.testing.assert_allclose(float(header["BoxSize"]), geometry["boxsize"])
        weights = slab_weights(n, geometry["boxsize"], geometry["z0"], geometry["depth"])
        indices = np.flatnonzero(weights)
        values = np.asarray(data[:, :, indices], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {path}")
    return values, weights[indices], header


def project_energy_map(energy: np.ndarray, weights: np.ndarray, sigma: float):
    """Smoothed line-of-sight mean energy per voxel, without normalization."""
    if energy.ndim != 3 or weights.shape != (energy.shape[2],):
        raise ValueError("Energy and slab weights have incompatible shapes")
    if not np.isfinite(energy).all() or np.any(energy < 0):
        raise ValueError("Radiation energies must be finite and nonnegative")
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid slab weights")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Gaussian sigma must be finite and nonnegative")
    projected = gaussian_filter(np.sum(energy * weights, axis=2), sigma, mode="wrap")
    return projected / weights.sum()


def relative_energy_map(energy: np.ndarray, weights: np.ndarray, sigma: float, reference_energy=None):
    """Project energies relative to the slab mean or a full-box voxel mean."""
    projected = project_energy_map(energy, weights, sigma)
    if projected.mean() <= 0:
        raise ValueError("The slab must contain radiation")
    if reference_energy is None:
        return projected / projected.mean()
    if not np.isfinite(reference_energy) or reference_energy <= 0:
        raise ValueError("The box reference energy must be finite and positive")
    return projected / reference_energy


def energy_density_conversion(header):
    """erg/cMpc^3 per stored voxel energy unit; no proper-volume factor."""
    keys = ("UnitMass_in_g", "UnitVelocity_in_cm_per_s", "HubbleParam", "BoxSize", "NumPixels")
    if any(not np.isfinite(header[key]) or header[key] <= 0 for key in keys):
        raise ValueError("Energy conversion requires positive finite header units")
    hubble = float(header["HubbleParam"])
    energy_unit = float(header["UnitMass_in_g"]) / hubble * float(header["UnitVelocity_in_cm_per_s"])**2
    cell_cmpc = float(header["BoxSize"]) / 1000 / hubble / int(header["NumPixels"])
    return energy_unit / cell_cmpc**3


def load_absolute_uion(snap: int, geometry: dict, hubble: float, sigma_cmpc: float):
    energy, weights, header = load_slab("IonEnergy", REN_INDEX[snap], geometry)
    np.testing.assert_allclose(float(header["HubbleParam"]), hubble)
    cell_cmpc = geometry["boxsize"] / 1000 / hubble / energy.shape[0]
    field = project_energy_map(energy, weights, sigma_cmpc / cell_cmpc)
    return field * energy_density_conversion(header), float(header["Redshift"])


def load_relative_uion(snap: int, geometry: dict, hubble: float, sigma_cmpc: float, reference_energy=None):
    energy, weights, header = load_slab("IonEnergy", REN_INDEX[snap], geometry)
    cell_cmpc = geometry["boxsize"] / 1000 / hubble / energy.shape[0]
    field = relative_energy_map(energy, weights, sigma_cmpc / cell_cmpc, reference_energy)
    return field, float(header["Redshift"])
