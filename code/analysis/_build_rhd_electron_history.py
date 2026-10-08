#!/usr/bin/env python3
"""Reduce Lumina's conserved H/He ion totals for the Fig15 optical depth."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL")
BRANCHES = ("Flagship_new", "Flagship_below_z_4p75_new")
CACHE_VERSION = 2
CACHE = (ROOT / "figures/_intermediate_cache/modern_astrophysics_series/"
         "lumina_rhd_electron_history_ren20.npz")
X_H = 0.76
M_H = 1.6726e-24


def reduce_output(path: Path) -> dict[str, float]:
    with h5py.File(path, "r") as f:
        header = f["Header"].attrs
        rho = np.asarray(f["Density"], dtype=np.float64)
        hii = np.asarray(f["HII_Fraction"], dtype=np.float64)
        heii = np.asarray(f["HeII_Fraction"], dtype=np.float64)
        heiii = np.asarray(f["HeIII_Fraction"], dtype=np.float64)
        volume = np.asarray(f["Volume"], dtype=np.float64)
        hii_volume = np.asarray(f["HII_VolumeFraction"], dtype=np.float64)
        for field in (rho, hii, heii, heiii, volume, hii_volume):
            if field.shape != rho.shape or not np.all(np.isfinite(field)):
                raise ValueError(f"Invalid grid in {path}")
        if np.any(rho < 0) or np.any(volume <= 0):
            raise ValueError(f"Invalid density or volume in {path}")
        attrs = f["Density"].attrs
        if attrs["a_scaling"] != -3:
            raise ValueError(f"Unexpected density convention in {path}")
        # All three native ion abundances are relative to hydrogen nuclei.
        # Density times a mass-weighted abundance preserves the deposited ion total.
        rho_unit = float(attrs["to_cgs"]) * float(header["HubbleParam"]) ** float(attrs["h_scaling"])
        species_ne = [X_H / M_H * rho_unit * np.mean(rho * ion)
                      for ion in (hii, heii, 2 * heiii)]
        return {
            "redshift": float(header["Redshift"]),
            "ne_comoving_cm3": float(sum(species_ne)),
            "ne_hii_comoving_cm3": float(species_ne[0]),
            "ne_heii_comoving_cm3": float(species_ne[1]),
            "ne_heiii_comoving_cm3": float(species_ne[2]),
            "nh_comoving_cm3": float(X_H / M_H * rho_unit * np.mean(rho)),
            "q_hii_mass": float(np.average(hii, weights=rho)),
            "q_hii_volume": float(np.average(hii_volume, weights=volume)),
        }


def source_paths() -> list[Path]:
    paths = []
    for branch in BRANCHES:
        directory = BASE / branch / "postprocessing/ren_20/All"
        branch_paths = sorted(directory.glob("All_*.hdf5"))
        if not branch_paths:
            raise FileNotFoundError(directory)
        paths.extend(branch_paths)
    return paths


def source_key(paths: list[Path]) -> list[list]:
    return [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in paths]


def build_history(paths: list[Path] | None = None) -> dict[str, np.ndarray]:
    paths = source_paths() if paths is None else paths
    rows = []
    for i, path in enumerate(paths):
        rows.append(reduce_output(path))
        if (i + 1) % 100 == 0 or i + 1 == len(paths):
            print(f"[RHD] reduced {i + 1}/{len(paths)} outputs", flush=True)

    checks = []
    check_indices = set(np.linspace(0, len(paths) - 1, 9, dtype=int))
    for i in range(1, len(paths)):
        if paths[i].parent != paths[i - 1].parent:
            check_indices.update((i - 1, i))
    for i in sorted(check_indices):
        other = reduce_output(paths[i].parents[2] / "ren_40/All" / paths[i].name)
        reference = rows[i]
        relative_ne = other["ne_comoving_cm3"] / reference["ne_comoving_cm3"] - 1
        delta_q = other["q_hii_volume"] - reference["q_hii_volume"]
        if abs(relative_ne) > 2e-6 or abs(delta_q) > 2e-6:
            raise ValueError(f"Grid conservation check failed at {paths[i].name}")
        checks.append({"file": str(paths[i]), "relative_ne": relative_ne, "delta_q_volume": delta_q})
    order = np.argsort([r["redshift"] for r in rows])
    data = {key: np.array([rows[i][key] for i in order]) for key in rows[0]}
    if np.any(np.diff(data["redshift"]) <= 0):
        raise ValueError("Duplicate or unordered RHD redshifts")
    if data["redshift"][0] > 3 or data["redshift"][-1] < 29:
        raise ValueError("RHD history does not cover z=3 to approximately 30")
    metadata = {
        "version": CACHE_VERSION,
        "source_key": source_key(paths),
        "n_outputs": len(paths),
        "hydrogen_mass_fraction": X_H,
        "electron_definition": "X_H/m_H * mean(rho_comoving * (HII + HeII + 2*HeIII))",
        "volume_definition": "sum(HII_VolumeFraction * Volume) / sum(Volume)",
        "grid_checks_ren40": checks,
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **data, metadata=json.dumps(metadata))
    print(f"[RHD] saved {CACHE}", flush=True)
    return data


def load_history() -> dict[str, np.ndarray]:
    paths = source_paths()
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as f:
            metadata = json.loads(str(f["metadata"]))
            if (metadata.get("version") == CACHE_VERSION
                    and metadata.get("source_key") == source_key(paths)):
                return {key: f[key] for key in f.files if key != "metadata"}
    return build_history(paths)


if __name__ == "__main__":
    build_history()
