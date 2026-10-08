"""
COLT IC file generation for THESAN simulation data.

This module provides functions to convert THESAN/AREPO snapshot data
to COLT radiative transfer input format with correct CGS units.

Usage:
    from thesan_python import colt_thesan

    ic_path = colt_thesan.build_colt_ic(
        basePath="/path/to/thesan/output",
        snap=127,
        gid=0,
        rmax_factor=2.0,
        out_dir="./ics"
    )
"""

import os
import numpy as np
import h5py
from functools import lru_cache

from . import snapshot, groupcat
from . import ini_THESAN as ini
from .util import minimal_image


# =============================================================================
# Internal helpers
# =============================================================================

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _get_snap_path(basePath: str, snap: int) -> str:
    """Get snapshot file path."""
    return snapshot.snapPath(basePath, snap)


def _get_gc_path(basePath: str, snap: int) -> str:
    """Get group catalog file path."""
    return groupcat.gcPath(basePath, snap)


# Optional gas fields that may or may not exist depending on the snapshot/run.
# Probed once per snapshot (lru_cache), then reused for all halos.
_OPTIONAL_GAS_FIELDS = (
    "GFM_Metallicity",
    "HII_Fraction", "HeII_Fraction", "HeIII_Fraction",
)


@lru_cache(maxsize=32)
def _available_optional_gas_fields(snap_path: str) -> tuple:
    """
    Return a tuple of optional gas field names that actually exist in this
    snapshot file.  Result is cached per snap_path so the HDF5 file is
    opened only once per (basePath, snap) across all halos in a worker.

    Also handles split-field storage (500cMpc_new_subfind layout): when
    PartType0 is absent from the main snap, check for per-field HDF5 files
    in the same directory (basePath/PartType0/{field}_{snap:03d}.hdf5).
    The snap_path is expected to be basePath/snap_{snap:03d}.hdf5 so we
    derive basePath and snapNum from it.
    """
    import os, re
    try:
        with h5py.File(snap_path, "r") as f:
            if "PartType0" in f:
                keys = set(f["PartType0"].keys())
                return tuple(field for field in _OPTIONAL_GAS_FIELDS if field in keys)

        # PartType0 missing from main snap — check for split-field files
        m = re.search(r"snap_(\d+)\.hdf5$", snap_path)
        if m:
            base = os.path.dirname(snap_path)
            snap_num = int(m.group(1))
            avail = []
            for field in _OPTIONAL_GAS_FIELDS:
                fpath = os.path.join(base, f"PartType0/{field}_{snap_num:03d}.hdf5")
                if os.path.isfile(fpath):
                    avail.append(field)
            return tuple(avail)
        return ()
    except Exception:
        return ()


@lru_cache(maxsize=32)
def _get_cosmology_and_units(basePath: str, snap: int):
    """
    Read cosmology and unit conversion factors from snapshot.

    Returns
    -------
    dict with keys:
        a, h, z, box_code, box_phys_kpc, a_over_h, int_scale,
        Omega0, OmegaB, OmegaL,
        density_to_cgs, vel2_to_cgs,
        UnitMass_in_g, UnitLength_in_cm, UnitVelocity_in_cm_per_s
    """
    snap_path = _get_snap_path(basePath, snap)

    with h5py.File(snap_path, "r") as f:
        header = f["Header"].attrs
        params = f["Parameters"].attrs

        a = float(header["Time"])
        h = float(params["HubbleParam"])
        z = (1.0 / a) - 1.0
        box_code = float(header["BoxSize"])  # ckpc/h

        a_over_h = a / h
        box_phys_kpc = box_code * a_over_h

        # IntToCoordFactor for IntCoordinates conversion
        int_scale = float(header.get("IntToCoordFactor", box_code / (2**32)))

        # Unit system
        UnitMass_in_g = float(params["UnitMass_in_g"])
        UnitLength_in_cm = float(params["UnitLength_in_cm"])
        UnitVelocity_in_cm_per_s = float(params["UnitVelocity_in_cm_per_s"])

        density_to_cgs = UnitMass_in_g / (UnitLength_in_cm**3)  # g/cm^3 per code
        vel2_to_cgs = UnitVelocity_in_cm_per_s**2  # cm^2/s^2 per code

        Omega0 = float(params["Omega0"])
        OmegaB = float(params["OmegaBaryon"])
        OmegaL = float(params.get("OmegaLambda", 1.0 - Omega0))

    return {
        "a": a, "h": h, "z": z,
        "box_code": box_code,
        "box_phys_kpc": box_phys_kpc,
        "a_over_h": a_over_h,
        "int_scale": int_scale,
        "Omega0": Omega0,
        "OmegaB": OmegaB,
        "OmegaL": OmegaL,
        "density_to_cgs": density_to_cgs,
        "vel2_to_cgs": vel2_to_cgs,
        "UnitMass_in_g": UnitMass_in_g,
        "UnitLength_in_cm": UnitLength_in_cm,
        "UnitVelocity_in_cm_per_s": UnitVelocity_in_cm_per_s,
    }


def _get_halo_center_and_r200(basePath: str, snap: int, gid: int, mode: str, cosmo: dict):
    """
    Get halo/subhalo center position and R200.

    Returns
    -------
    center_phys_kpc : ndarray (3,)
        Center position in physical kpc
    r200_phys_kpc : float
        R200 in physical kpc
    """
    a, h = cosmo["a"], cosmo["h"]
    box_code = cosmo["box_code"]

    with h5py.File(_get_gc_path(basePath, snap), "r") as g:
        if mode == "halo":
            pos_code = g["Group/GroupPos"][gid]  # ckpc/h
            r200_code = g["Group/Group_R_Crit200"][gid]  # ckpc/h
        else:
            pos_code = g["Subhalo/SubhaloPos"][gid]
            parent_gid = g["Subhalo/SubhaloGrNr"][gid]
            r200_code = g["Group/Group_R_Crit200"][parent_gid]

    # Convert to physical kpc
    center_phys_kpc = (pos_code % box_code) * (a / h)
    r200_phys_kpc = r200_code * (a / h)

    return center_phys_kpc, r200_phys_kpc


def _load_gas_data(basePath: str, snap: int, gid: int, mode: str, cosmo: dict,
                   center_phys_kpc: np.ndarray, rmax_phys_kpc: float,
                   reader=None):
    """
    Load and process gas cell data.

    Returns dict with CGS quantities: r, rho, n_H, Z, e_int, SFR, x_HI, x_HeI, x_HeII, x_e
    """
    box_phys_kpc = cosmo["box_phys_kpc"]
    density_to_cgs = cosmo["density_to_cgs"]
    vel2_to_cgs = cosmo["vel2_to_cgs"]

    # Required fields (must exist)
    required_fields = [
        "Coordinates", "Masses", "Density", "InternalEnergy",
        "StarFormationRate"
    ]

    # Probe which optional fields are available in this snapshot (cached per
    # snap_path, so the HDF5 file is opened only once across all halos).
    snap_path = snapshot.snapPath(basePath, snap)
    avail_optional = _available_optional_gas_fields(snap_path)

    # Load required + all available optional fields in a single call.
    all_fields = required_fields + list(avail_optional)
    if reader is not None and mode == "halo":
        data = reader.load_halo_fields(gid, "gas", all_fields)
    elif mode == "halo":
        data = snapshot.loadHalo(basePath, snap, gid, "gas", fields=all_fields)
    else:
        data = snapshot.loadSubhalo(basePath, snap, gid, "gas", fields=all_fields)

    if data.get("count", 0) == 0:
        return None

    # Coordinates already in physical kpc from loadHalo/loadSubhalo
    r_kpc = np.asarray(data["Coordinates"], dtype=np.float64)

    # Apply radial cut
    dr = minimal_image(r_kpc - center_phys_kpc, box_phys_kpc)
    dist = np.linalg.norm(dr, axis=1)
    keep = dist <= rmax_phys_kpc

    if not np.any(keep):
        return None

    n_cells = np.sum(keep)

    # Position in cm (relative to center)
    r_cm = dr[keep] * ini.KPC_IN_CM

    # Density [g/cm^3]
    rho = np.asarray(data["Density"], dtype=np.float64)[keep] * density_to_cgs

    # Metallicity
    Z = np.asarray(data.get("GFM_Metallicity", np.zeros(len(r_kpc))), dtype=np.float64)[keep]

    # Internal energy [cm^2/s^2]
    e_int = np.asarray(data.get("InternalEnergy", np.zeros(len(r_kpc))), dtype=np.float64)[keep] * vel2_to_cgs

    # Star formation rate [Msun/yr]
    SFR = np.asarray(data.get("StarFormationRate", np.zeros(len(r_kpc))), dtype=np.float64)[keep]

    # Hydrogen mass fraction from GFM_Metals
    if "GFM_Metals" in data:
        GFM_M = np.asarray(data["GFM_Metals"], dtype=np.float64)[keep]
        X_H = np.clip(GFM_M[:, 0], 1e-6, 0.999999)
    else:
        X_H = np.full(n_cells, ini.HYDROGEN_MASSFRAC_DEFAULT, dtype=np.float64)

    # n_H [1/cm^3] = X * rho / m_p
    n_H = (X_H * rho) / ini.M_PROTON_G

    # Ionization fractions (HeI computed from HeII + HeIII)
    HII = np.asarray(data.get("HII_Fraction", np.zeros(len(r_kpc))), dtype=np.float64)[keep]
    HeII_frac = np.asarray(data.get("HeII_Fraction", np.zeros(len(r_kpc))), dtype=np.float64)[keep]
    HeIII_frac = np.asarray(data.get("HeIII_Fraction", np.zeros(len(r_kpc))), dtype=np.float64)[keep]

    # Convert to COLT format
    x_HII = np.clip(HII, 0.0, 1.0)
    x_HI = np.clip(1.0 - x_HII, 0.0, 1.0)

    # Helium: convert from n_HeX/n_H to ionization fractions
    yfac = (1.0 - X_H) / (4.0 * X_H)
    safe_y = np.where(yfac > 0.0, yfac, 1.0)

    x_HeII = np.clip(HeII_frac / safe_y, 0.0, 1.0)
    x_HeIII = np.clip(HeIII_frac / safe_y, 0.0, 1.0)
    x_HeI = np.clip(1.0 - x_HeII - x_HeIII, 0.0, 1.0)

    # Electron fraction
    x_e = np.clip(x_HII + yfac * (x_HeII + 2.0 * x_HeIII), 0.0, None)

    return {
        "r": r_cm,
        "rho": rho,
        "n_H": n_H,
        "Z": Z,
        "e_int": e_int,
        "SFR": SFR,
        "x_HI": x_HI,
        "x_HeI": x_HeI,
        "x_HeII": x_HeII,
        "x_e": x_e,
        "n_cells": n_cells,
    }


def _load_star_data(basePath: str, snap: int, gid: int, mode: str, cosmo: dict,
                    center_phys_kpc: np.ndarray, rmax_phys_kpc: float,
                    reader=None):
    """
    Load and process star particle data.

    Returns dict with: r, m_msun, m_init_msun, age_Gyr, Z, particle_ids, n_stars
    """
    a = cosmo["a"]
    h = cosmo["h"]
    box_phys_kpc = cosmo["box_phys_kpc"]

    fields = [
        "Coordinates", "Masses", "ParticleIDs",
        "GFM_StellarFormationTime", "GFM_InitialMass", "GFM_Metallicity"
    ]

    if reader is not None and mode == "halo":
        data = reader.load_halo_fields(gid, "stars", fields)
    elif mode == "halo":
        data = snapshot.loadHalo(basePath, snap, gid, "stars", fields=fields)
    else:
        data = snapshot.loadSubhalo(basePath, snap, gid, "stars", fields=fields)

    if data.get("count", 0) == 0:
        return None

    r_kpc = np.asarray(data["Coordinates"], dtype=np.float64)

    # Radial cut + filter wind particles (a_form <= 0)
    dr = minimal_image(r_kpc - center_phys_kpc, box_phys_kpc)
    keep = np.linalg.norm(dr, axis=1) <= rmax_phys_kpc
    a_form = np.asarray(data["GFM_StellarFormationTime"], dtype=np.float64)
    keep &= (a_form > 0.0)

    if not np.any(keep):
        return None

    r_cm = dr[keep] * ini.KPC_IN_CM
    m_msun = np.asarray(data["Masses"], dtype=np.float64)[keep] * (1.0e10 / h)
    m_init_msun = np.asarray(data["GFM_InitialMass"], dtype=np.float64)[keep] * (1.0e10 / h)
    age_Gyr = ini.stellar_age_Gyr(a, a_form[keep])
    Z = np.asarray(data["GFM_Metallicity"], dtype=np.float64)[keep]
    pids = np.asarray(data["ParticleIDs"], dtype=np.int64)[keep]

    return {
        "r": r_cm,
        "m_msun": m_msun,
        "m_init_msun": m_init_msun,
        "age_Gyr": age_Gyr,
        "Z": Z,
        "n_stars": int(np.sum(keep)),
        "particle_ids": pids,
    }


def _write_colt_ic(out_path: str, gas_data: dict, star_data: dict, cosmo: dict, r_box_cm: float):
    """Write COLT IC HDF5 file."""

    n_cells = gas_data["n_cells"] if gas_data else 0
    n_stars = star_data["n_stars"] if star_data else 0

    with h5py.File(out_path, "w") as f:
        # Attributes
        f.attrs["n_cells"] = int(n_cells)
        f.attrs["n_stars"] = int(n_stars)
        f.attrs["redshift"] = float(cosmo["z"])
        f.attrs["Omega0"] = float(cosmo["Omega0"])
        f.attrs["OmegaB"] = float(cosmo["OmegaB"])
        f.attrs["h100"] = float(cosmo["h"])
        f.attrs["r_box"] = float(r_box_cm)

        # Gas data
        if gas_data and n_cells > 0:
            f.create_dataset("r", data=gas_data["r"])
            f["r"].attrs["units"] = b"cm"

            f.create_dataset("rho", data=gas_data["rho"])
            f["rho"].attrs["units"] = b"g/cm^3"

            f.create_dataset("n_H", data=gas_data["n_H"])
            f["n_H"].attrs["units"] = b"1/cm^3"

            f.create_dataset("Z", data=gas_data["Z"])

            f.create_dataset("e_int", data=gas_data["e_int"])
            f["e_int"].attrs["units"] = b"cm^2/s^2"

            f.create_dataset("SFR", data=gas_data["SFR"])
            f["SFR"].attrs["units"] = b"Msun/yr"

            f.create_dataset("x_HI", data=gas_data["x_HI"])
            f.create_dataset("x_HeI", data=gas_data["x_HeI"])
            f.create_dataset("x_HeII", data=gas_data["x_HeII"])
            f.create_dataset("x_e", data=gas_data["x_e"])

        # Star data
        if star_data and n_stars > 0:
            f.create_dataset("r_star", data=star_data["r"])
            f["r_star"].attrs["units"] = b"cm"

            f.create_dataset("m_star", data=star_data["m_msun"])
            f["m_star"].attrs["units"] = b"Msun"

            f.create_dataset("m_init_star", data=star_data["m_init_msun"])
            f["m_init_star"].attrs["units"] = b"Msun"

            f.create_dataset("age_star", data=star_data["age_Gyr"])
            f["age_star"].attrs["units"] = b"Gyr"

            f.create_dataset("Z_star", data=star_data["Z"])
            f.create_dataset("particle_ids_star", data=star_data["particle_ids"])


# =============================================================================
# Public API
# =============================================================================

def build_colt_ic(basePath: str, snap: int, gid: int, *,
                  mode: str = "halo",
                  rmax_factor: float = 2.0,
                  out_dir: str = ".",
                  out_tag: str = None,
                  reader=None,
                  verbose: bool = True):
    """
    Build COLT IC file from THESAN snapshot data.

    Parameters
    ----------
    basePath : str
        Path to THESAN output directory (containing snap_XXX.hdf5, fof_subhalo_tab_XXX.hdf5)
    snap : int
        Snapshot number
    gid : int
        Halo or subhalo ID
    mode : str
        "halo" or "subhalo"
    rmax_factor : float
        Extract particles within rmax_factor * R200
    out_dir : str
        Output directory for IC files
    out_tag : str
        Custom output tag (default: "{snap:03d}_g{gid}")
    reader : snapshot.SnapReader or None
        If provided, use persistent HDF5 file handles (avoids per-halo open/close).
        If None, falls back to legacy per-call file access.
    verbose : bool
        Print progress messages

    Returns
    -------
    str or None
        Path to output IC file, or None if no stars found
    """
    # Get cosmology and unit conversions
    cosmo = _get_cosmology_and_units(basePath, snap)

    if verbose:
        print(f"[Info] a={cosmo['a']:.6f}, h={cosmo['h']:.4f}, z={cosmo['z']:.2f}")

    # Get halo center and R200
    if reader is not None and mode == "halo":
        center_phys_kpc, r200_phys_kpc = reader.get_halo_center_and_r200(gid, cosmo)
    else:
        center_phys_kpc, r200_phys_kpc = _get_halo_center_and_r200(basePath, snap, gid, mode, cosmo)
    rmax_phys_kpc = rmax_factor * r200_phys_kpc

    if verbose:
        print(f"[Info] R200={r200_phys_kpc:.2f} kpc; keep <= {rmax_factor:.1f}*R200 = {rmax_phys_kpc:.2f} kpc")

    # Load star data FIRST (cheap ~0.5s) — skip gas I/O if no valid stars
    star_data = _load_star_data(basePath, snap, gid, mode, cosmo, center_phys_kpc, rmax_phys_kpc, reader=reader)
    n_stars = star_data["n_stars"] if star_data else 0

    # Skip if no stars (COLT needs sources)
    if n_stars == 0:
        if verbose:
            print(f"[SKIP] No stars in selection for {mode} {gid}")
        return None

    # Inline emission sphere check: ensure at least one star is within R200
    # (emission_radius = EMISSION_RADIUS_BBOX * r_box = 0.5 * 2*R200 = R200)
    r200_cm = (rmax_phys_kpc / rmax_factor) * ini.KPC_IN_CM
    star_dist = np.linalg.norm(star_data["r"], axis=1)
    if not np.any(star_dist < r200_cm):
        if verbose:
            print(f"[SKIP] No stars within emission sphere (R200) for {mode} {gid}")
        return None

    # Load gas data (expensive ~1.5s) — only reached when stars are valid
    gas_data = _load_gas_data(basePath, snap, gid, mode, cosmo, center_phys_kpc, rmax_phys_kpc, reader=reader)
    n_cells = gas_data["n_cells"] if gas_data else 0

    # Safety: COLT requires gas cells for radiative transfer
    if n_cells == 0:
        if verbose:
            print(f"[SKIP] No gas cells within rmax for {mode} {gid} (has {n_stars} stars)")
        return None

    if verbose:
        print(f"[Info] n_cells={n_cells}, n_stars={n_stars}")

    # Output path
    if out_tag is None:
        tag = "g" if mode == "halo" else "sub"
        out_tag = f"{snap:03d}_{tag}{gid}"

    out_base = os.path.join(out_dir, "ics")
    _ensure_dir(out_base)
    out_path = os.path.join(out_base, f"colt_{out_tag}.hdf5")

    # r_box in cm
    r_box_cm = rmax_phys_kpc * ini.KPC_IN_CM

    # Write IC file
    _write_colt_ic(out_path, gas_data, star_data, cosmo, r_box_cm)

    if verbose:
        print(f"[OK] Wrote COLT IC -> {out_path}")

    return out_path