#!/usr/bin/env python3
"""
Step 4: Merge individual COLT outputs into a single escape fraction catalog

Creates ion_[snap].hdf5 following the THESAN escape fraction catalog format:
- Attributes: simulation-wide parameters (BoxSize, Redshift, cosmology, etc.)
- Datasets: per-halo arrays (L_int, Ndot_int, f_esc, M_200, etc.)

Usage:
    python merge_catalog.py --snap 121
    python merge_catalog.py --snap 121           # 不删
    python merge_catalog.py --snap 121 --cleanup # 删
"""

import os
import glob
import argparse
import numpy as np
import hdf5plugin  # noqa: F401 — register compression filters (LZ4/Blosc) before any HDF5 reads
import h5py

from config import (
    SIMPATH, OUTPUT_DIR, CATALOGS_DIR, TABLES_DIR,
    BIN_EDGES_EV, KPC_IN_CM, MSUN_IN_G,
    SNAP_MIN, SNAP_MAX
)


def find_groupcat_files(simpath: str, snap: int):
    """Find group catalog files."""
    files = glob.glob(os.path.join(simpath, f"fof_subhalo_tab_{snap:03d}.hdf5"))
    if not files:
        raise FileNotFoundError(f"No group catalog for snap={snap} in {simpath}")
    return sorted(files)


def find_snapshot_file(simpath: str, snap: int):
    """Find snapshot file for header info."""
    path = os.path.join(simpath, f"snap_{snap:03d}.hdf5")
    if os.path.exists(path):
        return path
    raise FileNotFoundError(f"No snapshot file for snap={snap} in {simpath}")


def read_runlist(snap: int, tables_dir: str):
    """Read runlist and return dict of gid -> subhalo_id."""
    path = os.path.join(tables_dir, f"runlist_snap{snap:03d}.tsv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Runlist not found: {path}")

    data = {}
    with open(path, "r") as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                gid = int(parts[0])
                subhalo_id = int(parts[1])
                data[gid] = subhalo_id
    return data


def read_runlist_L(snap: int, tables_dir: str):
    """Read runlist_L and return dict of gid -> {Lx, Ly, Lz, flag}."""
    path = os.path.join(tables_dir, f"runlist_snap{snap:03d}_L.tsv")
    if not os.path.exists(path):
        return {}

    data = {}
    with open(path, "r") as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                gid = int(parts[0])
                data[gid] = {
                    "Lx": float(parts[2]),
                    "Ly": float(parts[3]),
                    "Lz": float(parts[4]),
                    "flag": parts[5] if len(parts) >= 6 else "ok",
                }
    return data


def get_simulation_attrs(simpath: str, snap: int):
    """Get simulation-wide attributes from snapshot header."""
    snap_file = find_snapshot_file(simpath, snap)

    with h5py.File(snap_file, "r") as f:
        header = f["Header"].attrs
        params = f["Parameters"].attrs

        attrs = {
            "BoxSize": float(header["BoxSize"]),  # ckpc/h
            "Redshift": float(header.get("Redshift", (1.0 / header["Time"]) - 1.0)),
            "Time": float(header["Time"]),  # scale factor a
            "HubbleParam": float(params["HubbleParam"]),
            "Omega0": float(params["Omega0"]),
            "OmegaBaryon": float(params["OmegaBaryon"]),
            "OmegaLambda": float(params.get("OmegaLambda", 1.0 - params["Omega0"])),
            "UnitLength_in_cm": float(params["UnitLength_in_cm"]),
            "UnitMass_in_g": float(params["UnitMass_in_g"]),
            "UnitVelocity_in_cm_per_s": float(params["UnitVelocity_in_cm_per_s"]),
        }

    # Count total groups and subgroups
    gc_files = find_groupcat_files(simpath, snap)
    n_groups = 0
    n_subgroups = 0
    for gf in gc_files:
        with h5py.File(gf, "r") as f:
            if "Header" in f:
                n_groups += int(f["Header"].attrs.get("Ngroups_ThisFile", 0))
                n_subgroups += int(f["Header"].attrs.get("Nsubgroups_ThisFile", 0))
            elif "Group" in f:
                n_groups += f["Group/GroupLenType"].shape[0]

    attrs["Ngroups_Total"] = n_groups
    attrs["Nsubgroups_Total"] = n_subgroups

    return attrs


def get_halo_properties(simpath: str, snap: int, gids: list):
    """
    Get halo properties (M_200, R_200, M_gas, M_stars, SFR_200) from group catalog.

    Returns dict of arrays indexed by position in gids list.
    """
    gc_files = find_groupcat_files(simpath, snap)

    # Read all group data
    all_M200 = []
    all_R200 = []
    all_M_gas = []
    all_M_stars = []
    all_SFR = []
    all_FirstSub = []

    for gf in gc_files:
        with h5py.File(gf, "r") as f:
            if "Group" not in f:
                continue

            grp = f["Group"]
            n = grp["GroupLenType"].shape[0]

            # M_200 (Group_M_Crit200 in 1e10 Msun/h)
            if "Group_M_Crit200" in grp:
                all_M200.append(grp["Group_M_Crit200"][:])
            else:
                all_M200.append(np.zeros(n))

            # R_200 (Group_R_Crit200 in ckpc/h)
            if "Group_R_Crit200" in grp:
                all_R200.append(grp["Group_R_Crit200"][:])
            else:
                all_R200.append(np.zeros(n))

            # Gas mass (GroupMassType[:, 0])
            if "GroupMassType" in grp:
                all_M_gas.append(grp["GroupMassType"][:, 0])
            else:
                all_M_gas.append(np.zeros(n))

            # Stellar mass (GroupMassType[:, 4])
            if "GroupMassType" in grp:
                all_M_stars.append(grp["GroupMassType"][:, 4])
            else:
                all_M_stars.append(np.zeros(n))

            # SFR (GroupSFR)
            if "GroupSFR" in grp:
                all_SFR.append(grp["GroupSFR"][:])
            else:
                all_SFR.append(np.zeros(n))

            # FirstSub
            if "GroupFirstSub" in grp:
                all_FirstSub.append(grp["GroupFirstSub"][:])
            else:
                all_FirstSub.append(np.full(n, -1, dtype=np.int64))

    # Concatenate
    M200_all = np.concatenate(all_M200) if all_M200 else np.array([])
    R200_all = np.concatenate(all_R200) if all_R200 else np.array([])
    M_gas_all = np.concatenate(all_M_gas) if all_M_gas else np.array([])
    M_stars_all = np.concatenate(all_M_stars) if all_M_stars else np.array([])
    SFR_all = np.concatenate(all_SFR) if all_SFR else np.array([])
    FirstSub_all = np.concatenate(all_FirstSub) if all_FirstSub else np.array([])

    # Extract for selected gids
    N = len(gids)
    result = {
        "M_200": np.zeros(N),
        "R_200": np.zeros(N),
        "M_gas": np.zeros(N),
        "M_stars": np.zeros(N),
        "SFR_200": np.zeros(N),
        "subhalo_id": np.full(N, -1, dtype=np.int64),
    }

    for i, gid in enumerate(gids):
        if gid < len(M200_all):
            result["M_200"][i] = M200_all[gid]
            result["R_200"][i] = R200_all[gid]
            result["M_gas"][i] = M_gas_all[gid]
            result["M_stars"][i] = M_stars_all[gid]
            result["SFR_200"][i] = SFR_all[gid]
            result["subhalo_id"][i] = FirstSub_all[gid]

    return result


def aggregate_bins(edges_eV, values, target_edges=BIN_EDGES_EV):
    """
    Aggregate fine bins into 3 coarse bins (HI, HeI, HeII).

    Args:
        edges_eV: Fine bin edges (N+1 values)
        values: Fine bin values (N values)
        target_edges: [13.6, 24.59, 54.42, inf]

    Returns:
        Array of 3 values for HI, HeI, HeII bins
    """
    result = np.zeros(3)

    for i, val in enumerate(values):
        E_low = edges_eV[i]
        E_high = edges_eV[i + 1] if i + 1 < len(edges_eV) else np.inf

        E_mid = 0.5 * (E_low + E_high)

        if E_mid < target_edges[1]:  # HI: < 24.59 eV
            result[0] += val
        elif E_mid < target_edges[2]:  # HeI: 24.59 - 54.42 eV
            result[1] += val
        else:  # HeII: > 54.42 eV
            result[2] += val

    return result


def aggregate_fesc_bins(edges_eV, fesc_bins, Ndot_bins, target_edges=BIN_EDGES_EV):
    """
    Aggregate escape fractions using Ndot-weighted average.
    """
    result = np.zeros(3)
    weights = np.zeros(3)

    for i, (fesc, Ndot) in enumerate(zip(fesc_bins, Ndot_bins)):
        E_low = edges_eV[i]
        E_high = edges_eV[i + 1] if i + 1 < len(edges_eV) else np.inf
        E_mid = 0.5 * (E_low + E_high)

        if E_mid < target_edges[1]:
            result[0] += fesc * Ndot
            weights[0] += Ndot
        elif E_mid < target_edges[2]:
            result[1] += fesc * Ndot
            weights[1] += Ndot
        else:
            result[2] += fesc * Ndot
            weights[2] += Ndot

    # Weighted average
    for j in range(3):
        if weights[j] > 0:
            result[j] /= weights[j]

    return result


def extract_colt_output(colt_file: str, ic_file: str = None):
    """
    Extract all data from a single COLT output file.

    Returns dict with all relevant quantities (everything except photons/
    and images). Stars data is included along with particle IDs from IC file.

    Args:
        colt_file: Path to COLT output HDF5
        ic_file: Path to IC file (for reading star particle IDs)
    """
    with h5py.File(colt_file, "r") as f:
        attrs = dict(f.attrs)

        # --- Top-level scalar attributes ---
        data = {
            "L_int": attrs.get("L_tot", 0.0),
            "Ndot_int": attrs.get("Ndot_tot", 0.0),
            "f_esc": attrs.get("f_esc", 0.0),
            "f_HeI": attrs.get("f_HeI", 0.0),
            "f_HeII": attrs.get("f_HeII", 0.0),
            "f_abs": attrs.get("f_abs", 0.0),
            "l_abs": attrs.get("l_abs", 0.0),
            "f_HI": attrs.get("f_HI", 0.0),
            "f_src": attrs.get("f_src", 0.0),
            "L_tot_HI": attrs.get("L_tot_HI", 0.0),
            "Ndot_tot_HI": attrs.get("Ndot_tot_HI", 0.0),
            "f_esc_HI": attrs.get("f_esc_HI", 0.0),
            "f_abs_HI": attrs.get("f_abs_HI", 0.0),
            "f_src_HI": attrs.get("f_src_HI", 0.0),
            "n_photons": attrs.get("n_photons", 0),
            "n_photons_esc": attrs.get("n_photons_esc", 0.0),
            "n_photons_abs": attrs.get("n_photons_abs", 0.0),
            "n_photons_src": attrs.get("n_photons_src", 0.0),
            "n_iter": attrs.get("n_iter", 0),
            "d_L": attrs.get("d_L", 0.0),
            "radial_avg_pixel_arcsec": attrs.get("radial_avg_pixel_arcsec", 0.0),
            "radial_avg_pixel_width": attrs.get("radial_avg_pixel_width", 0.0),
            "radial_avg_radius": attrs.get("radial_avg_radius", 0.0),
        }

        # --- Bin data (full 31 bins + aggregated 3 bins) ---
        if "bin/edges_eV" in f and "bin/L" in f:
            edges_eV = f["bin/edges_eV"][:]
            L_bins = f["bin/L"][:]
            Ndot_bins = f["bin/Ndot"][:]
            fesc_bins = f["bin/f_esc"][:]

            # Aggregate to 3 bands (HI / HeI / HeII) — used only for scalars
            _fesc_3band = aggregate_fesc_bins(edges_eV, fesc_bins, Ndot_bins)
            data["bin_L_int"] = aggregate_bins(edges_eV, L_bins)
            data["bin_Ndot_int"] = aggregate_bins(edges_eV, Ndot_bins)

            # Ndot-weighted f_esc per band (overrides COLT attrs)
            data["f_esc_HI"] = float(_fesc_3band[0])
            data["f_esc_HeI"] = float(_fesc_3band[1])
            data["f_esc_HeII"] = float(_fesc_3band[2])

            # Full 31-bin arrays (canonical names matching write_partial_catalog)
            data["bin_edges_eV"] = edges_eV    # (32,)
            data["bin_L"] = L_bins             # (31,)
            data["bin_Ndot"] = Ndot_bins       # (31,)
            data["bin_f_esc"] = fesc_bins      # (31,)
            for key in ["f_abs", "f_src", "f_HI", "f_HeI", "f_HeII",
                         "l_abs", "mean_energy",
                         "n_photons_HI", "n_photons_abs", "n_photons_esc", "n_photons_src"]:
                if f"bin/{key}" in f:
                    data[f"bin_{key}"] = f[f"bin/{key}"][:]   # (31,)
        else:
            data["bin_L_int"] = np.zeros(3)
            data["bin_Ndot_int"] = np.zeros(3)

        # --- Convergence data ---
        if "conv" in f:
            for key in f["conv"]:
                data[f"conv_{key}"] = f[f"conv/{key}"][:]  # each (2,)

        # --- Dust data (same for all halos in a snapshot, store once) ---
        if "dust" in f:
            for key in f["dust"]:
                data[f"dust_{key}"] = f[f"dust/{key}"][:]  # each (31,)
            for attr_key in ["dust_to_metal", "f_dust", "f_ion",
                             "helium_fraction", "hydrogen_fraction", "T_sputter"]:
                if attr_key in f["dust"].attrs:
                    data[f"dust_attr_{attr_key}"] = f["dust"].attrs[attr_key]

        # --- Top-level array datasets ---
        if "mu" in f:
            data["mu"] = f["mu"][:]          # (n_mu,)
        if "mu2" in f:
            data["mu2"] = f["mu2"][:]        # (n_mu,)
        if "map" in f:
            data["map"] = f["map"][:]        # (n_pix_map,)

        # Radial average
        if "radial_avg" in f:
            data["radial_avg"] = f["radial_avg"][:]
        if "radial_avg_pixel_arcsec2" in f:
            data["radial_avg_pixel_arcsec2"] = f["radial_avg_pixel_arcsec2"][:]
        if "radial_avg_pixel_areas" in f:
            data["radial_avg_pixel_areas"] = f["radial_avg_pixel_areas"][:]

        # Sources
        if "sources/escape_center" in f:
            data["escape_center"] = f["sources/escape_center"][:]  # (3,)
        if "sources/bin_n_stars_eff" in f:
            data["bin_n_stars_eff"] = f["sources/bin_n_stars_eff"][:]  # (31,)

        # --- Stars data (variable-length per halo) ---
        stars = {}
        if "stars" in f:
            for key in f["stars"]:
                stars[key] = f[f"stars/{key}"][:]
            # Store n_valid/n_invalid from group attrs (used to compute total IC star count)
            g_attrs = dict(f["stars"].attrs)
            if "n_valid_stars" in g_attrs:
                stars["_n_valid"] = int(g_attrs["n_valid_stars"])
            if "n_invalid_stars" in g_attrs:
                stars["_n_invalid"] = int(g_attrs["n_invalid_stars"])
        data["_stars"] = stars

    # Read particle IDs and stellar properties from IC file, aligned to COLT's valid stars.
    # COLT stores valid_indices or invalid_indices (whichever is smaller) in stars/ group.
    # If neither is present, all IC stars are valid (n_invalid == 0).
    # Fallback: recompute mask from positions using strict < (COLT uses r^2 >= emission_r^2).
    if ic_file and os.path.exists(ic_file):
        try:
            with h5py.File(ic_file, "r") as f_ic:
                if "particle_ids_star" not in f_ic:
                    pass
                else:
                    # Prefer COLT-reported total (n_valid + n_invalid) over IC attr
                    stars = data["_stars"]
                    if "_n_valid" in stars and "_n_invalid" in stars:
                        n_stars_ic = stars["_n_valid"] + stars["_n_invalid"]
                    else:
                        n_stars_ic = int(f_ic.attrs.get("n_stars", len(f_ic["particle_ids_star"])))

                    if "valid_indices" in stars:
                        valid_mask = np.zeros(n_stars_ic, dtype=bool)
                        valid_mask[stars["valid_indices"].astype(int)] = True
                    elif "invalid_indices" in stars:
                        valid_mask = np.ones(n_stars_ic, dtype=bool)
                        valid_mask[stars["invalid_indices"].astype(int)] = False
                    elif "r_star" in f_ic:
                        # Fallback: strict < matches COLT's r^2 >= emission_r^2 condition
                        r_box = float(f_ic.attrs["r_box"])
                        r_star_ic = f_ic["r_star"][:]  # (n_stars_ic, 3) cm, relative to center
                        valid_mask = np.linalg.norm(r_star_ic, axis=1) < 0.5 * r_box
                    else:
                        valid_mask = np.ones(n_stars_ic, dtype=bool)

                    data["_stars"]["particle_ids"] = f_ic["particle_ids_star"][:][valid_mask]
                    if "age_star" in f_ic:
                        data["_stars"]["age_star"] = f_ic["age_star"][:][valid_mask]
                    if "m_init_star" in f_ic:
                        data["_stars"]["m_init_star"] = f_ic["m_init_star"][:][valid_mask]
        except Exception:
            pass

    # Remove internal fields — only needed above to build valid_mask, not for catalog
    for _k in ("valid_indices", "invalid_indices", "_n_valid", "_n_invalid"):
        data["_stars"].pop(_k, None)

    return data


def merge_catalog(snap: int, simpath: str, output_dir: str, tables_dir: str,
                  catalogs_dir: str, cleanup: bool = False, verbose: bool = True):
    """
    Merge all COLT outputs for a snapshot into a single catalog.
    """
    os.makedirs(catalogs_dir, exist_ok=True)

    # Read runlist to get ordered list of gids
    runlist_data = read_runlist(snap, tables_dir)
    gids = sorted(runlist_data.keys())

    if verbose:
        print(f"[snap {snap:03d}] {len(gids)} halos in runlist")

    # Find COLT output files
    colt_pattern = os.path.join(output_dir, f"ion_{snap:03d}_g*.hdf5")
    colt_files = glob.glob(colt_pattern)

    if verbose:
        print(f"[snap {snap:03d}] Found {len(colt_files)} COLT output files")

    # Map gid -> file path
    gid_to_file = {}
    for fpath in colt_files:
        base = os.path.basename(fpath)
        # Parse ion_XXX_gYYY.hdf5
        try:
            parts = base.replace(".hdf5", "").split("_g")
            gid = int(parts[-1])
            gid_to_file[gid] = fpath
        except:
            continue

    # Read angular momentum data (flag + L direction)
    L_data = read_runlist_L(snap, tables_dir)

    # Initialize arrays
    N = len(gids)
    arrays = {
        "gid": np.array(gids, dtype=np.int64),
        "subhalo_id": np.full(N, -1, dtype=np.int64),
        "L_int": np.zeros(N),
        "Ndot_int": np.zeros(N),
        "f_esc": np.zeros(N),
        "f_HeI": np.zeros(N),
        "f_HeII": np.zeros(N),
        "f_abs": np.zeros(N),
        "l_abs": np.zeros(N),
        "bin_L_int": np.zeros((N, 3)),
        "bin_Ndot_int": np.zeros((N, 3)),
        "bin_f_esc": np.zeros((N, 3)),
        "M_200": np.zeros(N),
        "R_200": np.zeros(N),
        "M_gas": np.zeros(N),
        "M_stars": np.zeros(N),
        "SFR_200": np.zeros(N),
        "L_hat": np.zeros((N, 3)),
        "L_flag": [""] * N,
    }

    # Fill subhalo_id and L data
    for i, gid in enumerate(gids):
        arrays["subhalo_id"][i] = runlist_data.get(gid, -1)
        if gid in L_data:
            ld = L_data[gid]
            arrays["L_hat"][i] = [ld["Lx"], ld["Ly"], ld["Lz"]]
            arrays["L_flag"][i] = ld["flag"]

    # Get halo properties from group catalog
    if verbose:
        print(f"[snap {snap:03d}] Reading halo properties from group catalog...")

    try:
        halo_props = get_halo_properties(simpath, snap, gids)
        arrays["M_200"] = halo_props["M_200"]
        arrays["R_200"] = halo_props["R_200"]
        arrays["M_gas"] = halo_props["M_gas"]
        arrays["M_stars"] = halo_props["M_stars"]
        arrays["SFR_200"] = halo_props["SFR_200"]
        # Update subhalo_id from catalog if available
        for i, sid in enumerate(halo_props["subhalo_id"]):
            if sid >= 0:
                arrays["subhalo_id"][i] = sid
    except Exception as e:
        print(f"[WARN] Could not read halo properties: {e}")

    # Extract COLT outputs
    n_found = 0
    for i, gid in enumerate(gids):
        if gid in gid_to_file:
            try:
                colt_data = extract_colt_output(gid_to_file[gid])
                arrays["L_int"][i] = colt_data["L_int"]
                arrays["Ndot_int"][i] = colt_data["Ndot_int"]
                arrays["f_esc"][i] = colt_data["f_esc"]
                arrays["f_HeI"][i] = colt_data["f_HeI"]
                arrays["f_HeII"][i] = colt_data["f_HeII"]
                arrays["f_abs"][i] = colt_data["f_abs"]
                arrays["l_abs"][i] = colt_data["l_abs"]
                arrays["bin_L_int"][i] = colt_data["bin_L_int"]
                arrays["bin_Ndot_int"][i] = colt_data["bin_Ndot_int"]
                arrays["bin_f_esc"][i] = colt_data["bin_f_esc"]
                n_found += 1
            except Exception as e:
                if verbose:
                    print(f"[WARN] Failed to read gid={gid}: {e}")

    if verbose:
        print(f"[snap {snap:03d}] Extracted data from {n_found}/{len(gids)} halos")

    # Get simulation attributes
    try:
        sim_attrs = get_simulation_attrs(simpath, snap)
    except Exception as e:
        print(f"[WARN] Could not read simulation attributes: {e}")
        sim_attrs = {}

    # Write catalog
    out_path = os.path.join(catalogs_dir, f"ion_{snap:03d}.hdf5")

    with h5py.File(out_path, "w") as f:
        # Write attributes
        for key, val in sim_attrs.items():
            f.attrs[key] = val

        # Write datasets
        # Scalar quantities (dimension N)
        f.create_dataset("gid", data=arrays["gid"])
        f.create_dataset("subhalo_id", data=arrays["subhalo_id"])
        f.create_dataset("L_int", data=arrays["L_int"])
        f["L_int"].attrs["units"] = b"erg/s"
        f["L_int"].attrs["description"] = b"Total luminosity of stars within R_200"

        f.create_dataset("Ndot_int", data=arrays["Ndot_int"])
        f["Ndot_int"].attrs["units"] = b"photons/s"
        f["Ndot_int"].attrs["description"] = b"Total intrinsic photon rate of stars within R_200"

        f.create_dataset("f_esc", data=arrays["f_esc"])
        f["f_esc"].attrs["description"] = b"Halo escape fraction within R_200"

        f.create_dataset("f_HeI", data=arrays["f_HeI"])
        f["f_HeI"].attrs["description"] = b"HeI absorption fraction within R_200"

        f.create_dataset("f_HeII", data=arrays["f_HeII"])
        f["f_HeII"].attrs["description"] = b"HeII absorption fraction within R_200"

        f.create_dataset("f_abs", data=arrays["f_abs"])
        f["f_abs"].attrs["description"] = b"Halo absorption fraction within R_200"

        f.create_dataset("l_abs", data=arrays["l_abs"])
        f["l_abs"].attrs["units"] = b"cm"
        f["l_abs"].attrs["description"] = b"Absorption distance"

        # 3-bin quantities (dimension N x 3)
        f.create_dataset("bin_L_int", data=arrays["bin_L_int"])
        f["bin_L_int"].attrs["units"] = b"erg/s"
        f["bin_L_int"].attrs["description"] = b"Total luminosity in three frequency bins (HI, HeI, HeII)"
        f["bin_L_int"].attrs["bin_edges_eV"] = np.array([13.6, 24.59, 54.42, np.inf])

        f.create_dataset("bin_Ndot_int", data=arrays["bin_Ndot_int"])
        f["bin_Ndot_int"].attrs["units"] = b"photons/s"
        f["bin_Ndot_int"].attrs["description"] = b"Total intrinsic photon rate in three frequency bins"

        f.create_dataset("bin_f_esc", data=arrays["bin_f_esc"])
        f["bin_f_esc"].attrs["description"] = b"Halo escape fraction in three frequency bins"

        # Halo properties
        f.create_dataset("M_200", data=arrays["M_200"])
        f["M_200"].attrs["units"] = b"1e10 Msun/h"
        f["M_200"].attrs["description"] = b"Halo mass within R_200"

        f.create_dataset("R_200", data=arrays["R_200"])
        f["R_200"].attrs["units"] = b"ckpc/h"
        f["R_200"].attrs["description"] = b"Radius at which density reaches 200 times critical density"

        f.create_dataset("M_gas", data=arrays["M_gas"])
        f["M_gas"].attrs["units"] = b"1e10 Msun/h"
        f["M_gas"].attrs["description"] = b"Gas mass within R_200"

        f.create_dataset("M_stars", data=arrays["M_stars"])
        f["M_stars"].attrs["units"] = b"1e10 Msun/h"
        f["M_stars"].attrs["description"] = b"Stellar mass within R_200"

        f.create_dataset("SFR_200", data=arrays["SFR_200"])
        f["SFR_200"].attrs["units"] = b"Msun/yr"
        f["SFR_200"].attrs["description"] = b"Sum of instantaneous star-formation rates within R_200"

        # Angular momentum direction and reliability flag
        f.create_dataset("L_hat", data=arrays["L_hat"])
        f["L_hat"].attrs["description"] = b"Unit angular momentum vector (Lx, Ly, Lz) used for mu_north/camera_north"

        dt = h5py.string_dtype()
        f.create_dataset("L_flag", data=np.array(arrays["L_flag"], dtype=object), dtype=dt)
        f["L_flag"].attrs["description"] = b"Angular momentum reliability flag (ok, stable_plateau, failed, no_jhat, etc.)"

    if verbose:
        print(f"[snap {snap:03d}] Wrote catalog: {out_path}")
        print(f"[snap {snap:03d}] Contains {N} halos, {n_found} with COLT data")


    # cleaning up individual COLT output files
    if cleanup:
        to_delete = glob.glob(os.path.join(output_dir, f"ion_{snap:03d}_g*.hdf5"))
        for fpath in to_delete:
            os.remove(fpath)
        print(f"[snap {snap:03d}] Deleted {len(to_delete)} individual COLT output files")

    return out_path


def main():
    parser = argparse.ArgumentParser(description="Merge COLT outputs into escape fraction catalog")
    parser.add_argument("--snap", type=int, default=None,
                        help="Process single snapshot (default: all)")
    parser.add_argument("--snap-min", type=int, default=SNAP_MIN)
    parser.add_argument("--snap-max", type=int, default=SNAP_MAX)
    parser.add_argument("--simpath", type=str, default=SIMPATH)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--tables-dir", type=str, default=TABLES_DIR)
    parser.add_argument("--catalogs-dir", type=str, default=CATALOGS_DIR)
    parser.add_argument("--cleanup", action="store_true",
                        help="Delete individual COLT output files after successful merge")
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    if args.snap is not None:
        snaps = [args.snap]
    else:
        snaps = range(args.snap_min, args.snap_max + 1)

    for snap in snaps:
        try:
            merge_catalog(
                snap=snap,
                simpath=args.simpath,
                output_dir=args.output_dir,
                tables_dir=args.tables_dir,
                catalogs_dir=args.catalogs_dir,
                cleanup=args.cleanup,
                verbose=args.verbose
            )
        except FileNotFoundError as e:
            print(f"[snap {snap:03d}] SKIP: {e}")
        except Exception as e:
            print(f"[snap {snap:03d}] ERROR: {e}")
            import traceback
            traceback.print_exc()

    print("\n[DONE] Catalog merging complete")


if __name__ == "__main__":
    main()