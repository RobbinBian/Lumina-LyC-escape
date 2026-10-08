import os
import numpy as np
import h5py


# ==============================================================
# 1.  Locate which fof_subhalo_tab chunk a given subhalo belongs to
# ==============================================================

def get_subhalo_index_map(simpath, snap, subhalo_id):
    """
    Read SubhaloLenType / SubhaloOffsetType / SubhaloPos / SubhaloVel
    for a specific subhalo index from fof_subhalo_tab files.

    Parameters
    ----------
    simpath : str
        Base path to the simulation directory (contains /output/)
    snap : int
        Snapshot number (e.g., 116)
    subhalo_id : int
        Global subhalo index across all chunks

    Returns
    -------
    len_type : np.ndarray, shape (6,)
        Number of particles of each type in this subhalo
    off_type : np.ndarray, shape (6,)
        Global starting offset indices for each particle type
    pos : np.ndarray, shape (3,)
        Subhalo position (code units)
    vel : np.ndarray, shape (3,)
        Subhalo velocity (code units)
    """
    group_base = f"{simpath}/output/groups_{snap:03d}"
    group_files = sorted([f for f in os.listdir(group_base)
                          if f.startswith(f"fof_subhalo_tab_{snap:03d}.")])

    # count number of subhaloes per chunk
    sub_counts = []
    for gf in group_files:
        with h5py.File(f"{group_base}/{gf}", "r") as f:
            sub_counts.append(f["Subhalo/SubhaloLenType"].shape[0])
    cumsub = np.cumsum(sub_counts)

    ichunk = np.searchsorted(cumsub, subhalo_id + 1)
    ihalo = subhalo_id if ichunk == 0 else subhalo_id - cumsub[ichunk - 1]
    gfile = f"{group_base}/fof_subhalo_tab_{snap:03d}.{ichunk}.hdf5"

    with h5py.File(gfile, "r") as f:
        len_type = f["Subhalo/SubhaloLenType"][ihalo]
        off_type = f["Subhalo/SubhaloOffsetType"][ihalo]
        pos = f["Subhalo/SubhaloPos"][ihalo]
        vel = f["Subhalo/SubhaloVel"][ihalo]
    return len_type, off_type, pos, vel



# ==============================================================
# 2.  Compute cumulative particle offsets from snapshot headers
# ==============================================================

def get_snap_file_offsets(simpath, snap):
    """
    Construct cumulative particle index offsets across all snapshot chunks.

    Returns
    -------
    files : list[str]
        Snapshot file names
    file_offsets : np.ndarray (nfiles, 6)
        Cumulative particle offsets before each file
    cumulative : np.ndarray (nfiles, 6)
        Total counts up to each file
    """
    snap_base = f"{simpath}/output/snapdir_{snap:03d}"
    files = sorted([f for f in os.listdir(snap_base)
                    if f.startswith(f"snap_{snap:03d}.")])
    nfiles = len(files)
    file_offsets = np.zeros((nfiles, 6), dtype=np.int64)
    cumulative = np.zeros((nfiles, 6), dtype=np.int64)

    running = np.zeros(6, dtype=np.int64)
    for i, fname in enumerate(files):
        with h5py.File(f"{snap_base}/{fname}", "r") as f:
            n_this = f["Header"].attrs["NumPart_ThisFile"].astype(np.int64)
        file_offsets[i] = running
        running += n_this
        cumulative[i] = running
    return files, file_offsets, cumulative



# ==============================================================
# 3.  Map global particle range → local file + index range
# ==============================================================

def map_global_to_local(global_start, length, file_offsets, cumulative):
    """
    Translate a global index range into local per-file index ranges.

    Returns
    -------
    ranges : list of (file_index, local_start, local_end)
    """
    ranges = []
    remain = lengthhubble
    gstart = global_start
    for i in range(len(file_offsets)):
        fstart = file_offsets[i]
        fend = cumulative[i]
        if gstart < fend:
            local_start = gstart - fstart
            available = fend - gstart
            n_here = min(remain, available)
            ranges.append((i, local_start, local_start + n_here))
            remain -= n_here
            gstart += n_here
            if remain <= 0:
                break
    return ranges



# ==============================================================
# 4.  Main utility: locate particle ranges for a subhalo
# ==============================================================

def locate_subhalo_particles(simpath, snap, subhalo_id, ptype=0):
    """
    Determine which snapshot files contain the particles of a given subhalo.

    Returns
    -------
    locations : list of (filename, i_start, i_end)
    """
    len_type, off_type, pos, vel = get_subhalo_index_map(simpath, snap, subhalo_id)
    files, file_offsets, cumulative = get_snap_file_offsets(simpath, snap)

    start, length = off_type[ptype], len_type[ptype]
    if length == 0:
        return []

    ranges = map_global_to_local(start, length,
                                 file_offsets[:, ptype], cumulative[:, ptype])
    return [(files[i], i0, i1) for (i, i0, i1) in ranges]



# ==============================================================
# 5.  Extract actual particle data (positions, velocities, masses)
# ==============================================================

# def read_subhalo_particles(simpath, snap, subhalo_id, ptype=0, verbose=True):
#     """
#     Load the actual particle data for a given subhalo.

#     Returns
#     -------
#     r, v, m : np.ndarray
#         Positions, velocities, and masses
#     """
#     ranges = locate_subhalo_particles(simpath, snap, subhalo_id, ptype)
#     if len(ranges) == 0:
#         if verbose:
#             print(f"[Warning] Subhalo {subhalo_id} has no PartType{ptype} particles.")
#         return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)

#     snap_base = f"{simpath}/output/snapdir_{snap:03d}"
#     rr, vv, mm = [], [], []
#     for fname, i0, i1 in ranges:
#         fpath = f"{snap_base}/{fname}"
#         with h5py.File(fpath, "r") as f:
#             rr.append(f[f"PartType{ptype}/Coordinates"][i0:i1])
#             vv.append(f[f"PartType{ptype}/Velocities"][i0:i1])
#             mm.append(f[f"PartType{ptype}/Masses"][i0:i1])
#     r = np.concatenate(rr)
#     v = np.concatenate(vv)
#     m = np.concatenate(mm)

#     if verbose:
#         print(f"[Info] Loaded {len(r)} particles (type {ptype}) for subhalo {subhalo_id}.")
#     return r, v, m

# def read_subhalo_particles(simpath, snap, subhalo_id, ptype=0, verbose=True):
#     """
#     Load the actual particle data for a given subhalo.
#     Automatically handles IntCoordinates → physical coords.

#     Returns
#     -------
#     r, v, m : np.ndarray
#         Positions, velocities, and masses
#     """
#     ranges = locate_subhalo_particles(simpath, snap, subhalo_id, ptype)
#     if len(ranges) == 0:
#         if verbose:
#             print(f"[Warning] Subhalo {subhalo_id} has no PartType{ptype} particles.")
#         return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)

#     snap_base = f"{simpath}/output/snapdir_{snap:03d}"
#     rr, vv, mm = [], [], []
#     for fname, i0, i1 in ranges:
#         fpath = f"{snap_base}/{fname}"
#         with h5py.File(fpath, "r") as f:
#             # ---- convert IntCoordinates → float coordinates ----
#             coords = f[f"PartType{ptype}/IntCoordinates"][i0:i1].astype(np.float64)
#             box = f["Header"].attrs["BoxSize"]
#             scale = f["Header"].attrs.get("IntToCoordFactor", box / (2**32))
#             coords *= scale

#             rr.append(coords)
#             vv.append(f[f"PartType{ptype}/Velocities"][i0:i1])
#             mm.append(f[f"PartType{ptype}/Masses"][i0:i1])

#     r = np.concatenate(rr)
#     v = np.concatenate(vv)
#     m = np.concatenate(mm)

#     if verbose:
#         print(f"[Info] Loaded {len(r)} particles (type {ptype}) for subhalo {subhalo_id}.")
#     return r, v, m

# def read_subhalo_particles(simpath, snap, subhalo_id, ptype=0, rmax_factor=None, verbose=True):
#     """
#     Load the actual particle data for a given subhalo.
#     Automatically handles IntCoordinates → physical coords.

#     Parameters
#     ----------
#     simpath : str
#         Path to simulation directory (contains output/)
#     snap : int
#         Snapshot number (e.g., 116)
#     subhalo_id : int
#         Global subhalo index
#     ptype : int
#         Particle type (0=gas, 1=DM, 4=stars, 5=BH)
#     rmax_factor : float or None
#         If set (e.g., 2.0), apply a spherical spatial mask
#         with radius = rmax_factor * R_crit200 centered on SubhaloPos.
#     verbose : bool

#     Returns
#     -------
#     r, v, m : np.ndarray
#         Positions, velocities, masses (optionally filtered spatially)
#     """
#     len_type, off_type, pos, vel = get_subhalo_index_map(simpath, snap, subhalo_id)
#     ranges = locate_subhalo_particles(simpath, snap, subhalo_id, ptype)
#     if len(ranges) == 0:
#         if verbose:
#             print(f"[Warning] Subhalo {subhalo_id} has no PartType{ptype} particles.")
#         return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)

#     # If rmax_factor is requested, load R200 from group catalog
#     if rmax_factor is not None:
#         group_base = f"{simpath}/output/groups_{snap:03d}"
#         group_files = sorted([f for f in os.listdir(group_base)
#                               if f.startswith(f"fof_subhalo_tab_{snap:03d}.")])
#         # figure out which chunk this subhalo lives in
#         sub_counts = []
#         for gf in group_files:
#             with h5py.File(f"{group_base}/{gf}", "r") as f:
#                 sub_counts.append(f["Subhalo/SubhaloLenType"].shape[0])
#         cumsub = np.cumsum(sub_counts)
#         ichunk = np.searchsorted(cumsub, subhalo_id + 1)
#         ihalo = subhalo_id if ichunk == 0 else subhalo_id - cumsub[ichunk - 1]
#         gfile = f"{group_base}/fof_subhalo_tab_{snap:03d}.{ichunk}.hdf5"
#         with h5py.File(gfile, "r") as f:
#             if "Group/Group_R_Crit200" in f:
#                 R200 = f["Group/Group_R_Crit200"][f["Subhalo/SubhaloGroupNr"][ihalo]]
#             elif "Subhalo/SubhaloHalfmassRad" in f:
#                 # fallback
#                 R200 = 2.0 * f["Subhalo/SubhaloHalfmassRad"][ihalo]
#             else:
#                 raise KeyError("Cannot find R200 or equivalent radius in group file.")
#         rmax = rmax_factor * R200
#         # halo_center = pos.copy()
#         snap_base = f"{simpath}/output/snapdir_{snap:03d}"
#         with h5py.File(f"{snap_base}/snap_{snap:03d}.0.hdf5", "r") as f:
#             box = f["Header"].attrs["BoxSize"]
#             scale = f["Header"].attrs.get("IntToCoordFactor", box / (2**32))
#             a = f["Header"].attrs["Time"]
#             h = f["Parameters"].attrs["HubbleParam"]
#             halo_center = pos * scale * (a / h)  # convert from int coords → physical kpc
#     else:
#         halo_center = pos
#         rmax = None

#     snap_base = f"{simpath}/output/snapdir_{snap:03d}"
#     rr, vv, mm = [], [], []
#     for fname, i0, i1 in ranges:
#         fpath = f"{snap_base}/{fname}"
#         with h5py.File(fpath, "r") as f:
#             coords = f[f"PartType{ptype}/IntCoordinates"][i0:i1].astype(np.float64)
#             box = f["Header"].attrs["BoxSize"]
#             scale = f["Header"].attrs.get("IntToCoordFactor", box / (2**32))
#             coords *= scale
#             a = f["Header"].attrs["Time"]        # scale factor
#             h = f["Parameters"].attrs["HubbleParam"]
#             coords *= (a / h)                    # convert ckpc/h → physical kpc

#             vel = f[f"PartType{ptype}/Velocities"][i0:i1]
#             mass = f[f"PartType{ptype}/Masses"][i0:i1]

#             if rmax is not None:
#                 # periodic distance from halo center
#                 dr = coords - halo_center
#                 dr -= box * np.round(dr / box)  # apply periodic wrap
#                 dist = np.linalg.norm(dr, axis=1)
#                 mask = dist <= rmax
#                 coords, vel, mass = coords[mask], vel[mask], mass[mask]

#             rr.append(coords)
#             vv.append(vel)
#             mm.append(mass)

#     if len(rr) == 0:
#         return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)

#     r = np.concatenate(rr)
#     v = np.concatenate(vv)
#     m = np.concatenate(mm)

#     if verbose:
#         if rmax is not None:
#             print(f"[Info] Loaded {len(r)} PartType{ptype} particles within {rmax_factor}×R200.")
#         else:
#             print(f"[Info] Loaded {len(r)} PartType{ptype} particles (full subhalo).")
#     return r, v, m

# def read_subhalo_particles(simpath, snap, subhalo_id, ptype=0, rmax_factor=None, verbose=True):
#     """
#     Load the actual particle data for a given subhalo (physical-kpc coordinates).
#     Works for all particle types.
#     """
#     len_type, off_type, pos, vel = get_subhalo_index_map(simpath, snap, subhalo_id)
#     ranges = locate_subhalo_particles(simpath, snap, subhalo_id, ptype)
#     if len(ranges) == 0:
#         if verbose:
#             print(f"[Warning] Subhalo {subhalo_id} has no PartType{ptype} particles.")
#         return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)

#     # --- cosmology & scaling factors (从第一个 snapshot 文件中取) ---
#     snap_base = f"{simpath}/output/snapdir_{snap:03d}"
#     with h5py.File(f"{snap_base}/{ranges[0][0]}", "r") as f:
#         box_comov = f["Header"].attrs["BoxSize"]
#         a = f["Header"].attrs["Time"]
#         h = f["Parameters"].attrs["HubbleParam"]
#         scale = f["Header"].attrs.get("IntToCoordFactor", box_comov / (2**32))

#     # convert to physical
#     box_phys = box_comov * (a / h)
#     # halo_center = pos * scale * (a / h)  # ckpc/h → physical kpc
#     halo_center = pos * (a / h)    # SubhaloPos is in ckpc/h

#     # --- load R200 if needed ---
#     if rmax_factor is not None:
#         group_base = f"{simpath}/output/groups_{snap:03d}"
#         group_files = sorted([f for f in os.listdir(group_base)
#                               if f.startswith(f"fof_subhalo_tab_{snap:03d}.")])
#         sub_counts = []
#         for gf in group_files:
#             with h5py.File(f"{group_base}/{gf}", "r") as f:
#                 sub_counts.append(f["Subhalo/SubhaloLenType"].shape[0])
#         cumsub = np.cumsum(sub_counts)
#         ichunk = np.searchsorted(cumsub, subhalo_id + 1)
#         ihalo = subhalo_id if ichunk == 0 else subhalo_id - cumsub[ichunk - 1]
#         gfile = f"{group_base}/fof_subhalo_tab_{snap:03d}.{ichunk}.hdf5"
#         with h5py.File(gfile, "r") as f:
#             gid = f["Subhalo/SubhaloGroupNr"][ihalo]
#             R200 = f["Group/Group_R_Crit200"][gid]  # already in kpc (physical)
#         rmax = rmax_factor * R200
#     else:
#         rmax = None

#     rr, vv, mm = [], [], []
#     for fname, i0, i1 in ranges:
#         fpath = f"{snap_base}/{fname}"
#         with h5py.File(fpath, "r") as f:
#             coords = f[f"PartType{ptype}/IntCoordinates"][i0:i1].astype(np.float64)
#             coords *= scale * (a / h)  # physical kpc
#             vel = f[f"PartType{ptype}/Velocities"][i0:i1]
#             mass = f[f"PartType{ptype}/Masses"][i0:i1]

#             if rmax is not None:
#                 dr = coords - halo_center
#                 dr -= box_phys * np.round(dr / box_phys)  # periodic wrap, same unit
#                 dist = np.linalg.norm(dr, axis=1)
#                 mask = dist <= rmax
#                 coords, vel, mass = coords[mask], vel[mask], mass[mask]

#             rr.append(coords)
#             vv.append(vel)
#             mm.append(mass)

#     if not rr:
#         print(f"[Warning] Subhalo {subhalo_id}: no surviving particles after spatial mask.")
#         return np.zeros((0,3)), np.zeros((0,3)), np.zeros(0)

#     r = np.concatenate(rr)
#     v = np.concatenate(vv)
#     m = np.concatenate(mm)

#     if verbose:
#         print(f"[Info] a={a:.5f}, h={h:.3f}, box_phys={box_phys:.2f} kpc, R200={rmax_factor if rmax_factor else 'N/A'}×")
#         if rmax is not None:
#             print(f"[Info] R200={R200:.3f} kpc, halo_center(norm)={np.linalg.norm(halo_center):.3f}")
#             print(f"[Info] Loaded {len(r)} PartType{ptype} particles within {rmax_factor}×R200.")
#         else:
#             print(f"[Info] Loaded {len(r)} PartType{ptype} particles (full subhalo).")

#     return r, v, m

def get_group_index_map(simpath, snap, group_id):
    """
    Read GroupLenType / GroupOffsetType / GroupPos / GroupVel
    for a specific FOF group index from fof_subhalo_tab files.
    """
    group_base = f"{simpath}/output/groups_{snap:03d}"
    group_files = sorted([f for f in os.listdir(group_base)
                          if f.startswith(f"fof_subhalo_tab_{snap:03d}.")])

    # count number of groups per chunk
    grp_counts = []
    for gf in group_files:
        with h5py.File(f"{group_base}/{gf}", "r") as f:
            grp_counts.append(f["Group/GroupLenType"].shape[0])
    cumgrp = np.cumsum(grp_counts)

    ichunk = np.searchsorted(cumgrp, group_id + 1)
    igroup = group_id if ichunk == 0 else group_id - cumgrp[ichunk - 1]
    gfile = f"{group_base}/fof_subhalo_tab_{snap:03d}.{ichunk}.hdf5"

    with h5py.File(gfile, "r") as f:
        len_type = f["Group/GroupLenType"][igroup]
        off_type = f["Group/GroupOffsetType"][igroup]
        pos = f["Group/GroupPos"][igroup]
        vel = f["Group/GroupVel"][igroup]
    return len_type, off_type, pos, vel


def read_structure_particles(simpath, snap, index_id, ptype=0, rmax_factor=None,
                             mode="subhalo", verbose=True):
    """
    Load particles for either a FOF group or subhalo, with proper offsets and units.
    """
    # --- identify target ---
    if mode == "subhalo":
        len_type, off_type, pos, vel = get_subhalo_index_map(simpath, snap, index_id)
    elif mode == "halo":
        len_type, off_type, pos, vel = get_group_index_map(simpath, snap, index_id)
    else:
        raise ValueError("mode must be 'subhalo' or 'halo'")

    # --- build correct file mapping ---
    files, file_offsets, cumulative = get_snap_file_offsets(simpath, snap)
    start, length = off_type[ptype], len_type[ptype]
    if length == 0:
        print(f"[Warning] No PartType{ptype} particles found for {mode} {index_id}")
        return np.zeros((0,3)), np.zeros((0,3)), np.zeros(0)

    # Compute global→local ranges manually (because group vs subhalo differ)
    ranges = []
    remain = length
    gstart = start
    for i in range(len(file_offsets)):
        fstart = file_offsets[i, ptype]
        fend = cumulative[i, ptype]
        if gstart < fend:
            local_start = gstart - fstart
            available = fend - gstart
            n_here = min(remain, available)
            ranges.append((files[i], local_start, local_start + n_here))
            remain -= n_here
            gstart += n_here
            if remain <= 0:
                break

    # --- read cosmology info ---
    snap_base = f"{simpath}/output/snapdir_{snap:03d}"
    with h5py.File(f"{snap_base}/{ranges[0][0]}", "r") as f:
        box = f["Header"].attrs["BoxSize"]
        a   = f["Header"].attrs["Time"]
        h   = f["Parameters"].attrs["HubbleParam"]
        scale = f["Header"].attrs.get("IntToCoordFactor", box / (2**32))

    box_phys = box * (a / h)
    halo_center = (pos % box) * (a / h)  # wrap to [0, box)

    # --- determine R200 (physical) ---
    R200_phys = None
    if rmax_factor is not None:
        group_base = f"{simpath}/output/groups_{snap:03d}"
        group_files = sorted([f for f in os.listdir(group_base)
                              if f.startswith(f"fof_subhalo_tab_{snap:03d}.")])
        counts = []
        for gf in group_files:
            with h5py.File(f"{group_base}/{gf}", "r") as f:
                counts.append(f["Subhalo/SubhaloLenType"].shape[0])
        cum = np.cumsum(counts)
        ichunk = np.searchsorted(cum, index_id + 1)
        ihalo  = index_id if ichunk == 0 else index_id - cum[ichunk-1]
        gfile  = f"{group_base}/fof_subhalo_tab_{snap:03d}.{ichunk}.hdf5"
        with h5py.File(gfile, "r") as f:
            if mode == "subhalo":
                gid = f["Subhalo/SubhaloGroupNr"][ihalo]
                R200_phys = f["Group/Group_R_Crit200"][gid] / h
            else:
                R200_phys = f["Group/Group_R_Crit200"][ihalo] / h
        rmax = rmax_factor * R200_phys
    else:
        rmax = None

    # --- load particle data ---
    def minimal_image(dr, box):
        return dr - box * np.round(dr / box)

    rr, vv, mm = [], [], []
    for fname, i0, i1 in ranges:
        with h5py.File(f"{snap_base}/{fname}", "r") as f:
            coords = f[f"PartType{ptype}/IntCoordinates"][i0:i1].astype(np.float64)
            coords *= scale * (a / h)
            vel = f[f"PartType{ptype}/Velocities"][i0:i1]
            mass = f[f"PartType{ptype}/Masses"][i0:i1]
            if rmax is not None:
                dr = minimal_image(coords - halo_center, box_phys)
                dist = np.linalg.norm(dr, axis=1)
                mask = dist <= rmax
                coords, vel, mass = coords[mask], vel[mask], mass[mask]
            rr.append(coords); vv.append(vel); mm.append(mass)

    if not rr:
        print(f"[Warning] No surviving particles after mask for {mode} {index_id}")
        return np.zeros((0,3)), np.zeros((0,3)), np.zeros(0)

    r = np.concatenate(rr)
    v = np.concatenate(vv)
    m = np.concatenate(mm)

    if verbose:
        tag = "halo" if mode == "halo" else "Subhalo"
        print(f"a={a:.5f}, h={h:.3f}, box_phys={box_phys:.1f} kpc")
        print(f"halo_center={halo_center}, |center|={np.linalg.norm(halo_center):.2f} kpc")
        if rmax is not None:
            print(f"R200={R200_phys:.2f} kpc (physical)")
            print(f"Loaded {len(r)} PartType{ptype} within {rmax_factor}×R200 in {tag} {index_id}")
        else:
            print(f"Loaded {len(r)} {tag} {index_id} PartType{ptype} in {tag} {index_id} (full)")

    return r, v, m


# ==============================================================
# 6.  Example helper: print summary info for a subhalo
# ==============================================================

def print_subhalo_summary(simpath, snap, subhalo_id):
    """
    Print basic info about a subhalo (mass, radius, etc.)
    """
    len_type, off_type, pos, vel = get_subhalo_index_map(simpath, snap, subhalo_id)
    print(f"Subhalo {subhalo_id}:")
    print(f"  Position (code units): {pos}")
    print(f"  Velocity (code units): {vel}")
    print(f"  Particle counts: {len_type}")
    print(f"  Offsets: {off_type}")
    print(f"  Total particles: {np.sum(len_type)}")
    print("  Types: 0=gas, 1=DM, 4=stars, 5=BH\n")


# ==============================================================
# CLI test usage
# ==============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Locate or extract subhalo particles without offset files.")
    parser.add_argument("simpath", help="Base simulation directory (contains output/)")
    parser.add_argument("snap", type=int, help="Snapshot number, e.g. 116")
    parser.add_argument("subhalo", type=int, help="Subhalo index (global)")
    parser.add_argument("--ptype", type=int, default=0, help="Particle type (0=gas, 1=DM, 4=stars, 5=BH)")
    parser.add_argument("--extract", action="store_true", help="Actually load particle data")
    args = parser.parse_args()

    if args.extract:
        r, v, m = read_subhalo_particles(args.simpath, args.snap, args.subhalo, args.ptype)
        print(f"Extracted arrays: r={r.shape}, v={v.shape}, m={m.shape}")
    else:
        print_subhalo_summary(args.simpath, args.snap, args.subhalo)