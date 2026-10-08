import os
import h5py
import numpy as np
from functools import lru_cache
import thesan_python as ts
from . import ini_anygalaxy as inia

# -------------------------
# constants for conversions
# -------------------------
MSUN_IN_G = 1.98847e33
KPC_IN_CM = 3.085677581e21

def _group_file(basePath, snap):
    # 你的 THESAN 单文件 layout（按你给的目录）
    cand1 = f"{basePath}/fof_subhalo_tab_{snap:03d}.hdf5"
    if os.path.isfile(cand1): return cand1
    raise FileNotFoundError(cand1)

def _snap_file(basePath, snap):
    cand1 = f"{basePath}/snap_{snap:03d}.hdf5"
    if os.path.isfile(cand1): return cand1
    raise FileNotFoundError(cand1)

@lru_cache(maxsize=64)
def _read_a_h_box_intscale(basePath, snap):
    """ Read snapshot scalars + MassTable. Cached per (basePath, snap). """
    fpath = _snap_file(basePath, snap)
    with h5py.File(fpath, "r") as f:
        box_comov  = float(f["Header"].attrs["BoxSize"])          # ckpc/h
        a          = float(f["Header"].attrs["Time"])
        h          = float(f["Parameters"].attrs["HubbleParam"])
        int_scale  = float(f["Header"].attrs.get("IntToCoordFactor", box_comov / (2**32)))
        mass_table = tuple(float(x) for x in f["Header"].attrs["MassTable"])
    return a, h, box_comov, int_scale, mass_table

def _to_cgs(arr, dset, *, a, h):
    """
    Generic AREPO attrs conversion:
      cgs = arr * to_cgs * a**a_scaling * h**h_scaling
    Also supports CGSConversionFactor as fallback.
    """
    arr = np.asarray(arr, dtype=np.float64)

    if "to_cgs" in dset.attrs:
        conv = float(dset.attrs["to_cgs"])
    elif "CGSConversionFactor" in dset.attrs:
        conv = float(dset.attrs["CGSConversionFactor"])
    else:
        raise KeyError("Dataset missing 'to_cgs'/'CGSConversionFactor' attrs.")

    a_scal = float(dset.attrs.get("a_scaling", 0.0))
    h_scal = float(dset.attrs.get("h_scaling", 0.0))
    return arr * conv * (float(a) ** a_scal) * (float(h) ** h_scal)

def _coords_phys_kpc(ptgrp, slc, *, a_over_h, int_scale):
    # prefer IntCoordinates
    if "IntCoordinates" in ptgrp:
        # IntCoordinates -> (IntToCoordFactor) gives same unit as Header.BoxSize (ckpc/h)
        coords_comov = ptgrp["IntCoordinates"][slc].astype(np.float64) * float(int_scale)  # ckpc/h
    else:
        coords_comov = ptgrp["Coordinates"][slc].astype(np.float64)                        # ckpc/h
    return coords_comov * float(a_over_h)  # physical kpc

def _vel_pec_kms(ptgrp, slc, *, a):
    # THESAN: particle Velocities -> peculiar by multiplying sqrt(a)
    return ptgrp["Velocities"][slc].astype(np.float64) * np.sqrt(float(a))

def _vbulk_pec_kms(obj_info, *, a, issubhalo):
    # THESAN: GroupVel is km/s/a -> peculiar by dividing a ; SubhaloVel already peculiar
    if issubhalo:
        return np.asarray(obj_info["SubhaloVel"], dtype=np.float64)
    else:
        return np.asarray(obj_info["GroupVel"], dtype=np.float64) / float(a)

def _mass_msun(ptgrp, slc, *, a, h, fallback_1e10_over_h=True, header_mass_table=None, ptype=None):
    """
    Return particle masses in Msun.
    Priority:
      1) Masses dataset with attrs -> convert to cgs -> Msun
      2) If no attrs (or you prefer): fallback to 1e10/h
      3) If Masses absent: use Header.MassTable (constant per particle) if provided
    """
    if "Masses" in ptgrp:
        m = ptgrp["Masses"][slc]
        dset = ptgrp["Masses"]
        # try attrs path
        try:
            m_cgs = _to_cgs(m, dset, a=a, h=h)          # grams
            return m_cgs / MSUN_IN_G
        except Exception:
            if fallback_1e10_over_h:
                return np.asarray(m, dtype=np.float64) * (1.0e10 / float(h))
            raise
    # no Masses: use MassTable constant
    if header_mass_table is None or ptype is None:
        return None
    mconst = float(header_mass_table[int(ptype)])
    if mconst <= 0:
        return np.zeros(int(slc.stop - slc.start), dtype=np.float64)
    # TNG/Illustris-style MassTable is in 1e10 Msun/h (common); keep same fallback rule
    return np.full(int(slc.stop - slc.start), mconst * (1.0e10 / float(h)), dtype=np.float64)

def _rho_msun_kpc3(ptgrp, slc, *, a, h, lunith_kpc):
    """
    Density -> Msun/kpc^3.
    If attrs exist: convert to cgs (g/cm^3) then to Msun/kpc^3.
    Else fallback: treat as (mass_unit)/(length_unit^3) with your lunith.
    """
    if "Density" not in ptgrp:
        return None
    rho = ptgrp["Density"][slc]
    dset = ptgrp["Density"]

    try:
        rho_cgs = _to_cgs(rho, dset, a=a, h=h)  # g/cm^3
        # g/cm^3 -> Msun/kpc^3
        return rho_cgs / MSUN_IN_G * (KPC_IN_CM ** 3)
    except Exception:
        # fallback: if you have reliable Munith & lunith, you can do Munith/lunith^3
        # but here we only have lunith (kpc). If needed, re-enable with Munith.
        return None
    
def newTS(obj_id, snapshot=127,
          fields=('Coordinates', 'Velocities', 'Masses', 'ParticleIDs'),
          basePath='',
          boundary_correct=True,
          use_metals=True,
          issubhalo=True):

    a, h, box_comov, int_scale, _mass_table_tuple = _read_a_h_box_intscale(basePath, snapshot)
    a_over_h     = a / h
    box_phys_kpc = box_comov * a_over_h
    mass_table   = np.asarray(_mass_table_tuple)

    # ---- load object info (center + bulk velocity) ----
    # Read only the 2 needed fields directly instead of loadSingle (which reads all 50+ fields).
    _gcpath = ts.groupcat.gcPath(basePath, snapshot)
    if issubhalo:
        with h5py.File(_gcpath, "r") as _f:
            center_phys = np.asarray(_f["Subhalo/SubhaloPos"][obj_id], dtype=np.float64) * a_over_h
            vbulk       = np.asarray(_f["Subhalo/SubhaloVel"][obj_id], dtype=np.float64)
            # SubhaloVel is already peculiar km/s
    else:
        with h5py.File(_gcpath, "r") as _f:
            center_phys = np.asarray(_f["Group/GroupPos"][obj_id], dtype=np.float64) * a_over_h
            vbulk       = np.asarray(_f["Group/GroupVel"][obj_id], dtype=np.float64) / float(a)
            # GroupVel is km/s/a → divide by a to get peculiar km/s

    # ---------------- stars ----------------
    s_fields = list(fields) + ['GFM_StellarFormationTime']
    if use_metals:
        s_fields += ['GFM_Metallicity']

    halo_s = (ts.snapshot.loadSubhalo(basePath, snapshot, obj_id, 'stars', fields=s_fields)
              if issubhalo else
              ts.snapshot.loadHalo(basePath, snapshot, obj_id, 'stars', fields=s_fields))

    if "Coordinates" not in halo_s:
        raise KeyError("stars missing Coordinates")

    pos_s = np.asarray(halo_s["Coordinates"], dtype=np.float64)   # physical kpc, already converted in loadSubset
    vel_s = np.asarray(halo_s["Velocities"], dtype=np.float64) * np.sqrt(a) - vbulk[None, :]

    mass_s = np.asarray(halo_s.get("Masses", np.zeros(pos_s.shape[0])), dtype=np.float64) * (1.0e10 / h)
    particle_IDs = np.asarray(halo_s["ParticleIDs"])
    tform = np.asarray(halo_s["GFM_StellarFormationTime"], dtype=np.float64)
    metals_s = (np.asarray(halo_s["GFM_Metallicity"], dtype=np.float64)
                if use_metals and ("GFM_Metallicity" in halo_s) else np.array([np.nan]))

    # ---------------- gas ----------------
    g_fields = list(fields) + ['Density', 'StarFormationRate']
    if use_metals:
        g_fields += ['GFM_Metallicity']

    halo_g = (ts.snapshot.loadSubhalo(basePath, snapshot, obj_id, 'gas', fields=g_fields)
              if issubhalo else
              ts.snapshot.loadHalo(basePath, snapshot, obj_id, 'gas', fields=g_fields))

    if "Coordinates" not in halo_g:
        raise KeyError("gas missing Coordinates")

    pos_g = np.asarray(halo_g["Coordinates"], dtype=np.float64)
    vel_g = np.asarray(halo_g["Velocities"], dtype=np.float64) * np.sqrt(a) - vbulk[None, :]

    mass_g = np.asarray(halo_g.get("Masses", np.zeros(pos_g.shape[0])), dtype=np.float64) * (1.0e10 / h)
    
    sfr_g = np.asarray(halo_g.get("StarFormationRate", np.zeros(pos_g.shape[0])), dtype=np.float64)

    rho_g = None
    if "Density" in halo_g and ("Masses" in halo_g):
        Munith = 1.0e10 / h
        lunith = a_over_h
        rho_g = np.asarray(halo_g["Density"], dtype=np.float64) * Munith / (lunith**3)

    metals_g = (np.asarray(halo_g["GFM_Metallicity"], dtype=np.float64)
                if use_metals and ("GFM_Metallicity" in halo_g) else np.array([np.nan]))

    # ---------------- dm ----------------
    mfields = [f for f in fields if f != "Masses"]

    halo_dm = (ts.snapshot.loadSubhalo(basePath, snapshot, obj_id, 'dm', fields=mfields)
               if issubhalo else
               ts.snapshot.loadHalo(basePath, snapshot, obj_id, 'dm', fields=mfields))

    if "Coordinates" not in halo_dm:
        raise KeyError("dm missing Coordinates")

    pos_dm = np.asarray(halo_dm["Coordinates"], dtype=np.float64)
    vel_dm = np.asarray(halo_dm["Velocities"], dtype=np.float64) * np.sqrt(a) - vbulk[None, :]

    mt = float(mass_table[1])
    Mdm = (mt * (1.0e10 / h)) if (mt > 0) else 1.9268e7  # Msun (你的 median)
    mass_dm = np.full(pos_dm.shape[0], Mdm, dtype=np.float64)

    softr = 1.2  # kpc

    newTS = inia.inip(
        pos_s.T, vel_s.T, mass_s,
        smoothlength=softr,
        particleid=particle_IDs,
        tform=tform,
        pos_dm=pos_dm.T, vel_dm=vel_dm.T, mass_dm=mass_dm, sfr_g=sfr_g,
        pos_g=pos_g.T, vel_g=vel_g.T, rho_g=rho_g, mass_g=mass_g,
        metals_s=metals_s, metals_g=metals_g,
        boundary_correct=boundary_correct,
        cent_pos=center_phys, boxsize=box_phys_kpc,
        use_metals=use_metals
    )

    return newTS