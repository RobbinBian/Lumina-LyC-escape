import os, glob
import numpy as np
import h5py

# ---- constants ----
Msun = 1.988435e33
pc = 3.085677581467192e18
kpc = 1e3 * pc
HYDROGEN_MASSFRAC = 0.76
HE_ABUND = (1./HYDROGEN_MASSFRAC - 1.) / 4.
HUBBLE = 3.2407789e-18
SEC_PER_GIGAYEAR = 3.15576e16
_TWO32 = 4294967296.0  # 2**32

# ---------- small utilities ----------
def minimal_image(dx, L):
    """Periodic wrap to [-L/2, L/2)."""
    return dx - L * np.round(dx / L)

def get_time_difference_in_Gyr(a0, a1, Omega0, h100):
    """Cosmic time difference between scale factors a0->a1 (flat ΛCDM)."""
    OmegaLambda = 1. - Omega0
    factor1 = 2. / (3. * np.sqrt(OmegaLambda))
    term1 = np.sqrt(OmegaLambda / Omega0) * a0**1.5
    term2 = np.sqrt(1. + OmegaLambda / Omega0 * a0**3)
    t0 = factor1 * np.log(term1 + term2)
    term1 = np.sqrt(OmegaLambda / Omega0) * a1**1.5
    term2 = np.sqrt(1. + OmegaLambda / Omega0 * a1**3)
    t1 = factor1 * np.log(term1 + term2)
    return (t1 - t0) / (HUBBLE * h100 * SEC_PER_GIGAYEAR)

def _list_snap_parts(base, snap):
    d = os.path.join(base, f"snapdir_{snap:03d}")
    pats = sorted(glob.glob(os.path.join(d, f"snap_{snap:03d}.*.hdf5")))
    if not pats:
        alt = os.path.join(d, f"snap_{snap:03d}.hdf5")
        if os.path.isfile(alt): pats = [alt]
    if not pats:
        raise FileNotFoundError(f"No snapshot parts found in {d}")
    return pats

def _list_group_parts(base, snap):
    d = os.path.join(base, f"groups_{snap:03d}")
    pats = sorted(glob.glob(os.path.join(d, f"fof_subhalo_tab_{snap:03d}.*.hdf5")))
    if not pats:
        alt = os.path.join(d, f"fof_subhalo_tab_{snap:03d}.hdf5")
        if os.path.isfile(alt): pats = [alt]
    if not pats:
        raise FileNotFoundError(f"No groups parts found in {d}")
    return pats

def _read_header_and_units(first_snap_file):
    with h5py.File(first_snap_file, "r") as f:
        H = f["Header"].attrs
        P = f["Parameters"].attrs
        a   = float(H["Time"])
        z   = float(H["Redshift"])
        Lbox= float(H["BoxSize"])
        h100= float(P["HubbleParam"])
        Om0 = float(P["Omega0"])
        OmB = float(P["OmegaBaryon"])
        L_cgs = float(P["UnitLength_in_cm"])
        M_cgs = float(P["UnitMass_in_g"])
        V_cgs = float(P["UnitVelocity_in_cm_per_s"])
    # comoving code-units -> physical cgs (AREPO conventions)
    length_to_cgs = a * L_cgs / h100
    mass_to_cgs   = M_cgs / h100
    mass_to_Msun  = mass_to_cgs / Msun
    vel_to_cgs    = np.sqrt(a) * V_cgs
    rho_to_cgs    = mass_to_cgs / (length_to_cgs**3)
    e_int_to_cgs  = V_cgs**2
    return dict(a=a, z=z, Lbox=Lbox, h100=h100, Om0=Om0, OmB=OmB,
                length_to_cgs=length_to_cgs, mass_to_cgs=mass_to_cgs,
                mass_to_Msun=mass_to_Msun, vel_to_cgs=vel_to_cgs,
                rho_to_cgs=rho_to_cgs, e_int_to_cgs=e_int_to_cgs)

def _read_grouppos_r200(group_parts, group_index):
    # Try first block; if not there, scan all blocks (robust).
    with h5py.File(group_parts[0], "r") as g:
        for base in ("Group", "/Group", "Groups", "/Groups"):
            if base in g:
                G = g[base]
                if "GroupPos" in G and "Group_R_Crit200" in G:
                    pos = G["GroupPos"][:]
                    rad = G["Group_R_Crit200"][:]
                    if pos.ndim == 2 and group_index < pos.shape[0]:
                        return pos[group_index].astype(np.float64), float(rad[group_index])
    total_seen = 0
    for path in group_parts:
        with h5py.File(path, "r") as g:
            for base in ("Group", "/Group", "Groups", "/Groups"):
                if base in g:
                    G = g[base]
                    if "GroupPos" in G and "Group_R_Crit200" in G:
                        nloc = G["GroupPos"].shape[0]
                        if group_index < total_seen + nloc:
                            j = group_index - total_seen
                            return G["GroupPos"][j].astype(np.float64), float(G["Group_R_Crit200"][j])
                        total_seen += nloc
    raise RuntimeError("Could not find GroupPos / Group_R_Crit200 for the requested group index")

def _get_positions_codeunits(block, Lbox):
    if "IntCoordinates" in block:
        return block["IntCoordinates"][:].astype(np.float64) * (Lbox / _TWO32)
    return block["Coordinates"][:].astype(np.float64)

def _append(dst_list, arr):
    if arr is not None:
        dst_list.append(arr)

def _cat(lst, axis=0):
    return np.concatenate(lst, axis=axis) if lst else np.empty((0,), dtype=np.float64)

# ---------- public API ----------
def arepo_to_colt_from_snap(base, snap, group, out_ic_path=None, include_metals=True, verbose=True):
    """
    Read THESAN snapshot+groups directly from base dir,
    spatially mask gas+stars within r < 2*R200 around GroupPos (periodic, minimal image),
    convert to physical CGS, and write COLT IC with r_box = 2*R200 (physical cm).

    Returns: out_ic_path (str)
    """
    # 1) list files & units
    snap_parts  = _list_snap_parts(base, snap)
    group_parts = _list_group_parts(base, snap)
    U = _read_header_and_units(snap_parts[0])
    a, z, Lbox = U["a"], U["z"], U["Lbox"]
    h100, Om0, OmB = U["h100"], U["Om0"], U["OmB"]
    length_to_cgs = U["length_to_cgs"]; mass_to_cgs = U["mass_to_cgs"]
    mass_to_Msun  = U["mass_to_Msun"];  vel_to_cgs  = U["vel_to_cgs"]
    rho_to_cgs    = U["rho_to_cgs"];    e_int_to_cgs= U["e_int_to_cgs"]

    # 2) halo center & radius
    GroupPos_code, R200_code = _read_grouppos_r200(group_parts, group)
    Rcut_code = 2.0 * R200_code

    # 3) stream through snapshot parts
    gas_r, gas_v = [], []
    gas_eint, gas_rho = [], []
    gas_id, gas_mass = [], []
    gas_Z, gas_D = [], []
    gas_metals = {}
    gas_xHI, gas_xH2, gas_xHeI, gas_xHeII, gas_xe, gas_SFR = [], [], [], [], [], []

    star_r, star_v = [], []
    star_Z, star_Minit, star_age, star_id = [], [], [], []

    for spath in snap_parts:
        with h5py.File(spath, "r") as f:
            # --- gas ---
            if "PartType0" in f:
                g = f["PartType0"]
                r_code = _get_positions_codeunits(g, Lbox)
                dx = minimal_image(r_code - GroupPos_code[None, :], Lbox)
                r2 = np.sum(dx*dx, axis=1)
                mask = (r2 < Rcut_code**2)

                if mask.any():
                    _append(gas_r, length_to_cgs * dx[mask, :])
                    _append(gas_v, vel_to_cgs * g["Velocities"][:][mask, :].astype(np.float64))

                    if "InternalEnergy" in g: _append(gas_eint, e_int_to_cgs * g["InternalEnergy"][:][mask].astype(np.float64))
                    if "Density"        in g: _append(gas_rho,  rho_to_cgs  * g["Density"][:][mask].astype(np.float64))
                    if "Masses"         in g: _append(gas_mass, mass_to_cgs * g["Masses"][:][mask].astype(np.float64))
                    if "ParticleIDs"    in g: _append(gas_id,   g["ParticleIDs"][:][mask])

                    if include_metals and "GFM_Metals" in g:
                        metals = g["GFM_Metals"][:][mask, :].astype(np.float64)
                        for i, name in enumerate(["X","Y","Z_C","Z_N","Z_O","Z_Ne","Z_Mg","Z_Si","Z_Fe"]):
                            gas_metals.setdefault(name, []).append(metals[:, i])
                        Zsun_Si = 0.000665509; Zsun_S = 0.00030953
                        gas_metals.setdefault("Z_S", []).append(metals[:,7] * Zsun_S / Zsun_Si)

                    if "GFM_Metallicity"    in g:
                        Z = g["GFM_Metallicity"][:][mask].astype(np.float64); Z[Z<0]=0
                        _append(gas_Z, Z)
                    if "GFM_DustMetallicity" in g:
                        _append(gas_D, g["GFM_DustMetallicity"][:][mask].astype(np.float64))

                    if "H2_Fraction"  in g: _append(gas_xH2,  g["H2_Fraction"][:][mask].astype(np.float64))
                    if "HI_Fraction"  in g:
                        if "H2_Fraction" in g:
                            _append(gas_xHI, (g["HI_Fraction"][:][mask] + 2.*g["H2_Fraction"][:][mask]).astype(np.float64))
                        else:
                            _append(gas_xHI, g["HI_Fraction"][:][mask].astype(np.float64))
                    if "HeI_Fraction" in g: _append(gas_xHeI,  g["HeI_Fraction"][:][mask].astype(np.float64) / HE_ABUND)
                    if "HeII_Fraction"in g: _append(gas_xHeII, g["HeII_Fraction"][:][mask].astype(np.float64) / HE_ABUND)
                    if "ElectronAbundance" in g: _append(gas_xe, g["ElectronAbundance"][:][mask].astype(np.float64))
                    if "StarFormationRate"  in g: _append(gas_SFR, g["StarFormationRate"][:][mask].astype(np.float64))

            # --- stars ---
            if "PartType4" in f:
                s = f["PartType4"]
                rstar_code = _get_positions_codeunits(s, Lbox)
                dxs = minimal_image(rstar_code - GroupPos_code[None, :], Lbox)
                r2s = np.sum(dxs*dxs, axis=1)
                a_form = s["GFM_StellarFormationTime"][:] if "GFM_StellarFormationTime" in s else None
                mask_s = (r2s < Rcut_code**2)
                if a_form is not None:
                    mask_s = mask_s & (a_form > 0.)

                if mask_s.any():
                    _append(star_r, length_to_cgs * dxs[mask_s, :])
                    _append(star_v, vel_to_cgs * s["Velocities"][:][mask_s, :].astype(np.float64))
                    if "GFM_Metallicity" in s: _append(star_Z,     s["GFM_Metallicity"][:][mask_s].astype(np.float64))
                    if "GFM_InitialMass" in s: _append(star_Minit, mass_to_Msun * s["GFM_InitialMass"][:][mask_s].astype(np.float64))
                    if a_form is not None:     _append(star_age,   get_time_difference_in_Gyr(a_form[mask_s].astype(np.float64), a, Om0, h100))
                    if "ParticleIDs" in s:     _append(star_id,    s["ParticleIDs"][:][mask_s])

    # 4) concat
    def _merge_metals(md):
        return {k: _cat(v) for k, v in md.items()}
    r      = _cat(gas_r, axis=0);   v      = _cat(gas_v, axis=0)
    e_int  = _cat(gas_eint);        rho    = _cat(gas_rho)
    ids    = _cat(gas_id);          m_gas  = _cat(gas_mass)
    Zgas   = _cat(gas_Z);           Dgas   = _cat(gas_D)
    xHI    = _cat(gas_xHI);         xH2    = _cat(gas_xH2)
    xHeI   = _cat(gas_xHeI);        xHeII  = _cat(gas_xHeII)
    xe     = _cat(gas_xe);          SFR    = _cat(gas_SFR)
    metals = _merge_metals(gas_metals)

    r_star = _cat(star_r, axis=0);  v_star = _cat(star_v, axis=0)
    Z_star = _cat(star_Z);          Minit  = _cat(star_Minit)
    age    = _cat(star_age);        id_star= _cat(star_id)

    n_cells = np.int32(r.shape[0]); n_stars = np.int32(r_star.shape[0])

    # 5) write IC
    if out_ic_path is None:
        ic_dir = os.path.join(base, "colt", "ics")
        os.makedirs(ic_dir, exist_ok=True)
        out_ic_path = os.path.join(ic_dir, f"colt_{snap:03d}_g{group}.hdf5")
    if os.path.isfile(out_ic_path):
        os.remove(out_ic_path)

    with h5py.File(out_ic_path, "w") as ef:
        ef.attrs["n_cells"] = n_cells
        ef.attrs["n_stars"] = n_stars
        ef.attrs["redshift"] = float(z)
        ef.attrs["Omega0"] = float(Om0)
        ef.attrs["OmegaB"] = float(OmB)
        ef.attrs["h100"] = float(h100)
        ef.attrs["center_codeunits"] = GroupPos_code
        ef.attrs["r200_codeunits"] = float(R200_code)
        ef.attrs["r_box"] = length_to_cgs * Rcut_code  # physical cm

        ef.create_dataset("r", data=r); ef["r"].attrs["units"] = b"cm"
        ef.create_dataset("v", data=v); ef["v"].attrs["units"] = b"cm/s"

        if e_int.size: ef.create_dataset("e_int", data=e_int); ef["e_int"].attrs["units"] = b"cm^2/s^2"
        if rho.size:   ef.create_dataset("rho",   data=rho);   ef["rho"].attrs["units"]   = b"g/cm^3"
        if ids.size:   ef.create_dataset("id",    data=ids)
        if m_gas.size: ef.create_dataset("m_gas", data=m_gas)  # optional: gas masses for diagnostics
        if Zgas.size:  ef.create_dataset("Z",     data=Zgas)
        if Dgas.size:  ef.create_dataset("D",     data=Dgas)
        if xH2.size:   ef.create_dataset("x_H2",  data=xH2)
        if xHI.size:   ef.create_dataset("x_HI",  data=xHI)
        if xHeI.size:  ef.create_dataset("x_HeI", data=xHeI)
        if xHeII.size: ef.create_dataset("x_HeII",data=xHeII)
        if xe.size:    ef.create_dataset("x_e",   data=xe)
        if SFR.size:   ef.create_dataset("SFR",   data=SFR); ef["SFR"].attrs["units"] = b"Msun/yr"

        for name, arr in metals.items():
            if arr.size: ef.create_dataset(name, data=arr)

        if n_stars > 0:
            ef.create_dataset("r_star", data=r_star); ef["r_star"].attrs["units"] = b"cm"
            ef.create_dataset("v_star", data=v_star); ef["v_star"].attrs["units"] = b"cm/s"
            if Z_star.size: ef.create_dataset("Z_star", data=Z_star)
            if Minit.size:  ef.create_dataset("m_init_star", data=Minit); ef["m_init_star"].attrs["units"] = b"Msun"
            if age.size:    ef.create_dataset("age_star", data=age); ef["age_star"].attrs["units"] = b"Gyr"
            if id_star.size:ef.create_dataset("id_star", data=id_star)

    if verbose:
        print(f"[OK] Wrote {out_ic_path}")
        print(f"      n_cells={n_cells}, n_stars={n_stars}, z={z:.3f}, r_box(kpc)={(length_to_cgs*Rcut_code)/kpc:.3f}")
    return out_ic_path

def quick_check(ic_path):
    """Lightweight sanity check: report counts and radius."""
    with h5py.File(ic_path, "r") as f:
        n_cells = int(f.attrs["n_cells"]); n_stars = int(f.attrs["n_stars"])
        r_box_cm = float(f.attrs["r_box"])
        r = f["r"][:]
        rmax_cm = np.sqrt((r*r).sum(1)).max() if n_cells>0 else 0.0
        print("IC:", ic_path)
        print("  n_cells:", n_cells, "  n_stars:", n_stars)
        print("  r_box  :", r_box_cm/kpc, "kpc")
        print("  r_max  :", rmax_cm/kpc,  "kpc (should be <= r_box)")
