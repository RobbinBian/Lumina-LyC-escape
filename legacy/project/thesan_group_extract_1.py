import os, glob, h5py
import numpy as np

_TWO32 = 4294967296.0
Msun = 1.988435e33
pc = 3.085677581467192e18
kpc = 1e3 * pc
HYDROGEN_MASSFRAC = 0.76
HE_ABUND = (1./HYDROGEN_MASSFRAC - 1.) / 4.
HUBBLE = 3.2407789e-18
SEC_PER_GIGAYEAR = 3.15576e16

def _list_parts(base, snap, kind):
    # kind in {"snap", "groups"}
    if kind == "snap":
        d = os.path.join(base, f"snapdir_{snap:03d}")
        pats = sorted(glob.glob(os.path.join(d, f"snap_{snap:03d}.*.hdf5")))
        alt = os.path.join(d, f"snap_{snap:03d}.hdf5")
    else:
        d = os.path.join(base, f"groups_{snap:03d}")
        pats = sorted(glob.glob(os.path.join(d, f"fof_subhalo_tab_{snap:03d}.*.hdf5")))
        alt = os.path.join(d, f"fof_subhalo_tab_{snap:03d}.hdf5")
    if not pats and os.path.isfile(alt): pats = [alt]
    if not pats: raise FileNotFoundError(f"No {kind} parts in {d}")
    return pats

def _read_units(first_snap):
    with h5py.File(first_snap, "r") as f:
        H, P = f["Header"].attrs, f["Parameters"].attrs
        a = float(H["Time"]); z = float(H["Redshift"]); Lbox = float(H["BoxSize"])
        h100 = float(P["HubbleParam"]); Om0 = float(P["Omega0"]); OmB = float(P["OmegaBaryon"])
        L_cgs = float(P["UnitLength_in_cm"]); M_cgs = float(P["UnitMass_in_g"]); V_cgs = float(P["UnitVelocity_in_cm_per_s"])
    # AREPO: comoving code-units -> physical cgs
    length_to_cgs = a * L_cgs / h100
    mass_to_cgs   = M_cgs / h100
    mass_to_Msun  = mass_to_cgs / Msun
    vel_to_cgs    = np.sqrt(a) * V_cgs
    rho_to_cgs    = mass_to_cgs / (length_to_cgs**3)
    e_int_to_cgs  = V_cgs**2
    return dict(a=a,z=z,Lbox=Lbox,h100=h100,Om0=Om0,OmB=OmB,
                length_to_cgs=length_to_cgs,mass_to_cgs=mass_to_cgs,mass_to_Msun=mass_to_Msun,
                vel_to_cgs=vel_to_cgs,rho_to_cgs=rho_to_cgs,e_int_to_cgs=e_int_to_cgs)

def _read_group_center_radius(group_parts, group_index):
    # 先尝试第一块；不在则遍历所有块
    def _try(h):
        for base in ("Group","/Group","Groups","/Groups"):
            if base in h:
                G = h[base]
                if "GroupPos" in G and "Group_R_Crit200" in G:
                    return G["GroupPos"], G["Group_R_Crit200"]
        return None, None
    with h5py.File(group_parts[0], "r") as g:
        pos_ds, r_ds = _try(g)
        if pos_ds is not None:
            if group_index < pos_ds.shape[0]:
                return pos_ds[group_index].astype(np.float64), float(r_ds[group_index])
    # 扫描所有块（group 可能不在第一块）
    offset = 0
    for path in group_parts:
        with h5py.File(path, "r") as g:
            pos_ds, r_ds = _try(g)
            if pos_ds is None: continue
            n = pos_ds.shape[0]
            if group_index < offset + n:
                j = group_index - offset
                return pos_ds[j].astype(np.float64), float(r_ds[j])
            offset += n
    raise RuntimeError("GroupPos / Group_R_Crit200 not found for this group index.")

def _get_positions_codeunits(block, Lbox):
    if "IntCoordinates" in block:
        return block["IntCoordinates"][:].astype(np.float64) * (Lbox / _TWO32)
    return block["Coordinates"][:].astype(np.float64)

def _minimal_image(dx, Lbox):
    return dx - Lbox * np.round(dx / Lbox)

def _dt_Gyr(a0, a1, Om0, h100):
    OmL = 1. - Om0
    f1 = 2./(3.*np.sqrt(OmL))
    def T(a):
        return f1*np.log(np.sqrt(OmL/Om0)*a**1.5 + np.sqrt(1.+(OmL/Om0)*a**3))
    return (T(a1)-T(a0))/(HUBBLE*h100*SEC_PER_GIGAYEAR)

def read_group(base, snap, group, want_fields=("gas","stars")):
    """
    只读：从 snapdir_XXX + groups_XXX 读取 group 的中心与 R200，
    对 gas/stars 做 r < 2*R200 (最小像差到 GroupPos) 的空间掩膜，
    返回一个 dict，包含常用字段（全部是物理单位：r[cm], v[cm/s], rho[g/cm^3], ...）。
    """
    snap_parts  = _list_parts(base, snap, "snap")
    group_parts = _list_parts(base, snap, "groups")
    U = _read_units(snap_parts[0])
    a,z,Lbox = U["a"],U["z"],U["Lbox"]
    h100,Om0,OmB = U["h100"],U["Om0"],U["OmB"]
    lt, mtMsun, vt, rtocgs, eint2 = U["length_to_cgs"], U["mass_to_Msun"], U["vel_to_cgs"], U["rho_to_cgs"], U["e_int_to_cgs"]

    center_code, R200_code = _read_group_center_radius(group_parts, group)
    Rcut_code = 2.0 * R200_code

    out = {"header":{"z":z,"a":a,"h100":h100,"Omega0":Om0,"OmegaB":OmB,"Lbox_code":Lbox,
                     "GroupPos_code":center_code,"R200_code":R200_code,"Rcut_code":Rcut_code,
                     "r_box_cm": lt*Rcut_code}}

    # 预分配列表收集
    gas = {"r":[], "v":[], "rho":[], "e_int":[], "Z":[], "D":[], "x_HI":[], "x_H2":[],
           "x_HeI":[], "x_HeII":[], "x_e":[], "SFR":[], "id":[], "metals":{}}
    stars = {"r":[], "v":[], "Z_star":[], "m_init_star":[], "age_star":[], "id_star":[]}

    for sp in snap_parts:
        with h5py.File(sp, "r") as f:
            if "gas" in want_fields and "PartType0" in f:
                g = f["PartType0"]
                r_code = _get_positions_codeunits(g, Lbox)
                dx = _minimal_image(r_code - center_code[None,:], Lbox)
                r2 = np.sum(dx*dx, axis=1)
                m = (r2 < Rcut_code**2)

                if m.any():
                    gas["r"].append(lt*dx[m,:])
                    gas["v"].append(vt*g["Velocities"][:][m,:].astype(np.float64))
                    if "Density" in g:       gas["rho"].append(rtocgs*g["Density"][:][m].astype(np.float64))
                    if "InternalEnergy" in g:gas["e_int"].append(eint2*g["InternalEnergy"][:][m].astype(np.float64))
                    if "GFM_Metallicity" in g:
                        Z = g["GFM_Metallicity"][:][m].astype(np.float64); Z[Z<0]=0
                        gas["Z"].append(Z)
                    if "GFM_DustMetallicity" in g:
                        gas["D"].append(g["GFM_DustMetallicity"][:][m].astype(np.float64))
                    if "H2_Fraction" in g: gas["x_H2"].append(g["H2_Fraction"][:][m].astype(np.float64))
                    if "HI_Fraction" in g:
                        if "H2_Fraction" in g:
                            gas["x_HI"].append((g["HI_Fraction"][:][m]+2.*g["H2_Fraction"][:][m]).astype(np.float64))
                        else:
                            gas["x_HI"].append(g["HI_Fraction"][:][m].astype(np.float64))
                    if "HeI_Fraction" in g:  gas["x_HeI"].append(g["HeI_Fraction"][:][m].astype(np.float64)/HE_ABUND)
                    if "HeII_Fraction" in g: gas["x_HeII"].append(g["HeII_Fraction"][:][m].astype(np.float64)/HE_ABUND)
                    if "ElectronAbundance" in g: gas["x_e"].append(g["ElectronAbundance"][:][m].astype(np.float64))
                    if "StarFormationRate" in g: gas["SFR"].append(g["StarFormationRate"][:][m].astype(np.float64))
                    if "ParticleIDs" in g:  gas["id"].append(g["ParticleIDs"][:][m])

                    if "GFM_Metals" in g:
                        M = g["GFM_Metals"][:][m,:].astype(np.float64)
                        names = ["X","Y","Z_C","Z_N","Z_O","Z_Ne","Z_Mg","Z_Si","Z_Fe"]
                        for i, nm in enumerate(names):
                            gas["metals"].setdefault(nm, []).append(M[:,i])
                        # derive S from Si (solar ratio)
                        Zsun_Si = 0.000665509; Zsun_S = 0.00030953
                        gas["metals"].setdefault("Z_S", []).append(M[:,7]*Zsun_S/Zsun_Si)

            if "stars" in want_fields and "PartType4" in f:
                s = f["PartType4"]
                r_code = _get_positions_codeunits(s, Lbox)
                dx = _minimal_image(r_code - center_code[None,:], Lbox)
                r2 = np.sum(dx*dx, axis=1)
                a_form = s["GFM_StellarFormationTime"][:] if "GFM_StellarFormationTime" in s else None
                m = (r2 < Rcut_code**2)
                if a_form is not None: m = m & (a_form > 0.)

                if m.any():
                    stars["r"].append(lt*dx[m,:])
                    stars["v"].append(vt*s["Velocities"][:][m,:].astype(np.float64))
                    if "GFM_Metallicity" in s:    stars["Z_star"].append(s["GFM_Metallicity"][:][m].astype(np.float64))
                    if "GFM_InitialMass" in s:    stars["m_init_star"].append((U["mass_to_Msun"]*s["GFM_InitialMass"][:][m].astype(np.float64)))
                    if a_form is not None:
                        stars["age_star"].append(_dt_Gyr(a_form[m].astype(np.float64), a, Om0, h100))
                    if "ParticleIDs" in s:        stars["id_star"].append(s["ParticleIDs"][:][m])

    # 拼接
    def _cat(lst, axis=0): return np.concatenate(lst, axis=axis) if lst else np.empty((0,), dtype=np.float64)
    gas_out = {k: (_cat(v,0) if k in ("r","v") else _cat(v)) for k,v in gas.items() if k!="metals"}
    gas_out["metals"] = {k:_cat(v) for k,v in gas["metals"].items()}
    stars_out = {k: (_cat(v,0) if k in ("r","v") else _cat(v)) for k,v in stars.items()}

    out["gas"] = gas_out
    out["stars"] = stars_out
    return out