import os
import numpy as np
import h5py

# ---------- constants ----------
KPC_IN_CM = 3.0856775814671916e21
KM_IN_CM  = 1.0e5
INT_COORD_FALLBACK_DENOM  = 2.0**32  # only if IntToCoordFactor missing
T_HUBBLE_GYR = 9.778                # 1/H0 = 9.778/h Gyr
HYDROGEN_MASSFRAC_DEFAULT = 0.76
M_PROTON_G = 1.67262192369e-24

# ---------- small utils ----------
def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _minimal_image(dr: np.ndarray, boxlen: float):
    # apply PBC minimal image on a 3D displacement (kpc)
    return dr - boxlen * np.round(dr / boxlen)

def _read_snapshot_single(simpath: str, snap: int) -> str:
    sp_path = os.path.join(simpath, "output", f"snap_{snap:03d}.hdf5")
    if not os.path.isfile(sp_path):
        alt = os.path.join(simpath, "output", "snap_127.hdf5")
        if snap == 127 and os.path.isfile(alt):
            return alt
        raise FileNotFoundError(f"Snapshot not found: {sp_path}")
    return sp_path

def _read_group_catalog_single(simpath: str, snap: int) -> str:
    gc_path = os.path.join(simpath, "output", f"fof_subhalo_tab_{snap:03d}.hdf5")
    if not os.path.isfile(gc_path):
        raise FileNotFoundError(f"Group catalog not found: {gc_path}")
    return gc_path

def _get_basic_cosmo_and_scalings(snap_path: str, verbose=True):
    with h5py.File(snap_path, "r") as f:
        a = float(f["Header"].attrs["Time"])
        h = float(f["Parameters"].attrs["HubbleParam"])
        z = (1.0 / a) - 1.0
        box_code = float(f["Header"].attrs["BoxSize"])  # ckpc/h
        a_over_h = a / h
        if "IntToCoordFactor" in f["Header"].attrs:
            int_scale = float(f["Header"].attrs["IntToCoordFactor"])  # ckpc/h per int
        else:
            int_scale = box_code / INT_COORD_FALLBACK_DENOM
            if verbose:
                print("[Warn] Missing IntToCoordFactor; using fallback.")
    return a, h, z, box_code, box_code * a_over_h, a_over_h, int_scale

def _center_pos_and_r200(gc_path: str, index_id: int, mode: str, a: float, h: float):
    with h5py.File(gc_path, "r") as g:
        if mode == "halo":
            pos = g["Group/GroupPos"][index_id]              # code, comoving
            r200_com = g["Group/Group_R_Crit200"][index_id]  # code, comoving
        else:
            pos = g["Subhalo/SubhaloPos"][index_id]
            gid = g["Subhalo/SubhaloGrNr"][index_id]
            r200_com = g["Group/Group_R_Crit200"][gid]
    return pos, r200_com * (a / h)  # → physical kpc

def _get_offsets_and_lengths(gc_path: str, index_id: int, mode: str):
    with h5py.File(gc_path, "r") as g:
        if mode == "halo":
            len_type = g["Group/GroupLenType"][index_id]
            off_type = g["Group/GroupOffsetType"][index_id]
        else:
            len_type = g["Subhalo/SubhaloLenType"][index_id]
            off_type = g["Subhalo/SubhaloOffsetType"][index_id]
    return len_type.astype(np.int64), off_type.astype(np.int64)

def _read_coords_vel_mass(grp, i0, i1, a_over_h, int_scale):
    """Return r[kpc phys], v[cm/s], m[code] (m left as-is for external conversions)."""
    if "IntCoordinates" in grp:
        r = grp["IntCoordinates"][i0:i1].astype(np.float64) * (int_scale * a_over_h)  # kpc
    elif "Coordinates" in grp:
        r = grp["Coordinates"][i0:i1].astype(np.float64) * a_over_h  # kpc
    else:
        raise KeyError("No Coordinates or IntCoordinates found")
    v = grp["Velocities"][i0:i1].astype(np.float64) * KM_IN_CM if "Velocities" in grp else np.zeros_like(r)
    m = grp["Masses"][i0:i1].astype(np.float64) if "Masses" in grp else np.zeros(r.shape[0], dtype=np.float64)
    return r, v, m

def _compute_keep_mask(r_phys_kpc, center_phys_kpc, box_phys_kpc, rmax_phys_kpc):
    dr = _minimal_image(r_phys_kpc - center_phys_kpc, box_phys_kpc)
    dist = np.linalg.norm(dr, axis=1)
    keep = dist <= rmax_phys_kpc
    return keep, dist

# ---- cosmology: flat universe t(a) analytical solution (for stellar age) ----
def _t_of_a_flat_Gyr(a, OmegaM, OmegaLambda, h):
    a = np.clip(a, 1e-8, 1.0)
    factor = T_HUBBLE_GYR / h
    s = np.sqrt(OmegaLambda / OmegaM) * (a ** 1.5)
    return (2.0 / (3.0 * np.sqrt(OmegaLambda))) * np.arcsinh(s) * factor

def _age_from_aform_Gyr(a_now, a_form, OmegaM, OmegaLambda, h):
    t_now  = _t_of_a_flat_Gyr(a_now,  OmegaM, OmegaLambda, h)
    t_form = _t_of_a_flat_Gyr(a_form, OmegaM, OmegaLambda, h)
    age = np.maximum(0.0, t_now - t_form)
    return age

def _append_ds(ef, name, arr, units: bytes | None = None, dtype=None):
    if arr is None:
        return
    if isinstance(arr, (list, tuple)):
        arr = np.asarray(arr)
    if arr.size == 0:
        return
    dset = ef.create_dataset(name, data=arr.astype(dtype) if dtype is not None else arr)
    if units is not None:
        dset.attrs["units"] = units

def _write_attr_block(ef, *, n_cells, n_stars, z, Omega0, OmegaB, h100, r_box_cm):
    ef.attrs["n_cells"]  = int(n_cells)
    ef.attrs["n_stars"]  = int(n_stars)
    ef.attrs["redshift"] = float(z)
    ef.attrs["Omega0"]   = float(Omega0)
    ef.attrs["OmegaB"]   = float(OmegaB)
    ef.attrs["h100"]     = float(h100)
    ef.attrs["r_box"]    = float(r_box_cm)

# ---------- main ----------
def build_colt_ic_direct(simpath: str,
                         snap: int,
                         index_id: int,
                         *,
                         mode: str = "halo",          # "halo" or "subhalo"
                         ptypes=(0, 4),               # 0=gas, 4=stars
                         rmax_factor: float | None = 2.0,
                         out_dir: str = ".",
                         out_tag: str | None = None,
                         include_metals: bool = True,
                         verbose: bool = True):
    """
    Convert THESAN/AREPO snapshot to COLT IC HDF5 with correct units:
    - rho [g/cm^3], n_H [1/cm^3], e_int [cm^2/s^2], Z, ion fractions, stars.
    Writes ONLY: r, rho, n_H, Z, e_int, SFR, x_HI, x_HeI, x_HeII, x_e,
                 r_star, m_star, m_init_star, age_star, Z_star
    and group attrs; NO Voronoi/adjacency datasets.
    """
    # paths
    snap_path = _read_snapshot_single(simpath, snap)
    gc_path   = _read_group_catalog_single(simpath, snap)

    # cosmology & scalings
    a, h, z, box_code, box_phys_kpc, a_over_h, int_scale = _get_basic_cosmo_and_scalings(snap_path, verbose=verbose)
    if verbose:
        print(f"[Info] a={a:.6f}, h={h:.4f}, z={z:.2f}, box={box_code:.3f} ckpc/h")

    center_code, r200_phys_kpc = _center_pos_and_r200(gc_path, index_id, mode, a, h)
    center_phys_kpc = (center_code % box_code) * (a / h)
    rmax_phys_kpc = (rmax_factor * r200_phys_kpc) if rmax_factor is not None else None
    if rmax_phys_kpc is not None and verbose:
        print(f"[Info] R200={r200_phys_kpc:.2f} kpc; keep ≤ {rmax_factor:.1f}×R200 = {rmax_phys_kpc:.2f} kpc")
    if verbose:
        print(f"[Info] center |r|={np.linalg.norm(center_phys_kpc):.2f} kpc")

    len_type, off_type = _get_offsets_and_lengths(gc_path, index_id, mode)

    # containers
    gas_r_cm, gas_rho, n_H_list = [], [], []
    gas_Z, gas_HII = [], []
    HeI_A, HeII_A, HeIII_A = [], [], []
    SFR = []
    e_int_chunks = []  # specific internal energy

    star_r_cm, star_m_msun = [], []
    star_m_init, star_age_Gyr, star_Z_list = [], [], []

    with h5py.File(snap_path, "r") as sf:
        # ---- unit system (require presence) ----
        params = sf["Parameters"].attrs
        for k in ("UnitMass_in_g", "UnitLength_in_cm", "UnitVelocity_in_cm_per_s"):
            if k not in params:
                raise RuntimeError(f"Missing {k} in snapshot Parameters.")
        UnitMass_in_g = float(params["UnitMass_in_g"])
        UnitLength_in_cm = float(params["UnitLength_in_cm"])
        UnitVelocity_in_cm_per_s = float(params["UnitVelocity_in_cm_per_s"])

        density_to_cgs = UnitMass_in_g / (UnitLength_in_cm**3)   # g/cm^3 per code Density
        vel2_to_cgs    = UnitVelocity_in_cm_per_s**2             # cm^2/s^2 per code InternalEnergy

        Omega0 = float(params["Omega0"])
        OmegaB = float(params["OmegaBaryon"])
        OmegaL = float(params.get("OmegaLambda", 1.0 - Omega0))
        h100   = float(params["HubbleParam"])

        # ---- GAS (type 0) ----
        if 0 in ptypes and len_type[0] > 0 and "PartType0" in sf:
            i0 = int(off_type[0]); i1 = int(i0 + len_type[0])
            grp = sf["PartType0"]

            r_kpc, _, _ = _read_coords_vel_mass(grp, i0, i1, a_over_h, int_scale)
            keep = slice(None)
            if rmax_phys_kpc is not None:
                keep, _ = _compute_keep_mask(r_kpc, center_phys_kpc, box_phys_kpc, rmax_phys_kpc)

            # positions (cm)
            gas_r_cm.append(r_kpc[keep] * KPC_IN_CM)

            # rho [g/cm^3]
            rho_cgs = None
            if "Density" in grp:
                rho_code = grp["Density"][i0:i1][keep].astype(np.float64)
                rho_cgs = rho_code * density_to_cgs
                gas_rho.append(rho_cgs)

            # metallicity of gas
            if "GFM_Metallicity" in grp:
                gas_Z.append(grp["GFM_Metallicity"][i0:i1][keep].astype(np.float64))

            # ionization fields
            if "HII_Fraction" in grp:   gas_HII.append(grp["HII_Fraction"][i0:i1][keep].astype(np.float64))
            if "HeI_Fraction" in grp:   HeI_A.append(grp["HeI_Fraction"][i0:i1][keep].astype(np.float64))
            if "HeII_Fraction" in grp:  HeII_A.append(grp["HeII_Fraction"][i0:i1][keep].astype(np.float64))
            if "HeIII_Fraction" in grp: HeIII_A.append(grp["HeIII_Fraction"][i0:i1][keep].astype(np.float64))
            if "StarFormationRate" in grp:
                SFR.append(grp["StarFormationRate"][i0:i1][keep].astype(np.float64))  # Msun/yr

            # hydrogen mass fraction X (from metals table if available; else default)
            if "GFM_Metals" in grp:
                GFM_M = grp["GFM_Metals"][i0:i1][keep].astype(np.float64)  # [:,0] = H mass fraction
                X_mass_local = np.clip(GFM_M[:, 0], 1e-6, 0.999999)
            else:
                n = r_kpc[keep].shape[0]
                X_mass_local = np.full(n, HYDROGEN_MASSFRAC_DEFAULT, dtype=np.float64)

            # n_H [1/cm^3] = X * rho / m_p  (write zeros if rho missing)
            if rho_cgs is not None:
                n_H_list.append((X_mass_local * rho_cgs) / M_PROTON_G)
            else:
                n_H_list.append(np.zeros_like(X_mass_local))

            # e_int [cm^2/s^2] = InternalEnergy * UnitVelocity^2
            if "InternalEnergy" in grp:
                e_code = grp["InternalEnergy"][i0:i1][keep].astype(np.float64)
                e_int_chunks.append(e_code * vel2_to_cgs)
                
        # ---- STARS (type 4) ----
        if 4 in ptypes and len_type[4] > 0 and "PartType4" in sf:
            i0 = int(off_type[4]); i1 = int(i0 + len_type[4])
            grp = sf["PartType4"]

            # 先读全量坐标和质量
            r_kpc, _, m_code = _read_coords_vel_mass(grp, i0, i1, a_over_h, int_scale)
            N = r_kpc.shape[0]

            # 1) 先做“在半径内”的空间筛选
            keep = np.ones(N, dtype=bool)
            if rmax_phys_kpc is not None:
                keep_spatial, _ = _compute_keep_mask(r_kpc, center_phys_kpc, box_phys_kpc, rmax_phys_kpc/2.)
                keep &= keep_spatial

            # 2) 再用形成时间剔除 wind 粒子：只保留 a_form > 0 的真正恒星
            a_form = None
            if "GFM_StellarFormationTime" in grp:
                a_form_full = grp["GFM_StellarFormationTime"][i0:i1].astype(np.float64)
                keep &= (a_form_full > 0.0)           # wind: a_form <= 0 -> 直接扔掉
                a_form = a_form_full[keep]

            # 如果一个都不剩，就直接跳过；避免后面 concat 报错
            if not np.any(keep):
                if verbose:
                    print("[Info] No star particles passed spatial+formation-time cuts; n_stars=0 in IC")
                # 这里可以直接 return 或者仅仅不追加任何 star_* 数组
            else:
                # 用联合的 keep mask 切所有星的量
                r_kpc = r_kpc[keep]
                star_r_cm.append(r_kpc * KPC_IN_CM)

                if m_code.size:
                    fac_m = 1.0e10 / h100  # 1e10 Msun/h -> Msun
                    star_m_msun.append(m_code[keep].astype(np.float64) * fac_m)

                if "GFM_InitialMass" in grp:
                    m_init_code = grp["GFM_InitialMass"][i0:i1][keep].astype(np.float64)
                    star_m_init.append(m_init_code * (1.0e10 / h100))

                if a_form is not None:
                    # 这里 age 就是“物理形成时间 > 0 的真正恒星”的年龄，不再有 wind
                    age = _age_from_aform_Gyr(a, a_form, Omega0, OmegaL, h100)
                    star_age_Gyr.append(age)

                # stellar metallicity 同样用 keep
                if "GFM_Metallicity" in grp:
                    star_Z_list.append(grp["GFM_Metallicity"][i0:i1][keep].astype(np.float64))
                elif "GFM_Metals" in grp:
                    arr = grp["GFM_Metals"][i0:i1]
                    if arr.ndim == 2:
                        star_Z_list.append(arr[keep, 0].astype(np.float64))
                    else:
                        star_Z_list.append(arr[keep].astype(np.float64))
                else:
                    n_keep = r_kpc.shape[0]
                    star_Z_list.append(np.zeros(n_keep, dtype=np.float64))

    # ---- merge arrays ----
    r_cm   = np.concatenate(gas_r_cm,  axis=0) if gas_r_cm  else np.zeros((0,3), dtype=np.float64)
    rho    = np.concatenate(gas_rho,   axis=0) if gas_rho   else np.zeros((0,),  dtype=np.float64)
    n_H    = np.concatenate(n_H_list,  axis=0) if n_H_list  else np.zeros((0,),  dtype=np.float64)
    Z      = np.concatenate(gas_Z,     axis=0) if gas_Z     else np.zeros((0,),  dtype=np.float64)
    HII    = np.concatenate(gas_HII,   axis=0) if gas_HII   else np.zeros((0,),  dtype=np.float64)
    HeI_A  = np.concatenate(HeI_A,     axis=0) if HeI_A     else np.zeros((0,),  dtype=np.float64)
    HeII_A = np.concatenate(HeII_A,    axis=0) if HeII_A    else np.zeros((0,),  dtype=np.float64)
    HeIII_A= np.concatenate(HeIII_A,   axis=0) if HeIII_A   else np.zeros((0,),  dtype=np.float64)
    SFR    = np.concatenate(SFR,       axis=0) if SFR       else np.zeros((0,),  dtype=np.float64)
    e_int  = np.concatenate(e_int_chunks, axis=0) if e_int_chunks else np.zeros((0,), dtype=np.float64)

    r_star_cm   = np.concatenate(star_r_cm,  axis=0) if star_r_cm  else np.zeros((0,3), dtype=np.float64)
    m_star_msun = np.concatenate(star_m_msun,axis=0) if star_m_msun else np.zeros((0,),  dtype=np.float64)
    m_init_star = np.concatenate(star_m_init,axis=0) if star_m_init else np.zeros((0,),  dtype=np.float64)
    age_star    = np.concatenate(star_age_Gyr,axis=0) if star_age_Gyr else np.zeros((0,),dtype=np.float64)
    Z_star      = np.concatenate(star_Z_list, axis=0) if star_Z_list else np.zeros((0,),  dtype=np.float64)

    n_cells = r_cm.shape[0]
    n_stars = r_star_cm.shape[0]
    
    # (NEW) no stars -> skip writing IC (COLT would have no sources anyway)
    if n_stars == 0:
        if verbose:
            print(f"[SKIP] No stars in selection (n_stars=0) for {mode} {index_id}; not writing IC.")
        return None

    # ---- recenter to halo/subhalo center using minimal image (recommended) ----
    r_box_cm = (rmax_phys_kpc if rmax_phys_kpc is not None else (0.5 * box_phys_kpc)) * KPC_IN_CM

    # 注意：此时 r_cm 与 r_star_cm 还是“绝对坐标”(cm)。我们改为“相对中心”的坐标再写出。
    if (n_cells > 0) or (n_stars > 0):
        center_cm = np.asarray(center_phys_kpc, dtype=np.float64) * KPC_IN_CM
        box_cm    = box_phys_kpc * KPC_IN_CM  # 物理盒长（cm）

        def _to_local_rel(X_cm):
            if X_cm.size == 0:
                return X_cm
            # 先回到 kpc 做 PBC 最小镜像，避免数值过大
            X_kpc = X_cm / KPC_IN_CM
            dr_kpc = _minimal_image(X_kpc - center_phys_kpc, box_phys_kpc)
            return dr_kpc * KPC_IN_CM

        r_cm      = _to_local_rel(r_cm)
        r_star_cm = _to_local_rel(r_star_cm)

    # r_box_cm 仍然作为本地盒“半径”写在 attrs["r_box"]，单位 cm，供 COLT 正确理解 [-R, +R]

    # ---- ions ----
    if HII.size == n_cells and n_cells > 0:
        x_HII = np.clip(HII, 0.0, 1.0)
        x_HI  = np.clip(1.0 - x_HII, 0.0, 1.0)
    else:
        x_HII = np.zeros(n_cells, dtype=np.float64)
        x_HI  = np.zeros(n_cells, dtype=np.float64)

    if n_cells > 0:
        # reconstruct X via n_H = X*rho/m_p  => X = n_H*m_p/rho (for He conversion)
        if n_H.size == n_cells and rho.size == n_cells:
            X_recon = np.clip(n_H * M_PROTON_G / np.maximum(rho, 1e-80), 1e-6, 0.999999)
        else:
            X_recon = np.full(n_cells, HYDROGEN_MASSFRAC_DEFAULT, dtype=np.float64)
        yfac = (1.0 - X_recon) / (4.0 * X_recon)
        safe_y = np.where(yfac > 0.0, yfac, 1.0)

        he2_over_H = HeII_A
        he3_over_H = HeIII_A if HeIII_A.size == n_cells else np.zeros(n_cells)
        x_HeII = np.clip(he2_over_H / safe_y, 0.0, 1.0)
        x_HeIII= np.clip(he3_over_H / safe_y, 0.0, 1.0)
        x_HeI  = np.clip(1.0 - x_HeII - x_HeIII, 0.0, 1.0)
        x_e    = np.clip(x_HII + yfac * (x_HeII + 2.0 * x_HeIII), 0.0, None)
    else:
        x_HeI = x_HeII = x_e = np.zeros(0, dtype=np.float64)

    # ---- write file (ONLY the minimal datasets you want) ----
    tag = "g" if mode == "halo" else "sub"
    if out_tag is None:
        out_tag = f"{snap:03d}_{tag}{index_id}"
    out_base = os.path.join(out_dir, "ics"); _ensure_dir(out_base)
    out_path = os.path.join(out_base, f"colt_{out_tag}.hdf5")

    with h5py.File(out_path, "w") as ef:
        _write_attr_block(
            ef,
            n_cells=n_cells, n_stars=n_stars,
            z=z, Omega0=Omega0, OmegaB=OmegaB, h100=h100, r_box_cm=r_box_cm
        )

        # gas
        _append_ds(ef, "r",    r_cm, units=b"cm")
        _append_ds(ef, "rho",  rho);   ef["rho"].attrs["units"] = b"g/cm^3"
        _append_ds(ef, "n_H",  n_H);   ef["n_H"].attrs["units"] = b"1/cm^3"
        if Z.size == n_cells and n_cells>0:
            _append_ds(ef, "Z", Z)
        _append_ds(ef, "e_int", e_int); ef["e_int"].attrs["units"] = b"cm^2/s^2"
        if SFR.size == n_cells and n_cells>0:
            _append_ds(ef, "SFR", SFR); ef["SFR"].attrs["units"] = b"Msun/yr"

        _append_ds(ef, "x_HI",  x_HI)
        _append_ds(ef, "x_HeI", x_HeI)
        _append_ds(ef, "x_HeII",x_HeII)
        _append_ds(ef, "x_e",   x_e)

        # stars
        _append_ds(ef, "r_star",      r_star_cm,   units=b"cm")
        _append_ds(ef, "m_star",      m_star_msun, units=b"Msun")
        _append_ds(ef, "m_init_star", m_init_star, units=b"Msun")
        _append_ds(ef, "age_star",    age_star,    units=b"Gyr")
        _append_ds(ef, "Z_star",      Z_star)

    if verbose:
        print(f"[OK] Wrote COLT IC -> {out_path}")
    return out_path