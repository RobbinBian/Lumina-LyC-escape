# thesan_2r200_stream.py
import os, glob, h5py
import numpy as np

# ---- 常量 ----
_TWO32 = 4294967296.0  # 2**32
Msun = 1.988435e33
pc   = 3.085677581467192e18
kpc  = 1e3 * pc
HYDROGEN_MASSFRAC = 0.76
HE_ABUND = (1./HYDROGEN_MASSFRAC - 1.) / 4.
HUBBLE  = 3.2407789e-18
SEC_PER_GIGAYEAR = 3.15576e16

# ---- 工具函数 ----
def _first_snap_path(base, snap):
    sdir = os.path.join(base, f"snapdir_{snap:03d}")
    parts = sorted(glob.glob(os.path.join(sdir, f"snap_{snap:03d}.*.hdf5")))
    single = os.path.join(sdir, f"snap_{snap:03d}.hdf5")
    if parts:
        return parts[0]
    if os.path.isfile(single):
        return single
    raise FileNotFoundError(f"No snapshot files in {sdir}")

def _read_units(first_snap_path):
    """读取单位并返回各种换算（AREPO comoving code units -> physical cgs）。"""
    with h5py.File(first_snap_path, "r") as f:
        H, P = f["Header"].attrs, f["Parameters"].attrs
        a     = float(H["Time"])
        z     = float(H["Redshift"])
        Lbox  = float(H["BoxSize"])
        h100  = float(P["HubbleParam"])
        Om0   = float(P["Omega0"])
        OmB   = float(P["OmegaBaryon"])
        L_cgs = float(P["UnitLength_in_cm"])
        M_cgs = float(P["UnitMass_in_g"])
        V_cgs = float(P["UnitVelocity_in_cm_per_s"])
    length_to_cgs = a * L_cgs / h100      # comoving code -> physical cgs
    mass_to_cgs   = M_cgs / h100
    mass_to_Msun  = mass_to_cgs / Msun
    vel_to_cgs    = np.sqrt(a) * V_cgs
    rho_to_cgs    = mass_to_cgs / (length_to_cgs**3)
    e_int_to_cgs  = V_cgs**2
    return dict(a=a, z=z, Lbox=Lbox, h100=h100, Om0=Om0, OmB=OmB,
                length_to_cgs=length_to_cgs, mass_to_cgs=mass_to_cgs, mass_to_Msun=mass_to_Msun,
                vel_to_cgs=vel_to_cgs, rho_to_cgs=rho_to_cgs, e_int_to_cgs=e_int_to_cgs)

def _find_group_chunk_local(base, snap, group_index):
    """
    只读各 groupcat 分块 Header 里的 Ngroups_ThisFile，计算目标 group 落在哪个分块及局部索引。
    """
    gdir  = os.path.join(base, f"groups_{snap:03d}")
    paths = sorted(glob.glob(os.path.join(gdir, f"fof_subhalo_tab_{snap:03d}.*.hdf5")))
    single = os.path.join(gdir, f"fof_subhalo_tab_{snap:03d}.hdf5")
    if not paths and os.path.isfile(single):
        paths = [single]
    if not paths:
        raise FileNotFoundError(f"No group catalogs in {gdir}")

    offset = 0
    for p in paths:
        with h5py.File(p, "r") as f:
            H = f["Header"].attrs
            Ng = int(H.get("Ngroups_ThisFile", H.get("Ngroups_ThisChunk", 0)))
        if group_index < offset + Ng:
            return p, group_index - offset
        offset += Ng
    raise IndexError(f"group_index {group_index} >= total Ngroups ({offset})")

def _read_group_center_radius_fast(base, snap, group_index):
    """只打开目标分块读取 GroupPos / Group_R_Crit200 元素（code units）。"""
    gfile, i_local = _find_group_chunk_local(base, snap, group_index)
    with h5py.File(gfile, "r") as g:
        for base_grp in ("Group", "/Group", "Groups", "/Groups"):
            if base_grp in g and "GroupPos" in g[base_grp] and "Group_R_Crit200" in g[base_grp]:
                pos  = g[base_grp]["GroupPos"][i_local].astype(np.float64)
                r200 = float(g[base_grp]["Group_R_Crit200"][i_local])
                return pos, r200
    raise KeyError("GroupPos / Group_R_Crit200 not found in target groupcat chunk.")

def _iter_snap_chunks(base, snap):
    """返回该 snapshot 的所有分块文件路径（兼容单文件）。"""
    sdir  = os.path.join(base, f"snapdir_{snap:03d}")
    parts = sorted(glob.glob(os.path.join(sdir, f"snap_{snap:03d}.*.hdf5")))
    single = os.path.join(sdir, f"snap_{snap:03d}.hdf5")
    if not parts and os.path.isfile(single): parts = [single]
    if not parts: raise FileNotFoundError(f"No snapshot files in {sdir}")
    return parts

def _minimal_image(dx, Lbox):
    """周期边界最小像差，映射到 [-Lbox/2, Lbox/2)。"""
    return dx - Lbox * np.round(dx / Lbox)

def _dt_Gyr(a0, a1, Om0, h100):
    """埃德温宇宙学近似下，两个尺度因子间的宇宙时差（Gyr）。"""
    OmL = 1. - Om0
    f1 = 2./(3.*np.sqrt(OmL))
    def T(a):
        return f1*np.log(np.sqrt(OmL/Om0)*a**1.5 + np.sqrt(1.+(OmL/Om0)*a**3))
    return (T(a1)-T(a0))/(HUBBLE*h100*SEC_PER_GIGAYEAR)

# ---- 主函数：流式 2R200 提取（只读） ----
def read_group_within_2R200_streaming(base, snap, group, want_fields=("gas","stars"),
                                      block_n=1_000_000, verbose=False):
    """
    读取 group 的中心与 R200（code units），对 gas/stars 做 r<2*R200 掩膜。
    - 优先用 IntCoordinates * Lbox / 2**32
    - 先坐标掩膜，再只对命中索引读取其它字段（流式、低内存）
    返回 dict：header + gas + stars
    """
    # 单位与盒子信息
    U = _read_units(_first_snap_path(base, snap))
    a,z,Lbox = U["a"],U["z"],U["Lbox"]
    h100,Om0,OmB = U["h100"],U["Om0"],U["OmB"]
    lt, vt, rtocgs, eint2, m_to_Msun = U["length_to_cgs"], U["vel_to_cgs"], U["rho_to_cgs"], U["e_int_to_cgs"], U["mass_to_Msun"]

    # group 中心与半径（code units）
    center_code, R200_code = _read_group_center_radius_fast(base, snap, group)
    Rcut_code = 2.0 * R200_code

    out = {"header":{"z":z,"a":a,"h100":h100,"Omega0":Om0,"OmegaB":OmB,"Lbox_code":Lbox,
                     "GroupPos_code":center_code,"R200_code":R200_code,"Rcut_code":Rcut_code,
                     "r_box_cm": lt*Rcut_code}}

    gas = {"r":[], "v":[], "rho":[], "e_int":[], "Z":[], "D":[], "x_HI":[], "x_H2":[],
           "x_HeI":[], "x_HeII":[], "x_e":[], "SFR":[], "id":[], "metals":{}}
    stars = {"r":[], "v":[], "Z_star":[], "m_init_star":[], "age_star":[], "id_star":[]}

    # 遍历 snapshot 分块（仅一次）
    for spath in _iter_snap_chunks(base, snap):
        with h5py.File(spath, "r") as f:
            Np = np.array(f["Header"].attrs["NumPart_ThisFile"], dtype=int)

            # ---- GAS (ptype=0) ----
            if "gas" in want_fields and "PartType0" in f and Np[0] > 0:
                g = f["PartType0"]
                N = Np[0]
                for s in range(0, N, block_n):
                    e = min(N, s+block_n)
                    # 只读坐标做掩膜
                    if "IntCoordinates" in g:
                        r_code = g["IntCoordinates"][s:e].astype(np.float64) * (Lbox/_TWO32)
                    else:
                        r_code = g["Coordinates"][s:e].astype(np.float64)
                    dx = _minimal_image(r_code - center_code[None,:], Lbox)
                    r2 = np.einsum("ij,ij->i", dx, dx)
                    m = (r2 < (Rcut_code**2))
                    if not np.any(m): 
                        continue

                    # 命中→转换单位并读取其它字段（尽量 slice 再 mask）
                    gas["r"].append( lt * dx[m,:] )
                    if "Velocities" in g:          gas["v"].append( vt * g["Velocities"][s:e][m,:].astype(np.float64) )
                    if "Density" in g:             gas["rho"].append( rtocgs * g["Density"][s:e][m].astype(np.float64) )
                    if "InternalEnergy" in g:      gas["e_int"].append( eint2 * g["InternalEnergy"][s:e][m].astype(np.float64) )
                    if "GFM_Metallicity" in g:
                        ZZ = g["GFM_Metallicity"][s:e][m].astype(np.float64); ZZ[ZZ<0]=0
                        gas["Z"].append(ZZ)
                    if "GFM_DustMetallicity" in g: gas["D"].append( g["GFM_DustMetallicity"][s:e][m].astype(np.float64) )
                    if "H2_Fraction" in g:         gas["x_H2"].append( g["H2_Fraction"][s:e][m].astype(np.float64) )
                    if "HI_Fraction" in g:
                        if "H2_Fraction" in g:
                            gas["x_HI"].append( (g["HI_Fraction"][s:e][m] + 2.*g["H2_Fraction"][s:e][m]).astype(np.float64) )
                        else:
                            gas["x_HI"].append( g["HI_Fraction"][s:e][m].astype(np.float64) )
                    if "HeI_Fraction" in g:        gas["x_HeI"].append( g["HeI_Fraction"][s:e][m].astype(np.float64) / HE_ABUND )
                    if "HeII_Fraction" in g:       gas["x_HeII"].append( g["HeII_Fraction"][s:e][m].astype(np.float64) / HE_ABUND )
                    if "ElectronAbundance" in g:   gas["x_e"].append( g["ElectronAbundance"][s:e][m].astype(np.float64) )
                    if "StarFormationRate" in g:   gas["SFR"].append( g["StarFormationRate"][s:e][m].astype(np.float64) )
                    if "ParticleIDs" in g:         gas["id"].append( g["ParticleIDs"][s:e][m] )
                    if "GFM_Metals" in g:
                        MM = g["GFM_Metals"][s:e][m,:].astype(np.float64)
                        names = ["X","Y","Z_C","Z_N","Z_O","Z_Ne","Z_Mg","Z_Si","Z_Fe"]
                        for ii, nm in enumerate(names):
                            gas["metals"].setdefault(nm, []).append(MM[:,ii])
                        # 从 Si 推 S（金属太阳比）
                        Zsun_Si = 0.000665509; Zsun_S = 0.00030953
                        gas["metals"].setdefault("Z_S", []).append(MM[:,7]*Zsun_S/Zsun_Si)

            # ---- STARS (ptype=4) ----
            if "stars" in want_fields and "PartType4" in f and Np[4] > 0:
                s4 = f["PartType4"]
                N = Np[4]
                for s in range(0, N, block_n):
                    e = min(N, s+block_n)
                    if "IntCoordinates" in s4:
                        r_code = s4["IntCoordinates"][s:e].astype(np.float64) * (Lbox/_TWO32)
                    else:
                        r_code = s4["Coordinates"][s:e].astype(np.float64)
                    dx = _minimal_image(r_code - center_code[None,:], Lbox)
                    r2 = np.einsum("ij,ij->i", dx, dx)
                    m = (r2 < (Rcut_code**2))
                    # 只在需要时读 a_form，并与 mask 结合
                    a_form_blk = s4["GFM_StellarFormationTime"][s:e] if "GFM_StellarFormationTime" in s4 else None
                    if a_form_blk is not None:
                        m = m & (a_form_blk > 0.)
                    if not np.any(m):
                        continue

                    stars["r"].append( lt * dx[m,:] )
                    if "Velocities" in s4:         stars["v"].append( vt * s4["Velocities"][s:e][m,:].astype(np.float64) )
                    if "GFM_Metallicity" in s4:    stars["Z_star"].append( s4["GFM_Metallicity"][s:e][m].astype(np.float64) )
                    if "GFM_InitialMass" in s4:    stars["m_init_star"].append( m_to_Msun * s4["GFM_InitialMass"][s:e][m].astype(np.float64) )
                    if "ParticleIDs" in s4:        stars["id_star"].append( s4["ParticleIDs"][s:e][m] )
                    if a_form_blk is not None:
                        stars["age_star"].append( _dt_Gyr(a_form_blk[m].astype(np.float64), a, Om0, h100) )

    # ---- 拼接输出 ----
    def _cat(lst, axis=0): 
        return np.concatenate(lst, axis=axis) if lst else np.empty((0,), dtype=np.float64)

    gas_out = {k: (_cat(v,0) if k in ("r","v") else _cat(v)) for k,v in gas.items() if k!="metals"}
    gas_out["metals"] = {k:_cat(v) for k,v in gas["metals"].items()}
    stars_out = {k: (_cat(v,0) if k in ("r","v") else _cat(v)) for k,v in stars.items()}

    out["gas"]   = gas_out
    out["stars"] = stars_out
    return out