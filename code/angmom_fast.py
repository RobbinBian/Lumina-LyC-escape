"""
angmom_fast.py  --  Fast (pynbody-free) disk angular momentum axis finder.

PRIMARY ENTRY POINT  (recommended for large-batch pipeline runs):
--------------------------------------------------------------------
    zhat, meta = fast_disk_axis(basePath, snapshot, gid,
                                rap_kpc=...,        # aperture in kpc
                                issubhalo=False)    # True for subhalo IDs

    Returns the disk angular-momentum unit vector using pure numpy / h5py I/O
    without building a pynbody snapshot.
    Typical wall time: ~50-100 ms/halo (warm OS page cache), vs ~633 ms for the
    pynbody path.  Algorithm: seed L from cold gas (sfr>0) or stars, then refine
    iteratively by selecting high-eps' (prograde) stars.

ROBUSTNESS CHECK:
-----------------
    result = fast_axis_stability(basePath, snapshot, gid,
                                 apertures_kpc=[3.0, 5.0, 8.0, 10.0, 15.0],
                                 issubhalo=False)
    result["dtheta_deg"]   # axis angle vs middle aperture for each Rap
    result["zhats"]        # (N_ap, 3) array of unit vectors

PYNBODY HELPERS  (kept for projection images / interactive analysis):
----------------------------------------------------------------------
    zhat  = pynbody_angmom_axis(r_kpc, v_kms, m)
    trans = pynbody_faceon_transform(zhat)
    r2, v2 = apply_rotation(trans, r, v)

NOTE ON basePath vs simpath
---------------------------
This module follows the existing thesan_python convention:
    basePath = ".../output/"   (contains snap_XXX.hdf5 and fof_subhalo_tab_XXX.hdf5)

The external thesan_xl_kinematics.py / thesan_offsets_utils.py use a different
convention (simpath = parent of output/); do NOT mix them.
"""

import numpy as np
import h5py
import thesan_python as ts
from . import write_THESAN as _wt    # for _read_a_h_box_intscale (cached)

# ---------------------------------------------------------------------------
# Physical constant
# ---------------------------------------------------------------------------
G_KPC_KMS2_PER_MSUN = 4.30091e-6    # kpc * (km/s)^2 / Msun


# ===========================================================================
# 1. Vector math helpers
# ===========================================================================

def _norm(v):
    return float(np.sqrt(np.sum(v * v)))


def _unit(v, fallback=None):
    """Return unit vector; fallback to [0,0,1] if degenerate."""
    if fallback is None:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n = _norm(v)
    if (not np.isfinite(n)) or n <= 0.0:
        return fallback.copy()
    return (np.asarray(v, dtype=np.float64) / n)


def angle_deg(u, v):
    """Signed-axis angle in degrees between two vectors (0..180)."""
    u = _unit(np.asarray(u, dtype=np.float64))
    v = _unit(np.asarray(v, dtype=np.float64))
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def angle_deg_axis(u, v):
    """Axis (undirected) angle in degrees between two vectors (0..90)."""
    u = _unit(np.asarray(u, dtype=np.float64))
    v = _unit(np.asarray(v, dtype=np.float64))
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return float(np.degrees(np.arccos(abs(c))))


def compute_mu(zhat, directions):
    """cos(theta) between zhat and each direction (N,3)."""
    zhat = _unit(np.asarray(zhat, dtype=np.float64))
    dirs = np.asarray(directions, dtype=np.float64)
    return np.clip(dirs @ zhat, -1.0, 1.0)


# ===========================================================================
# 2. Angular momentum vector
# ===========================================================================

def compute_Lhat(p, *, z_positive=True):
    """
    Compute angular momentum unit vector from a particle dict.

    Parameters
    ----------
    p : dict with keys r(N,3) [kpc], v(N,3) [km/s], m(N,) [Msun]
    z_positive : enforce Lhat[2] >= 0

    Returns
    -------
    (Lhat, nkeep, Lvec)
    """
    if p is None or p["r"].shape[0] == 0:
        return np.array([0.0, 0.0, 1.0]), 0, np.zeros(3)

    r = p["r"]
    v = p["v"]
    m = p["m"]

    L = np.sum(m[:, None] * np.cross(r, v), axis=0)
    Lhat = _unit(L)
    if z_positive and Lhat[2] < 0:
        Lhat = -Lhat
        L = -L
    return Lhat, int(r.shape[0]), L


# ===========================================================================
# 3. Cylindrical decomposition
# ===========================================================================

def _project_to_cylindrical(r, v, zhat):
    """
    Decompose r, v into cylindrical coordinates relative to disk axis zhat.

    Returns
    -------
    Rperp (N,), vphi (N,), vR (N,), vz (N,)
    """
    zhat = _unit(zhat)
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    rz = r @ zhat
    vz = v @ zhat

    r_perp = r - rz[:, None] * zhat[None, :]
    Rperp  = np.sqrt(np.sum(r_perp * r_perp, axis=1))

    eR = np.zeros_like(r_perp)
    good = Rperp > 0
    eR[good] = r_perp[good] / Rperp[good, None]

    ephi = np.cross(zhat[None, :], eR)

    vR   = np.sum(v * eR,   axis=1)
    vphi = np.sum(v * ephi, axis=1)
    return Rperp, vphi, vR, vz


def compute_eps_prime(stars, zhat, vcirc, *, rmin_kpc=0.2):
    """
    Orbital circularity eps' = jz / (Rperp * vcirc(r_sph)).

    Parameters
    ----------
    stars : dict with r(N,3), v(N,3), m(N,)
    zhat  : disk axis unit vector (3,)
    vcirc : callable from make_vcirc_callable -- vcirc(r_sph) -> km/s

    Returns
    -------
    eps (N,), aux dict with jz, Rperp, vphi, vR, vz, vcirc, mass
    """
    r = stars["r"]
    v = stars["v"]
    m = stars["m"]

    j    = np.cross(r, v)
    jz   = j @ _unit(zhat)

    Rperp, vphi, vR, vz = _project_to_cylindrical(r, v, zhat)
    rsph = np.sqrt(np.sum(r * r, axis=1))

    vc    = vcirc(rsph)
    denom = np.maximum(Rperp, rmin_kpc) * np.maximum(vc, 1e-8)
    eps   = jz / denom
    return eps, {"jz": jz, "Rperp": Rperp, "vphi": vphi,
                 "vR": vR, "vz": vz, "vcirc": vc, "mass": m}


# ===========================================================================
# 4. Galaxy component fractions & kinematic diagnostics
# ===========================================================================

def decompose_components(eps, mass, *, eps_disk=0.7, eps_retro=-0.7):
    """
    Decompose stellar mass into prograde-disk / retrograde / spheroid fractions.

    Returns dict with f_pro, f_ret, f_sph, mtot, counts.
    """
    eps  = np.asarray(eps,  dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    mtot = float(np.sum(mass)) if mass.size else 0.0
    if mtot <= 0:
        return {"f_pro": 0.0, "f_ret": 0.0, "f_sph": 0.0,
                "mtot": 0.0, "counts": (0, 0, 0)}

    pro = eps > eps_disk
    ret = eps < eps_retro
    sph = ~(pro | ret)

    return {
        "f_pro": float(np.sum(mass[pro])) / mtot,
        "f_ret": float(np.sum(mass[ret])) / mtot,
        "f_sph": float(np.sum(mass[sph])) / mtot,
        "mtot":  mtot,
        "counts": (int(np.count_nonzero(pro)),
                   int(np.count_nonzero(ret)),
                   int(np.count_nonzero(sph))),
    }


def compute_V_over_sigma(stars_aux, mass):
    """
    Simple disk-frame kinematic ratio V / sigma.
      V     = mass-weighted mean(vphi)
      sigma = sqrt(mass-weighted var(vphi, vR, vz) / 3)
    """
    vphi = stars_aux["vphi"]
    vR   = stars_aux["vR"]
    vz   = stars_aux["vz"]
    m    = np.asarray(mass, dtype=np.float64)
    mtot = np.sum(m)
    if mtot <= 0:
        return np.nan

    V    = np.sum(m * vphi) / mtot
    sig2 = np.sum(m * ((vphi - V) ** 2 + vR ** 2 + vz ** 2)) / mtot
    sigma = np.sqrt(sig2 / 3.0)
    if sigma <= 0:
        return np.inf
    return float(np.abs(V) / sigma)


# ===========================================================================
# 5. Circular velocity profile
# ===========================================================================

def build_enclosed_mass_profile(parts, rmax_kpc, nbins=512):
    """
    Build enclosed-mass profile M(<r) from a list of particle dicts.
    Each element of `parts` is a dict with r(N,3) [kpc] and m(N,) [Msun].
    Returns (r_grid, Menc_msun).
    """
    rr_all, mm_all = [], []
    for p in parts:
        if p is None:
            continue
        r = p["r"]
        m = p["m"]
        if r.size == 0 or m.size == 0:
            continue
        rr = np.linalg.norm(r, axis=1)
        sel = (rr > 0) & (rr <= rmax_kpc) & np.isfinite(rr) & np.isfinite(m)
        if np.any(sel):
            rr_all.append(rr[sel])
            mm_all.append(m[sel])

    if not rr_all:
        r_grid = np.linspace(1e-3, rmax_kpc, nbins)
        return r_grid, np.zeros_like(r_grid)

    rr = np.concatenate(rr_all)
    mm = np.concatenate(mm_all)

    idx  = np.argsort(rr)
    rr   = rr[idx]
    mm   = mm[idx]
    Mcum = np.cumsum(mm)

    r_grid = np.linspace(max(1e-3, rr[0]), rmax_kpc, nbins)
    Menc   = np.interp(r_grid, rr, Mcum, left=0.0, right=float(Mcum[-1]))
    return r_grid, Menc


def make_vcirc_callable(r_grid, Menc_msun, rmin_kpc=0.2):
    """
    Return a callable vcirc(r) [km/s] from an enclosed-mass profile.
    Scalar or array r input, in kpc.
    """
    r_grid    = np.asarray(r_grid,    dtype=np.float64)
    Menc_msun = np.asarray(Menc_msun, dtype=np.float64)
    Mmax      = float(Menc_msun[-1]) if Menc_msun.size else 0.0

    def vcirc(r):
        r_arr = np.asarray(r, dtype=np.float64)
        r_eff = np.maximum(r_arr, rmin_kpc)
        M     = np.interp(r_eff, r_grid, Menc_msun, left=0.0, right=Mmax)
        v     = np.zeros_like(r_eff, dtype=np.float64)
        sel   = M > 0.0
        v[sel] = np.sqrt(G_KPC_KMS2_PER_MSUN * M[sel] / r_eff[sel])
        if np.ndim(r) == 0:
            return float(v)
        return v

    return vcirc


# ===========================================================================
# 6. Particle selection helpers
# ===========================================================================

def _select_within_radius(p, rap_kpc):
    """Select all particles within rap_kpc (spherical)."""
    r   = p["r"]
    rr  = np.linalg.norm(r, axis=1)
    sel = rr <= float(rap_kpc)

    extra_in  = p.get("extra", {})
    extra_out = {}
    for k, val in extra_in.items():
        if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[0] == r.shape[0]:
            extra_out[k] = val[sel]
        else:
            extra_out[k] = val

    return {
        "r":     r[sel],
        "v":     p["v"][sel],
        "m":     p["m"][sel],
        "extra": extra_out,
        "meta":  {"rap_kpc": float(rap_kpc), "N": int(np.count_nonzero(sel))},
    }


def _select_cold_gas(p_gas, cold_gas_mode="sfr", cold_gas_cuts=None):
    """
    Select cold gas from a gas particle dict.
    Supports cold_gas_mode="sfr" (sfr > 0) or "tnh" (T<Tcut and nH>ncut).
    """
    if p_gas is None or p_gas["r"].shape[0] == 0:
        return {"r": p_gas["r"][:0], "v": p_gas["v"][:0], "m": p_gas["m"][:0],
                "meta": {"n": 0, "reason": "no_gas"}}

    extra = p_gas.get("extra", {})
    mode  = cold_gas_mode.lower()

    if mode == "sfr":
        sfr = extra.get("sfr", None)
        if sfr is None:
            return {"r": p_gas["r"][:0], "v": p_gas["v"][:0], "m": p_gas["m"][:0],
                    "meta": {"n": 0, "reason": "missing_sfr"}}
        if np.asarray(sfr).shape[0] != p_gas["r"].shape[0]:
            return {"r": p_gas["r"][:0], "v": p_gas["v"][:0], "m": p_gas["m"][:0],
                    "meta": {"n": 0, "reason": "sfr_shape_mismatch"}}
        sf_thresh = 0.0 if cold_gas_cuts is None else float(cold_gas_cuts.get("sfr_thresh", 0.0))
        sel = np.asarray(sfr) > sf_thresh

    elif mode in ("tnh", "t_nh", "temp_density"):
        T  = extra.get("T",  None)
        nH = extra.get("nH", None)
        if T is None or nH is None:
            return {"r": p_gas["r"][:0], "v": p_gas["v"][:0], "m": p_gas["m"][:0],
                    "meta": {"n": 0, "reason": "missing_T_or_nH"}}
        Tcut  = 1e4  if cold_gas_cuts is None else float(cold_gas_cuts.get("Tcut",  1e4))
        ncut  = 0.1  if cold_gas_cuts is None else float(cold_gas_cuts.get("nHcut", 0.1))
        sel   = (np.asarray(T) < Tcut) & (np.asarray(nH) > ncut)
    else:
        raise ValueError(f"Unknown cold_gas_mode={cold_gas_mode!r}")

    if not np.any(sel):
        return {"r": p_gas["r"][:0], "v": p_gas["v"][:0], "m": p_gas["m"][:0],
                "meta": {"n": 0, "reason": "no_cold_selected"}}

    return {"r": p_gas["r"][sel], "v": p_gas["v"][sel], "m": p_gas["m"][sel],
            "meta": {"n": int(np.count_nonzero(sel)), "reason": "ok"}}


# ===========================================================================
# 7. Cache
# ===========================================================================

class HaloCache:
    """Lightweight per-session cache for particle arrays and derived quantities."""

    def __init__(self):
        self._particles = {}   # key -> dict(r,v,m,extra)
        self._vcirc     = {}   # key -> callable
        self._axis      = {}   # key -> (zhat, meta)

    def get_particles(self, key):
        return self._particles.get(key)

    def set_particles(self, key, val):
        self._particles[key] = val

    def get_vcirc(self, key):
        return self._vcirc.get(key)

    def set_vcirc(self, key, val):
        self._vcirc[key] = val


# ===========================================================================
# 8. I/O layer  (thesan_python convention: basePath = .../output/)
# ===========================================================================

def _minimal_image(dr, box_phys_kpc):
    """Periodic minimal-image displacement."""
    return dr - float(box_phys_kpc) * np.round(dr / float(box_phys_kpc))


def _load_particles(basePath, snapshot, obj_id, ptype, *,
                    issubhalo,
                    center_phys,   # (3,) physical kpc
                    vbulk,         # (3,) peculiar km/s
                    a, h,
                    box_phys_kpc,
                    mass_table,
                    rmax_kpc=None):
    """
    Load one particle type for a halo/subhalo and return a numpy dict.

    Applies:
      - periodic boundary correction  (minimal image relative to center)
      - velocity bulk subtraction     (peculiar relative velocities)
      - unit conversions              (physical kpc, peculiar km/s, Msun)

    Returns
    -------
    dict with keys: r (N,3) [kpc], v (N,3) [km/s], m (N,) [Msun],
                    extra {"sfr": ...} for gas (ptype=0)
    """
    ptype_name = {0: "gas", 1: "dm", 4: "stars"}[int(ptype)]

    fields = ["Coordinates", "Velocities"]
    if ptype_name == "dm":
        pass    # masses come from MassTable
    else:
        fields.append("Masses")

    sfr = None
    if ptype_name == "gas":
        fields.append("StarFormationRate")

    loader = (ts.snapshot.loadSubhalo if issubhalo
              else ts.snapshot.loadHalo)
    data = loader(basePath, snapshot, int(obj_id), ptype_name, fields=fields)

    if "Coordinates" not in data or data.get("count", 0) == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return {"r": empty, "v": empty, "m": np.empty(0, dtype=np.float64),
                "extra": {}}

    # ---- positions: physical kpc, boundary-corrected ----
    # loadHalo already returns coordinates in physical kpc (applies a/h internally)
    pos = np.asarray(data["Coordinates"], dtype=np.float64)       # (N, 3) physical kpc
    rel = _minimal_image(pos - center_phys[None, :], box_phys_kpc)

    # ---- velocities: peculiar km/s relative to bulk ----
    vel = (np.asarray(data["Velocities"], dtype=np.float64)
           * np.sqrt(float(a))                                     # THESAN: * sqrt(a)
           - vbulk[None, :])                                       # subtract bulk

    # ---- masses: Msun ----
    if ptype_name == "dm":
        mt = float(mass_table[1])
        Mdm = (mt * (1.0e10 / h)) if mt > 0 else 1.9268e7         # Msun
        m = np.full(pos.shape[0], Mdm, dtype=np.float64)
    else:
        m = np.asarray(data.get("Masses", np.zeros(pos.shape[0])),
                       dtype=np.float64) * (1.0e10 / float(h))

    # ---- optional rmax sphere filter ----
    if rmax_kpc is not None:
        rr  = np.linalg.norm(rel, axis=1)
        sel = rr <= float(rmax_kpc)
        rel = rel[sel]
        vel = vel[sel]
        m   = m[sel]
        if ptype_name == "gas" and "StarFormationRate" in data:
            sfr = np.asarray(data["StarFormationRate"], dtype=np.float64)[sel]
    elif ptype_name == "gas" and "StarFormationRate" in data:
        sfr = np.asarray(data["StarFormationRate"], dtype=np.float64)

    extra = {} if sfr is None else {"sfr": sfr}
    return {"r": rel, "v": vel, "m": m, "extra": extra}


def _read_center_vbulk_R200(basePath, snapshot, obj_id, *, issubhalo, a_over_h, a):
    """
    Read center (physical kpc), bulk velocity (peculiar km/s), and R200 (kpc)
    in a single h5py open.  Returns (center_phys, vbulk, R200_kpc).
    R200_kpc is only meaningful for halos (issubhalo=False); returns 0.0 otherwise.
    """
    gcpath = ts.groupcat.gcPath(basePath, snapshot)
    with h5py.File(gcpath, "r") as f:
        if issubhalo:
            center_phys = (np.asarray(f["Subhalo/SubhaloPos"][int(obj_id)], dtype=np.float64)
                           * float(a_over_h))
            vbulk       = np.asarray(f["Subhalo/SubhaloVel"][int(obj_id)], dtype=np.float64)
            R200_kpc    = 0.0
        else:
            center_phys = (np.asarray(f["Group/GroupPos"][int(obj_id)], dtype=np.float64)
                           * float(a_over_h))
            vbulk       = (np.asarray(f["Group/GroupVel"][int(obj_id)], dtype=np.float64)
                           / float(a))
            R200_kpc    = (float(f["Group/Group_R_Crit200"][int(obj_id)])
                           * float(a_over_h))
    return center_phys, vbulk, R200_kpc


# ===========================================================================
# 9. fast_disk_axis  --  FAST WAY TO GET ANGULAR MOMENTUM
# ===========================================================================

def fast_disk_axis(basePath, snapshot, gid, *,
                   rap_kpc=None,
                   rap_mode="min_2Rhalf_0p1R200",
                   Rhalf_kpc=None,
                   issubhalo=False,
                   cold_gas_mode="sfr",
                   cold_gas_cuts=None,
                   nmin_cold=200,
                   nmin_star=200,
                   refine_iter=3,
                   refine_eps_cut=0.7,
                   rmax_factor=2.0,
                   cache=None,
                   verbose=False):
    """
    Fast way to get the disk angular momentum axis for a single halo/subhalo.

    No pynbody is used.  Reads particles with h5py via ts.snapshot, applies
    unit conversions, then finds the disk axis with an iterative eps' refinement:
      1. Seed L from cold gas (sfr>0) if enough particles, else from all stars.
      2. Compute eps' = jz / (Rperp * vcirc) for all stars using an enclosed-
         mass circular velocity profile.
      3. Iterate: recompute L from high-eps' (prograde) stars, repeat.

    Parameters
    ----------
    basePath   : str  -- path to the output/ directory
    snapshot   : int  -- snapshot number
    gid        : int  -- halo (GroupID) or subhalo (SubhaloID) index
    rap_kpc    : float, optional
                 Aperture radius in kpc.  If None, determined from R200 and
                 Rhalf_kpc using rap_mode.
    rap_mode   : str  -- "min_2Rhalf_0p1R200" | "0p1R200"
    Rhalf_kpc  : float, optional
                 Stellar half-mass radius in kpc (for rap_mode).  If None,
                 falls back to 0.1*R200 only.
    issubhalo  : bool -- interpret gid as SubhaloID (True) or GroupID (False)
    cold_gas_mode : "sfr" | "tnh"  -- criterion for cold gas selection
    cold_gas_cuts : dict or None  -- thresholds for cold_gas_mode
    nmin_cold  : int -- minimum cold-gas particles to use cold seed
    nmin_star  : int -- minimum star particles to use star seed
    refine_iter : int -- number of iterative eps' refinement steps
    refine_eps_cut : float -- eps' threshold for prograde star selection
    rmax_factor : float -- read particles within rmax_factor * R200
                           (ignored for subhalos; all subhalo particles read)
    cache      : HaloCache or None -- shared cache to avoid re-reading particles
    verbose    : bool

    Returns
    -------
    zhat : np.ndarray (3,)  -- disk angular momentum unit vector
    meta : dict             -- diagnostics (N counts, eps stats, fractions, etc.)
    """
    if cache is None:
        cache = HaloCache()

    # ---- snapshot scalars ----
    a, h, box_comov, int_scale, mass_table_tuple = _wt._read_a_h_box_intscale(basePath, snapshot)
    a_over_h     = a / h
    box_phys_kpc = box_comov * a_over_h
    mass_table   = list(mass_table_tuple)

    # ---- center, vbulk, R200 from group catalog ----
    center_phys, vbulk, R200_kpc = _read_center_vbulk_R200(
        basePath, snapshot, gid, issubhalo=issubhalo,
        a_over_h=a_over_h, a=a)

    # ---- aperture ----
    meta = {"gid": int(gid), "snap": int(snapshot),
            "issubhalo": bool(issubhalo), "R200_kpc": R200_kpc}

    if rap_kpc is None:
        terms = []
        if Rhalf_kpc is not None:
            terms.append(2.0 * float(Rhalf_kpc))
        if R200_kpc > 0:
            terms.append(0.1 * float(R200_kpc))
        rap_kpc = float(np.min(terms)) if terms else 10.0
        meta["rap_fallback"] = True
    else:
        rap_kpc = float(rap_kpc)
        meta["rap_fallback"] = False

    meta["rap_kpc"] = rap_kpc

    # rmax for particle reads: limit I/O to a sphere (halo mode only)
    rmax_kpc = (float(rmax_factor) * R200_kpc) if (R200_kpc > 0 and not issubhalo) else None

    # ---- load particles (with cache) ----
    def _load_ptype(ptype):
        key = (int(gid), int(ptype), bool(issubhalo))
        got = cache.get_particles(key)
        if got is not None:
            return {"r": got["r"], "v": got["v"], "m": got["m"],
                    "extra": dict(got.get("extra", {}))}

        p = _load_particles(
            basePath, snapshot, gid, ptype,
            issubhalo=issubhalo,
            center_phys=center_phys, vbulk=vbulk,
            a=a, h=h, box_phys_kpc=box_phys_kpc,
            mass_table=mass_table,
            rmax_kpc=rmax_kpc)
        cache.set_particles(key, p)
        return {"r": p["r"], "v": p["v"], "m": p["m"],
                "extra": dict(p.get("extra", {}))}

    p_star = _load_ptype(4)
    p_gas  = _load_ptype(0)
    try:
        p_dm = _load_ptype(1)
    except Exception:
        p_dm = None

    # ---- cut to aperture ----
    star_ap = _select_within_radius(p_star, rap_kpc)
    gas_ap  = _select_within_radius(p_gas,  rap_kpc)
    dm_ap   = (_select_within_radius(p_dm, max(rap_kpc, 2.0 * rap_kpc))
               if p_dm is not None else None)

    # ---- cold gas selection ----
    cold = _select_cold_gas(gas_ap, cold_gas_mode=cold_gas_mode,
                            cold_gas_cuts=cold_gas_cuts)
    meta["N_star_ap"]   = int(star_ap["r"].shape[0])
    meta["N_gas_ap"]    = int(gas_ap["r"].shape[0])
    meta["N_cold_ap"]   = int(cold["r"].shape[0])
    meta["cold_reason"] = cold.get("meta", {}).get("reason", "unknown")

    # ---- seed axis ----
    if meta["N_cold_ap"] >= nmin_cold:
        zhat, nkeep, Lvec = compute_Lhat(cold)
        meta["axis_seed"] = "cold_gas"
        meta["N_seed"]    = nkeep
    elif meta["N_star_ap"] >= nmin_star:
        zhat, nkeep, Lvec = compute_Lhat(star_ap)
        meta["axis_seed"] = "stars"
        meta["N_seed"]    = nkeep
    else:
        meta["axis_seed"]    = "fallback_zhat"
        meta["fail_reason"]  = "insufficient_particles_for_seed"
        return np.array([0.0, 0.0, 1.0]), meta

    meta["L_seed_norm"] = float(_norm(Lvec))
    if meta["L_seed_norm"] <= 0 or not np.isfinite(meta["L_seed_norm"]):
        meta["fail_reason"] = "L_seed_invalid"
        return np.array([0.0, 0.0, 1.0]), meta

    # ---- circular velocity profile (enclosed mass from all components) ----
    parts    = [x for x in (dm_ap, gas_ap, star_ap) if x is not None]
    r_sorted, Menc = build_enclosed_mass_profile(parts, rmax_kpc=2.5 * rap_kpc)
    vcirc           = make_vcirc_callable(r_sorted, Menc, rmin_kpc=0.2)

    # ---- iterative eps' refinement ----
    zhat_iter = zhat.copy()
    for it in range(int(refine_iter)):
        eps, aux = compute_eps_prime(star_ap, zhat_iter, vcirc)
        sel  = eps > float(refine_eps_cut)
        nsel = int(np.count_nonzero(sel))
        meta[f"refine_it{it}_Nsel"] = nsel

        if nsel < nmin_star:
            meta[f"refine_it{it}_stop"] = "too_few_high_eps"
            break

        star_disk = {"r": star_ap["r"][sel],
                     "v": star_ap["v"][sel],
                     "m": star_ap["m"][sel]}
        zhat_new, _, Lvec_new = compute_Lhat(star_disk)

        # sign-align to previous axis (critical for stability)
        if np.dot(zhat_new, zhat_iter) < 0.0:
            zhat_new = -zhat_new

        dth = angle_deg_axis(zhat_iter, zhat_new)
        meta[f"refine_it{it}_dtheta_deg"] = dth
        zhat_iter = zhat_new

        if dth < 5.0:
            meta[f"refine_it{it}_stop"] = "converged"
            break

    # enforce +z convention
    if zhat_iter[2] < 0:
        zhat_iter = -zhat_iter
    meta["zhat"] = zhat_iter.tolist()

    # ---- final eps stats + component fractions ----
    eps, aux = compute_eps_prime(star_ap, zhat_iter, vcirc)
    fr = decompose_components(eps, star_ap["m"], eps_disk=0.7, eps_retro=-0.7)
    meta["fractions"]  = fr
    meta["eps_p16"]    = float(np.percentile(eps, 16))  if eps.size else np.nan
    meta["eps_p50"]    = float(np.percentile(eps, 50))  if eps.size else np.nan
    meta["eps_p84"]    = float(np.percentile(eps, 84))  if eps.size else np.nan
    meta["eps_mean"]   = float(np.average(eps, weights=star_ap["m"])) if eps.size else np.nan
    meta["V_over_sigma"] = compute_V_over_sigma(aux, aux["mass"])

    if verbose:
        print(f"[gid={gid}] Rap={rap_kpc:.2f} kpc  seed={meta['axis_seed']} "
              f"Ncold={meta['N_cold_ap']} Nstar={meta['N_star_ap']} "
              f"f_pro={fr['f_pro']:.3f}  V/sig={meta['V_over_sigma']:.2f}")

    return zhat_iter, meta


# ===========================================================================
# 10. fast_axis_stability  --  ROBUSTNESS CHECK
# ===========================================================================

def fast_axis_stability(basePath, snapshot, gid, apertures_kpc, *,
                        issubhalo=False,
                        cache=None,
                        **axis_kwargs):
    """
    Validate the disk axis robustness by checking how much it changes
    with aperture radius.

    Runs fast_disk_axis for each aperture in `apertures_kpc` using a shared
    particle cache to avoid redundant HDF5 reads.

    Parameters
    ----------
    basePath, snapshot, gid, issubhalo : same as fast_disk_axis
    apertures_kpc : list of float  -- aperture radii to test
    **axis_kwargs : additional keyword arguments forwarded to fast_disk_axis

    Returns
    -------
    dict with:
        dtheta_deg  : (N_ap,) angle [deg] of each axis vs the middle aperture
        zhats       : (N_ap, 3) disk-axis unit vectors
        meta_list   : list of meta dicts from each fast_disk_axis call
        ref_index   : index of the reference (middle) aperture
        apertures_kpc : np.ndarray of the input apertures
    """
    apertures_kpc = [float(x) for x in apertures_kpc]

    if cache is None:
        cache = HaloCache()

    zhats, metas = [], []
    for rap in apertures_kpc:
        z, meta = fast_disk_axis(
            basePath, snapshot, gid,
            rap_kpc=rap,
            issubhalo=issubhalo,
            cache=cache,
            **axis_kwargs)
        zhats.append(z)
        metas.append(meta)

    zhats  = np.asarray(zhats, dtype=np.float64)
    ref_idx = len(apertures_kpc) // 2
    zref    = zhats[ref_idx]
    dtheta  = np.array([angle_deg_axis(z, zref) for z in zhats], dtype=np.float64)

    return {
        "dtheta_deg":   dtheta,
        "zhats":        zhats,
        "meta_list":    metas,
        "ref_index":    ref_idx,
        "apertures_kpc": np.asarray(apertures_kpc, dtype=np.float64),
    }


# ===========================================================================
# 11. pynbody helpers  (kept for projection images)
# ===========================================================================

def pynbody_angmom_axis(r_kpc, v_kms, m, *, enforce_up=True):
    """
    Angular momentum axis using pynbody's ang_mom_vec.
    Accepts plain numpy arrays; builds a minimal in-memory pynbody snapshot.
    Kept for compatibility and for validating the fast path.
    """
    import pynbody

    r = np.asarray(r_kpc, dtype=np.float64)
    v = np.asarray(v_kms, dtype=np.float64)
    m = np.asarray(m,     dtype=np.float64)

    if r.shape[0] == 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    s = pynbody.new(r.shape[0])
    s["pos"]  = pynbody.array.SimArray(r, "kpc")
    s["vel"]  = pynbody.array.SimArray(v, "km s^-1")
    s["mass"] = pynbody.array.SimArray(m, "1")

    js   = pynbody.analysis.angmom.ang_mom_vec(s)
    zhat = np.array(js, dtype=np.float64)
    n    = np.linalg.norm(zhat)
    if not np.isfinite(n) or n == 0.0:
        zhat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        zhat /= n

    if enforce_up and zhat[2] < 0:
        zhat = -zhat
    return zhat


def pynbody_faceon_transform(zhat):
    """
    Rotation matrix (3x3) that rotates zhat to [0,0,1].
    Use gal.transform(trans) to orient a pynbody snapshot face-on.
    """
    import pynbody

    zhat = np.asarray(zhat, dtype=np.float64)
    zhat /= (np.linalg.norm(zhat) + 1e-30)
    trans = pynbody.analysis.angmom.calc_faceon_matrix(zhat)
    return np.array(trans, dtype=np.float64)


def apply_rotation(trans, r, v=None):
    """
    Apply a rotation matrix (3x3) to particle positions r(N,3)
    and optionally velocities v(N,3).
    """
    r  = np.asarray(r,    dtype=np.float64)
    r2 = r @ trans.T
    if v is None:
        return r2
    v  = np.asarray(v,    dtype=np.float64)
    v2 = v @ trans.T
    return r2, v2