import os
import h5py
import numpy as np
import pynbody
import pynbody.filt as filt
import thesan_python as ts
import matplotlib.pyplot as plt
from . import ini_THESAN as ini
from . import write_THESAN as will

# H0 in (km/s)/kpc (because ini.H0 is km/s/Mpc)
H0 = ini.H0 / 1000.0


def recenter(galaxy, cen=(0.0, 0.0, 0.0), vcen=(0.0, 0.0, 0.0)):
    for j, arr in enumerate(["x", "y", "z"]):
        galaxy[arr] -= cen[j]
    for j, arr in enumerate(["vx", "vy", "vz"]):
        galaxy[arr] -= vcen[j]
    return galaxy


def cal_reff(radius, weightfield, width=0.1, massratio=0.5, lim="nolimit"):
    """
    Simple binned half-mass radius estimator.
    radius: array in kpc
    weightfield: masses (Msun)
    """
    if np.size(radius) == 0:
        return 0.0

    rlim = np.max(radius) if lim == "nolimit" else lim
    nbins = int(rlim / width) if rlim > 0 else 1
    nbins = max(nbins, 1)

    hist, bins = np.histogram(radius, bins=nbins, range=[0, rlim], weights=weightfield)

    dex = 0.0
    target = np.sum(weightfield[np.where(radius <= rlim)]) * massratio

    for ih in range(np.size(hist)):
        dex += hist[ih]
        if dex >= target:
            return bins[ih + 1]

    return bins[-1]


def Reff(galaxy):
    """
    Half-mass radius in kpc (pynbody-based).
    """
    pynbody.analysis.halo.center(galaxy, mode="pot")
    total_mass = np.sum(galaxy["mass"].in_units("Msol"))
    r = np.sqrt(galaxy["x"] ** 2 + galaxy["y"] ** 2 + galaxy["z"] ** 2).in_units("kpc")

    # sort by radius
    order = np.argsort(r)
    r_sorted = np.array(r[order])
    m_sorted = np.array(galaxy["mass"].in_units("Msol")[order])
    mass_enclosed = np.cumsum(m_sorted)

    return float(np.interp(total_mass / 2.0, mass_enclosed, r_sorted))


def _angle_deg(u, v):
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return np.inf
    c = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def _make_R_list(R_base, Rmin_hard=2.4, Rmax_hard=30.0):
    R_list = sorted(set([
        0.5 * R_base, 0.7 * R_base, 1.0 * R_base, 1.4 * R_base, 2.0 * R_base,
        5.0, 10.0, 15.0, 20.0, 25.0, 30.0
    ]))
    R_list = [float(R) for R in R_list if (Rmin_hard <= R <= Rmax_hard)]
    return R_list


def _compute_js(galaxy, rmin, rmax, align_with="star", cold_gas_nmin=10):
    """Return angular momentum vector js for selected component(s) within [rmin, rmax]."""
    shell = galaxy[filt.BandPass("r", rmin, rmax)]

    if align_with == "baryon":
        js = pynbody.analysis.angmom.ang_mom_vec(shell.s) + pynbody.analysis.angmom.ang_mom_vec(shell.g)
        return js, {"N_star": len(shell.s), "N_gas": len(shell.g), "N_cold": None}

    if align_with == "gas":
        js = pynbody.analysis.angmom.ang_mom_vec(shell.g)
        return js, {"N_star": 0, "N_gas": len(shell.g), "N_cold": None}

    if align_with == "cold_baryon":
        star_sel = shell.s
        gas_sel  = shell.g

        # sfr field check
        has_sfr = ("sfr" in gas_sel.keys()) or ("sfr" in gas_sel.loadable_keys())
        if not has_sfr:
            js = pynbody.analysis.angmom.ang_mom_vec(star_sel)
            return js, {"N_star": len(star_sel), "N_gas": len(gas_sel), "N_cold": 0, "cold_reason": "no_sfr_field"}

        cold = gas_sel[gas_sel["sfr"] > 0]
        if len(cold) < cold_gas_nmin:
            js = pynbody.analysis.angmom.ang_mom_vec(star_sel)
            return js, {"N_star": len(star_sel), "N_gas": len(gas_sel), "N_cold": len(cold), "cold_reason": "cold_too_few"}

        js = pynbody.analysis.angmom.ang_mom_vec(star_sel) + pynbody.analysis.angmom.ang_mom_vec(cold)
        return js, {"N_star": len(star_sel), "N_gas": len(gas_sel), "N_cold": len(cold), "cold_reason": "ok"}

    # default star
    js = pynbody.analysis.angmom.ang_mom_vec(shell.s)
    return js, {"N_star": len(shell.s), "N_gas": 0, "N_cold": None}


def _extract_particle_arrays(galaxy, align_with="star", cold_gas_nmin=10):
    """
    Extract particle arrays from a pynbody galaxy and pre-sort by radius.

    Returns a dict of pre-sorted cumulative angular-momentum arrays so that
    _js_from_sorted can answer any shell query in O(log N) instead of O(N).
    Call this ONCE before the R-loop in pick_radius_by_axis_plateau.

    Uses raw pynbody array values (no unit conversion) because we only need
    the direction of the angular momentum vector, not its absolute magnitude.
    """
    def _sort_by_r(pos, vel, mass):
        r     = np.linalg.norm(pos, axis=1)              # (N,)
        L     = np.cross(pos, vel) * mass[:, None]        # (N, 3)
        order = np.argsort(r)
        return r[order], np.cumsum(L[order], axis=0)      # sorted r, cumulative L

    data = {}

    # Stars: always needed
    pos_s  = np.asarray(galaxy.s['pos'])
    vel_s  = np.asarray(galaxy.s['vel'])
    mass_s = np.asarray(galaxy.s['mass'])
    data['r_s'], data['L_s_cum'] = _sort_by_r(pos_s, vel_s, mass_s)

    if align_with in ("baryon", "gas"):
        pos_g  = np.asarray(galaxy.g['pos'])
        vel_g  = np.asarray(galaxy.g['vel'])
        mass_g = np.asarray(galaxy.g['mass'])
        data['r_g'], data['L_g_cum'] = _sort_by_r(pos_g, vel_g, mass_g)

    if align_with == "cold_baryon":
        pos_g  = np.asarray(galaxy.g['pos'])
        vel_g  = np.asarray(galaxy.g['vel'])
        mass_g = np.asarray(galaxy.g['mass'])
        has_sfr = ('sfr' in galaxy.g.keys()) or ('sfr' in galaxy.g.loadable_keys())
        data['has_cold'] = has_sfr
        if has_sfr:
            cold_mask = np.asarray(galaxy.g['sfr']) > 0
            data['r_c'], data['L_c_cum'] = _sort_by_r(
                pos_g[cold_mask], vel_g[cold_mask], mass_g[cold_mask]
            )

    return data


def _js_from_sorted(data, rmin, rmax, align_with="star", cold_gas_nmin=10):
    """
    Compute angular momentum vector for shell [rmin, rmax] using pre-sorted arrays.
    Returns (js_vector, meta_dict) with same format as _compute_js.
    O(log N) per call after the one-time O(N log N) sort in _extract_particle_arrays.
    """
    def _shell_L(r_sorted, L_cum, rlo, rhi):
        i_lo = int(np.searchsorted(r_sorted, rlo, side='left'))
        i_hi = int(np.searchsorted(r_sorted, rhi, side='right'))
        if i_hi <= i_lo or len(L_cum) == 0:
            return np.zeros(3), 0
        L_top = L_cum[i_hi - 1]
        L_bot = L_cum[i_lo - 1] if i_lo > 0 else np.zeros(3)
        return L_top - L_bot, i_hi - i_lo

    if align_with == "baryon":
        L_s, N_s = _shell_L(data['r_s'], data['L_s_cum'], rmin, rmax)
        L_g, N_g = _shell_L(data['r_g'], data['L_g_cum'], rmin, rmax)
        return L_s + L_g, {"N_star": N_s, "N_gas": N_g, "N_cold": None}

    if align_with == "gas":
        L_g, N_g = _shell_L(data['r_g'], data['L_g_cum'], rmin, rmax)
        return L_g, {"N_star": 0, "N_gas": N_g, "N_cold": None}

    if align_with == "cold_baryon":
        L_s, N_s = _shell_L(data['r_s'], data['L_s_cum'], rmin, rmax)
        if not data.get('has_cold', False):
            return L_s, {"N_star": N_s, "N_gas": 0, "N_cold": 0, "cold_reason": "no_sfr_field"}
        L_c, N_c = _shell_L(data['r_c'], data['L_c_cum'], rmin, rmax)
        if N_c < cold_gas_nmin:
            return L_s, {"N_star": N_s, "N_gas": 0, "N_cold": N_c, "cold_reason": "cold_too_few"}
        return L_s + L_c, {"N_star": N_s, "N_gas": 0, "N_cold": N_c, "cold_reason": "ok"}

    # default: star
    L_s, N_s = _shell_L(data['r_s'], data['L_s_cum'], rmin, rmax)
    return L_s, {"N_star": N_s, "N_gas": 0, "N_cold": None}


# def pick_radius_by_axis_plateau(
#     galaxy,
#     Rhalf_kpc,
#     R200_kpc,
#     rmin_kpc,
#     align_with="star",
#     theta_tol_deg=5.0,
#     verbose=True):
#     """
#     Choose R_align (kpc) by looking for a plateau where successive jhat(R) change small.
#     Returns: (R_best, js_best, diag_dict)
#     """
#     # base radius
    
#     min_run_len = 3
#     cold_gas_nmin = 10
    
#     R_base = min(2.0 * float(Rhalf_kpc), 0.1 * float(R200_kpc))
#     R_list = sorted(set([
#             0.5*R_base, 1.0*R_base, 1.5*R_base, 2.0*R_base, 2.5*R_base, 3.0*R_base
#             ]))

#     if verbose:
#         print(f"[plateau] Rhalf={Rhalf_kpc:.3f} kpc, R200={R200_kpc:.3f} kpc, rmin={rmin_kpc:.3f} kpc")
#         print(f"[plateau] R_base={R_base:.3f} kpc, candidates={R_list}")

#     jhats = []
#     js_list = []
#     meta_list = []
#     ok = []

#     # compute axes
#     for R in R_list:
#         js, meta = _compute_js(galaxy, rmin_kpc, R, align_with=align_with, cold_gas_nmin=cold_gas_nmin)
#         nrm = np.linalg.norm(js)
#         if not np.isfinite(nrm) or nrm == 0.0:
#             ok.append(False); jhats.append(np.array([np.nan]*3)); js_list.append(js); meta_list.append(meta)
#             continue
#         ok.append(True); jhats.append(js / nrm); js_list.append(js); meta_list.append(meta)

#     # dtheta between consecutive valid points
#     dtheta = [np.inf] * len(R_list)
#     for i in range(1, len(R_list)):
#         if ok[i] and ok[i-1]:
#             dtheta[i] = _angle_deg(jhats[i], jhats[i-1])

#     # find first stable run (length >= min_run_len) among dtheta < tol
#     stable = [False] * len(R_list)
#     for i in range(1, len(R_list)):
#         stable[i] = (dtheta[i] < theta_tol_deg)

#     best_idx = None
#     run = 0
#     for i in range(1, len(R_list)):
#         if stable[i]:
#             run += 1
#             if run >= min_run_len:
#                 best_idx = i - (min_run_len - 1)  # earliest index of this run
#                 break
#         else:
#             run = 0

#     if best_idx is not None and ok[best_idx]:
#         flag = "stable_plateau"
#         idx = best_idx
#     else:
#         # fallback: closest to R_base among ok
#         flag = "no_plateau_fallback"
#         ok_idx = [i for i in range(len(R_list)) if ok[i]]
#         if len(ok_idx) == 0:
#             return np.nan, np.array([np.nan, np.nan, np.nan]), {
#                 "flag": "failed_all_R",
#                 "R_list": R_list,
#                 "dtheta_deg": dtheta,
#                 "ok": ok,
#             }
#         idx = min(ok_idx, key=lambda i: abs(R_list[i] - R_base))

#     R_best = R_list[idx]
#     js_best = js_list[idx]
#     diag = {
#         "flag": flag,
#         "R_base": R_base,
#         "R_best": R_best,
#         "R_list": R_list,
#         "dtheta_deg": dtheta,
#         "ok": ok,
#         "meta_each_R": meta_list,
#         "theta_tol_deg": theta_tol_deg,
#         "min_run_len": min_run_len,
#     }

#     if verbose:
#         print(f"[plateau] pick: R_best={R_best:.3f} kpc, flag={flag}")
#         print(f"[plateau] dtheta_deg={np.array(dtheta)}")

#     return R_best, js_best, diag


def pick_radius_by_axis_plateau(
    galaxy,
    Rhalf_kpc,
    R200_kpc,
    rmin_kpc,
    align_with="star",
    theta_tol_deg=5.0,
    verbose=True
):
    """
    Choose R_align (kpc) by looking for a plateau where jhat(R) is stable.
    Upgraded criteria:
      - adjacent stability: dtheta_adj < theta_tol_deg
      - reference stability: dtheta_ref < ref_tol_deg (ref ~ closest-to-R_base valid point)
      - QC: enough particles (stars; cold gas if requested and actually used)
    Returns: (R_best, js_best, diag_dict)
    """

    # -------------------------
    # hard-coded defaults (no extra function params)
    # -------------------------
    min_run_len   = 3          # consecutive stable steps required
    ref_tol_deg   = 10.0       # reference-axis tolerance
    nstar_min     = 10         # minimal star particles inside [rmin,R]
    cold_gas_nmin = 10         # minimal cold-gas particles if align_with=cold_baryon and used
    # -------------------------

    Rhalf_kpc = float(Rhalf_kpc)
    R200_kpc  = float(R200_kpc)
    rmin_kpc  = float(rmin_kpc)

    # base radius and hard cap to avoid outer-halo "stable but not disk" axis
    R_base = min(2.0 * Rhalf_kpc, 0.1 * R200_kpc)
    R_max  = min(2.0 * R_base,    0.1 * R200_kpc)
    R_min  = max(rmin_kpc + 1e-6, 0.1)  # avoid exactly rmin; also avoid too tiny radius

    # candidates: around R_base + a few absolute kpc anchors for tiny systems
    scaled = [0.5, 0.7, 1.0, 1.4, 2.0]
    anchors = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0]  # will be clipped
    R_list = sorted(set([s * R_base for s in scaled] + anchors))
    R_list = [R for R in R_list if (R_min <= R <= R_max)]
    if len(R_list) == 0:
        # fallback: at least try R_base clipped
        R_list = [min(max(R_base, R_min), R_max)]

    if verbose:
        print(f"[plateau] Rhalf={Rhalf_kpc:.3f} kpc, R200={R200_kpc:.3f} kpc, rmin={rmin_kpc:.3f} kpc")
        print(f"[plateau] R_base={R_base:.3f} kpc, R_min={R_min:.3f} kpc, R_max={R_max:.3f} kpc")
        print(f"[plateau] candidates={R_list}")

    # storage
    jhats = []
    js_list = []
    meta_list = []
    ok = []
    qc = []

    # helper to pull counts safely
    def _get_int(meta, key, default=np.nan):
        if isinstance(meta, dict) and key in meta:
            try:
                return int(meta[key])
            except Exception:
                return default
        return default

    # Pre-sort particle arrays once; each R then costs O(log N) instead of O(N)
    _sorted_data = _extract_particle_arrays(galaxy, align_with=align_with, cold_gas_nmin=cold_gas_nmin)

    # compute axes per R
    for R in R_list:
        js, meta = _js_from_sorted(
            _sorted_data, rmin_kpc, R,
            align_with=align_with,
            cold_gas_nmin=cold_gas_nmin
        )

        js_list.append(js)
        meta_list.append(meta)

        nrm = np.linalg.norm(js)
        if (not np.isfinite(nrm)) or (nrm == 0.0):
            ok.append(False)
            jhats.append(np.array([np.nan, np.nan, np.nan]))
        else:
            ok.append(True)
            jhats.append(js / nrm)

        # QC from meta (counts)
        N_star = _get_int(meta, "N_star", default=np.nan)
        N_cold = _get_int(meta, "N_cold", default=np.nan)

        # whether cold gas was actually used (optional meta flag)
        used_cold = False
        if isinstance(meta, dict):
            used_cold = bool(meta.get("used_cold", False))
            # if meta has "cold_reason", you can also infer used/not-used

        pass_star = (np.isfinite(N_star) and (N_star >= nstar_min))

        if align_with == "cold_baryon" and used_cold:
            pass_cold = (np.isfinite(N_cold) and (N_cold >= cold_gas_nmin))
        else:
            pass_cold = True

        qc.append(bool(pass_star and pass_cold))

    # dtheta between consecutive valid points
    dtheta_adj = [np.inf] * len(R_list)
    for i in range(1, len(R_list)):
        if ok[i] and ok[i-1]:
            dtheta_adj[i] = _angle_deg(jhats[i], jhats[i-1])

    # reference index: valid point closest to R_base
    ok_idx = [i for i in range(len(R_list)) if ok[i]]
    if len(ok_idx) == 0:
        return np.nan, np.array([np.nan, np.nan, np.nan]), {
            "flag": "failed_all_R",
            "R_base": R_base,
            "R_list": R_list,
            "ok": ok,
            "qc": qc,
            "dtheta_adj_deg": dtheta_adj,
        }
    ref_idx = min(ok_idx, key=lambda i: abs(R_list[i] - R_base))

    # dtheta relative to reference axis
    dtheta_ref = [np.inf] * len(R_list)
    for i in range(len(R_list)):
        if ok[i] and ok[ref_idx]:
            dtheta_ref[i] = _angle_deg(jhats[i], jhats[ref_idx])

    # stable condition at each i (i>=1)
    stable = [False] * len(R_list)
    for i in range(1, len(R_list)):
        stable[i] = (dtheta_adj[i] < theta_tol_deg) and (dtheta_ref[i] < ref_tol_deg) and qc[i] and qc[i-1]

    # find first stable run (length>=min_run_len), pick earliest index in that run
    best_idx = None
    run = 0
    for i in range(1, len(R_list)):
        if stable[i]:
            run += 1
            if run >= min_run_len:
                best_idx = i - (min_run_len - 1)
                break
        else:
            run = 0

    if best_idx is not None and ok[best_idx]:
        flag = "stable_plateau"
        idx = best_idx
    else:
        # fallback: closest to R_base among ok & qc; if none qc, use ok only
        flag = "no_plateau_fallback"
        ok_qc_idx = [i for i in ok_idx if qc[i]]
        cand = ok_qc_idx if len(ok_qc_idx) else ok_idx
        idx = min(cand, key=lambda i: abs(R_list[i] - R_base))

    R_best = float(R_list[idx])
    js_best = js_list[idx]

    diag = {
        "flag": flag,
        "R_base": R_base,
        "R_best": R_best,
        "R_min": R_min,
        "R_max": R_max,
        "R_list": R_list,
        "ok": ok,
        "qc": qc,
        "ref_idx": int(ref_idx),
        "theta_tol_deg": float(theta_tol_deg),
        "ref_tol_deg": float(ref_tol_deg),
        "min_run_len": int(min_run_len),
        "nstar_min": int(nstar_min),
        "cold_gas_nmin": int(cold_gas_nmin),
        "dtheta_adj_deg": dtheta_adj,
        "dtheta_ref_deg": dtheta_ref,
        "meta_each_R": meta_list,
    }

    if verbose:
        print(f"[plateau] ref_idx={ref_idx}, R_ref={R_list[ref_idx]:.3f} kpc")
        print(f"[plateau] pick: R_best={R_best:.3f} kpc, flag={flag}")
        print(f"[plateau] dtheta_adj_deg={np.array(dtheta_adj)}")
        print(f"[plateau] dtheta_ref_deg={np.array(dtheta_ref)}")
        print(f"[plateau] qc={np.array(qc, dtype=int)}  (1=pass,0=fail)")

    return R_best, js_best, diag

    
def info(galaxy, centmode="pot", align_with="star",
         radius_align=0.1, rmin=None, haloid=-6, re_override=None,
         auto_align=False, theta_tol_deg=5.0):
    """
    Compute basic galaxy/halo info, virial radius estimate, and a face-on transform.

    radius_align:
      <= 1.0 : fraction of rvir
      >  1.0 : multiple of Reff (stellar half-mass radius)
    """

    # center galaxy
    cen = pynbody.analysis.halo.center(galaxy, mode=centmode, retcen=True)

    # ensure centered
    for j, arr in enumerate(["x", "y", "z"]):
        galaxy[arr] -= cen[j]

    # 用 central 的 re 覆盖（如果给了）
    if re_override is None:
        re = cal_reff(np.array(galaxy.s['r'].in_units('kpc')),
                      np.array(galaxy.s['mass'].in_units('Msol')),
                      massratio=0.5)
    else:
        re = float(re_override)
    
    frac = (
        np.sum(np.array(galaxy.s["mass"][np.where(np.array(galaxy.s["r"].in_units("kpc")) < re)]))
        / np.sum(np.array(galaxy.s["mass"]))
        if np.sum(np.array(galaxy.s["mass"])) > 0
        else np.nan
    )
    
    print(f"Effective radius Reff = {re:.3f} kpc;  M(<Reff)/M* = {frac:.3f}")

    # masses
    mvir = np.sum(galaxy["mass"].in_units("Msol"))
    gasvir = np.sum(galaxy.g["mass"].in_units("Msol"))
    dmvir = np.sum(galaxy.dm["mass"].in_units("Msol"))
    starvir = np.sum(galaxy.s["mass"].in_units("Msol"))

    # virial radius estimate (spherical overdensity 200 * rho_crit)
    rho_crit = 3.0 * H0**2 / (8.0 * np.pi * ini.grav_const)  # Msun/kpc^3
    rvir = (3.0 * mvir / (4.0 * np.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)

    vvir = np.sqrt(ini.grav_const * float(mvir) / float(rvir))
    print(f"rvir = {rvir:.3f} kpc,  mvir = {mvir:.3e} Msol,  vvir = {vvir:.3f} km/s")
    print(f"Stellar mass = {starvir:.3e} Msol")
    print(f"DM mass     = {dmvir:.3e} Msol")
    print(f"Gas mass    = {gasvir:.3e} Msol")


    # bulk velocity (pynbody vel_center)
    try:
        vcen = pynbody.analysis.halo.vel_center(galaxy, retcen=True, cen_size=0.1 * rvir)
        for j, arr in enumerate(["vx", "vy", "vz"]):
            galaxy[arr] -= vcen[j]

        # rmin default: 3*eps if available else 0
        if rmin is None:
            eps_kpc = float(galaxy["eps"].max().in_units("kpc"))
            rmin = 3.0 * eps_kpc if (eps_kpc is not None) else 0.0
            
        if auto_align:
            R_best, js_best, diag = pick_radius_by_axis_plateau(
                                    galaxy,
                                    Rhalf_kpc=re,
                                    R200_kpc=rvir,
                                    rmin_kpc=rmin,
                                    align_with=align_with,
                                    theta_tol_deg=theta_tol_deg,
                                    verbose=True)

            min_run_len = 3
            cold_gas_nmin = 10
            radius_align0 = float(R_best)
            js = js_best
            align_rule = f"auto_plateau(theta<{theta_tol_deg}deg, run>={min_run_len})"
            galaxy.properties["axis_diag"] = diag

            print(f"radius_align0 = {radius_align0:.3f} kpc ({align_rule}), rmin={rmin:.3f} kpc")
            print(f"jhat: {js/np.linalg.norm(js) if np.linalg.norm(js)>0 else js}")

        else:
            # ---- manual behavior (your old behavior) ----
            if radius_align is None:
                radius_align0 = 0.1 * rvir
                align_rule = "0.1*R200"
            else:
                if radius_align <= 1.0:
                    radius_align0 = radius_align * rvir
                    align_rule = f"{radius_align:.3g}*R200"
                else:
                    radius_align0 = radius_align * re
                    align_rule = f"{radius_align:.3g}*Rhalf"

            print(
                f"radius_align0 = {radius_align0:.3f} kpc ({align_rule}), "
                f"Rhalf={re:.3f} kpc, R200~rvir={rvir:.3f} kpc, rmin={rmin:.3f} kpc"
            )

            # angular momentum vector for alignment (unchanged)
            if align_with == "baryon":
                js1 = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].g)
                js2 = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].s)
                js = js1 + js2
                print(f"halo aligned with baryons at {rmin:.3f}<r<{radius_align0:.3f} kpc")

            elif align_with == "cold_baryon":
                star_sel = galaxy[filt.BandPass("r", rmin, radius_align0)].s
                gas_shell = galaxy[filt.BandPass("r", rmin, radius_align0)].g

                if ("sfr" not in gas_shell.keys()) and ("sfr" not in gas_shell.loadable_keys()):
                    print("[WARN] gas has no 'sfr' field; fallback to stars only.")
                    js = pynbody.analysis.angmom.ang_mom_vec(star_sel)
                else:
                    cold_gas = gas_shell[gas_shell["sfr"] > 0]
                    if len(cold_gas) < cold_gas_nmin:
                        print("[WARN] cold gas particles too few; fallback to stars only.")
                        js = pynbody.analysis.angmom.ang_mom_vec(star_sel)
                    else:
                        js_s = pynbody.analysis.angmom.ang_mom_vec(star_sel)
                        js_g = pynbody.analysis.angmom.ang_mom_vec(cold_gas)
                        js = js_s + js_g
                        print(f"halo aligned with stars + cold gas (sfr>0) at {rmin:.3f}<r<{radius_align0:.3f} kpc")

            elif align_with == "gas":
                js = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].g)
                print(f"halo aligned with gas at {rmin:.3f}<r<{radius_align0:.3f} kpc")

            else:
                js = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].s)
                print(f"halo aligned with stars at {rmin:.3f}<r<{radius_align0:.3f} kpc")

    #     # radius_align0 in kpc
    #     if radius_align is None:
    #         # radius_align0 = min(2.0 * re, 0.1 * rvir)
    #         # align_rule = "min(2*Rhalf, 0.1*R200)"
    #         radius_align0 = 0.1*rvir
    #         align_rule = "0.1*R200"
    #     else:
    #         # keep old behavior:
    #         # <=1 : fraction of R200
    #         # >1  : multiple of Rhalf
    #         if radius_align <= 1.0:
    #             radius_align0 = radius_align * rvir
    #             align_rule = f"{radius_align:.3g}*R200"
    #         else:
    #             radius_align0 = radius_align * re
    #             align_rule = f"{radius_align:.3g}*Rhalf"

    #     print(f"radius_align0 = {radius_align0:.3f} kpc  ({align_rule}), "
    #   f"Rhalf={re:.3f} kpc, R200~rvir={rvir:.3f} kpc, rmin={rmin:.3f} kpc")

    #     # angular momentum vector for alignment
    #     if align_with == "baryon":
    #         js1 = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].g)
    #         js2 = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].s)
    #         js = js1 + js2
    #         print(f"halo aligned with baryons at {rmin:.3f}<r<{radius_align0:.3f} kpc")
    #     elif align_with == 'cold_baryon':
    #         # stars in [rmin, radius_align0]
    #         star_sel = galaxy[filt.BandPass('r', rmin, radius_align0)].s

    #         # cold gas: sfr > 0 AND within [rmin, radius_align0]
    #         gas_shell = galaxy[filt.BandPass('r', rmin, radius_align0)].g

    #         if 'sfr' not in gas_shell.loadable_keys() and 'sfr' not in gas_shell.keys():
    #             # 没有 sfr 字段就退化成 baryon 或 star
    #             print("[WARN] gas has no 'sfr' field; fallback to stars only.")
    #             js = pynbody.analysis.angmom.ang_mom_vec(star_sel)
    #         else:
    #             cold_gas = gas_shell[gas_shell['sfr'] > 0]
    #             if len(cold_gas) < 10:
    #                 print("[WARN] cold gas particles too few; fallback to stars only.")
    #                 js = pynbody.analysis.angmom.ang_mom_vec(star_sel)
    #             else:
    #                 js_s = pynbody.analysis.angmom.ang_mom_vec(star_sel)
    #                 js_g = pynbody.analysis.angmom.ang_mom_vec(cold_gas)
    #                 js = js_s + js_g
    #                 print(f"halo aligned with stars + cold gas (sfr>0) at {rmin:.3f}<r<{radius_align0:.3f} kpc")
    #     elif align_with == "gas":
    #         js = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].g)
    #         print(f"halo aligned with gas at {rmin:.3f}<r<{radius_align0:.3f} kpc")
    #     else:
    #         js = pynbody.analysis.angmom.ang_mom_vec(galaxy[filt.BandPass("r", rmin, radius_align0)].s)
    #         print(f"halo aligned with stars at {rmin:.3f}<r<{radius_align0:.3f} kpc")

        jhat = js / np.linalg.norm(js)
        print('jhat:', jhat)

        # Store jhat BEFORE calc_faceon_matrix (which may fail on pynbody units)
        galaxy.properties["jhat"] = jhat

        trans = pynbody.analysis.angmom.calc_faceon_matrix(pynbody.array.SimArray(js))
        print('trans:', trans)

        return cen, vcen, js, trans, rvir, mvir, vvir, starvir, dmvir, gasvir

    except Exception as e:
        print("WARNING: cannot compute vel_center / angmom alignment:", repr(e))
        print(f"Stellar mass: {starvir:.3e} Msol")

        try:
            r_radius = galaxy.s["r"].in_units("kpc")
            r01_dex = np.where(r_radius < 0.1 * rvir)
            r05_dex = np.where(r_radius < 0.5 * rvir)
            r1_dex = np.where(r_radius < rvir)
            print(f"Within 0.1 r_vir ({0.1*rvir:.3f} kpc), there are {np.size(r01_dex)} stellar particles.")
            print(f"Within 0.5 r_vir ({0.5*rvir:.3f} kpc), there are {np.size(r05_dex)} stellar particles.")
            print(f"Within 1.0 r_vir ({1.0*rvir:.3f} kpc), there are {np.size(r1_dex)} stellar particles.")
        except Exception:
            pass

        return cen, np.nan, np.nan, np.nan, rvir, mvir, vvir, starvir, dmvir, gasvir


def ell3D(x, y, z, weights, deprojected=False, rlim="nolimit", usemajor=False):
    """
    3D shape via inertia tensor -> b/a and c/b.
    """
    if rlim != "nolimit":
        dex_lim = np.where(np.sqrt(x**2 + y**2 + z**2) <= rlim)
        x, y, z, weights = x[dex_lim], y[dex_lim], z[dex_lim], weights[dex_lim]

    i11 = np.sum((y**2 + z**2) * weights)
    i22 = np.sum((x**2 + z**2) * weights)
    i33 = np.sum((x**2 + y**2) * weights)
    i12 = np.sum(x * y * weights)
    i13 = np.sum(x * z * weights)
    i23 = np.sum(y * z * weights)

    if deprojected:
        if usemajor:
            i12, i13 = 0.0, 0.0
        else:
            i12, i13, i23 = 0.0, 0.0, 0.0

    tensor = np.array([[i11, i12, i13], [i12, i22, i23], [i13, i23, i33]])
    w, v = np.linalg.eig(tensor)

    # print("The vector:", v)

    if deprojected:
        w_srt = np.zeros(3)
        w_srt[1:] = np.sort(w[:2])
        w_srt[0] = w[2]
    else:
        w_srt = np.sort(w)

    boa = np.sqrt((w_srt[0] + w_srt[2] - w_srt[1]) / (w_srt[1] + w_srt[2] - w_srt[0]))
    cob = np.sqrt((w_srt[0] + w_srt[1] - w_srt[2]) / (w_srt[0] + w_srt[2] - w_srt[1]))

    # print("The moments of inertia:", w_srt)
    # print("b/a:", boa, "c/b:", cob)
    return boa, cob


def krot(galaxy):
    return 0.5 * galaxy.s["vcxy"] ** 2 / galaxy.s["ke"]

def _central_reff_from_group(basePath, snapshot, halo_id):
    """
    Half-stellar-mass radius of the central subhalo of a FoF group.
    Single gc open instead of the previous 3 (gid_to_central_subid +
    loadSingle + loadHeader).  a_over_h comes from the already-cached
    snapshot scalars so no extra snap open either.
    """
    gpath = f"{basePath}/fof_subhalo_tab_{snapshot:03d}.hdf5"
    with h5py.File(gpath, "r") as f:
        first_sub = int(f["Group/GroupFirstSub"][int(halo_id)])
        if first_sub < 0:
            return 0.0
        csub_pos_comov = np.asarray(f["Subhalo/SubhaloPos"][first_sub], dtype=np.float64)  # ckpc/h

    h = 0.6766  # THESAN-XL HubbleParam
    a_over_h, _ = ts.snapshot._snap_scalars_cached(basePath, snapshot)
    center = csub_pos_comov * a_over_h  # physical kpc

    stars = ts.snapshot.loadSubhalo(basePath, snapshot, first_sub, "stars",
                                    fields=["Coordinates", "Masses"])
    if stars.get("count", 0) <= 0:
        return 0.0

    pos = np.asarray(stars["Coordinates"], dtype=np.float64)  # physical kpc
    m   = np.asarray(stars["Masses"],      dtype=np.float64) * (1.0e10 / h)

    r = np.linalg.norm(pos - center[None, :], axis=1)
    return cal_reff(r, m, massratio=0.5)


# -----------------------------
# THESAN-XL deprojection wrappers
# -----------------------------
def deTHESAN_object(obj_id, *, issubhalo=False, centmode="pot", align_with="star", radius_align_max=0.1, radius_align_min=None, deproject=True,
    snapshot=127, basePath="", boundary_correct=True, use_metals=False, auto_align=False):
    """
    Build a pynbody snapshot (tipsy) from THESAN-XL halo/subhalo and optionally deproject to face-on.

    issubhalo=False : interpret obj_id as FOF Group ID (haloID)
    issubhalo=True  : interpret obj_id as Subhalo ID
    """

    re_central = None
    if not issubhalo:
        re_central = _central_reff_from_group(basePath, snapshot, obj_id)

    gal = will.newTS(obj_id, snapshot=snapshot, basePath=basePath, boundary_correct=boundary_correct,
        use_metals=use_metals, issubhalo=issubhalo)

    if not deproject:
        cen = pynbody.analysis.halo.center(gal, mode=centmode, retcen=True)
        for j, arr in enumerate(["x", "y", "z"]):
            gal[arr] -= cen[j]
        return gal

    try:
        cen, vcen, js, trans, rvir, mvir, vvir, starvir, dmvir, gasvir = info(gal, centmode=centmode, align_with=align_with,
            radius_align=radius_align_max, rmin=radius_align_min, haloid=obj_id, re_override=re_central, auto_align=auto_align)
        gal.transform(trans)
        # print("cen:", cen)
        return gal
    except Exception as e:
        print("WARNING:", obj_id, " failed in deprojection!", repr(e))
        return "Failure"


# -----------------------------
# Backward compatible names
# -----------------------------
def deTHESAN_halo(*args, **kwargs):
    # Old name; now points to THESAN-XL path.
    return deTHESAN_object(*args, **kwargs)


def deTHESAN_galaxy(halo_id, **kwargs):
    # Old wrapper that used will.newTS (subhalo-only in older code).
    # For THESAN-XL, treat halo_id as subhalo by default (matches old semantics).
    kwargs.setdefault("issubhalo", True)
    return deTHESAN_object(halo_id, **kwargs)



# axis plateau diagnostic plots
def plot_axis_plateau_diagnostic(galaxy, title_prefix="", show=True, savepath=None):
    """
    Requires galaxy.properties["axis_diag"] from auto_align run.
    Plots:
      1) dtheta_adj and dtheta_ref vs R, with QC markers
      2) N_star / N_cold vs R (log scale)
    """
    if "axis_diag" not in galaxy.properties:
        raise ValueError("No axis_diag found. Run auto-align first and store galaxy.properties['axis_diag'].")

    diag = galaxy.properties["axis_diag"]
    R = np.asarray(diag.get("R_list", []), dtype=float)

    d_adj = np.asarray(diag.get("dtheta_adj_deg", diag.get("dtheta_deg", [])), dtype=float)
    d_ref = np.asarray(diag.get("dtheta_ref_deg", np.full_like(d_adj, np.inf)), dtype=float)

    ok = np.asarray(diag.get("ok", np.ones_like(R, dtype=bool)), dtype=bool)
    qc = np.asarray(diag.get("qc", np.ones_like(R, dtype=bool)), dtype=bool)

    flag = diag.get("flag", "")
    R_best = float(diag.get("R_best", np.nan))
    ref_idx = int(diag.get("ref_idx", -1))
    R_ref = R[ref_idx] if (0 <= ref_idx < len(R)) else np.nan

    meta = diag.get("meta_each_R", [])
    Nstar = np.array([m.get("N_star", np.nan) if isinstance(m, dict) else np.nan for m in meta], dtype=float)
    Ncold = np.array([m.get("N_cold", np.nan) if isinstance(m, dict) else np.nan for m in meta], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # -------- left: angles --------
    ax = axes[0]
    tol = float(diag.get("theta_tol_deg", 5.0))
    ref_tol = float(diag.get("ref_tol_deg", 10.0))

    # plot lines (only where ok)
    ax.plot(R, d_adj, marker="o", label=r"$\Delta\theta_{\rm adj}$")
    ax.plot(R, d_ref, marker="s", label=r"$\Delta\theta_{\rm ref}$")

    ax.axhline(tol, linestyle="--", label=f"adj tol={tol:g}°")
    ax.axhline(ref_tol, linestyle=":", label=f"ref tol={ref_tol:g}°")

    if np.isfinite(R_ref):
        ax.axvline(R_ref, linestyle=":", label=f"R_ref={R_ref:.2f} kpc")
    if np.isfinite(R_best):
        ax.axvline(R_best, linestyle="--", label=f"R_best={R_best:.2f} kpc")

    # QC markers
    # pass: circle edge, fail: x
    for i in range(len(R)):
        if not ok[i]:
            continue
        if qc[i]:
            ax.scatter(R[i], d_adj[i], marker="o")
        else:
            ax.scatter(R[i], d_adj[i], marker="x")

    ax.set_xlabel("R [kpc]")
    ax.set_ylabel("angle [deg]")
    ax.set_title(f"{title_prefix} axis stability (flag={flag})")
    ax.set_ylim(0, 60)
    ax.legend(fontsize=9)

    # -------- right: particle counts --------
    ax = axes[1]
    ax.plot(R, Nstar, marker="o", label="N_star")
    if np.any(np.isfinite(Ncold)):
        ax.plot(R, Ncold, marker="o", label="N_cold(sfr>0)")

    if np.isfinite(R_ref):
        ax.axvline(R_ref, linestyle=":")
    if np.isfinite(R_best):
        ax.axvline(R_best, linestyle="--")

    # optional: show thresholds if present
    nstar_min = diag.get("nstar_min", None)
    cold_min = diag.get("cold_gas_nmin", None)
    if nstar_min is not None:
        ax.axhline(float(nstar_min), linestyle="--", label=f"N_star min={nstar_min}")
    if cold_min is not None and np.any(np.isfinite(Ncold)):
        ax.axhline(float(cold_min), linestyle=":", label=f"N_cold min={cold_min}")

    ax.set_xlabel("R [kpc]")
    ax.set_ylabel("particle counts")
    ax.set_yscale("log")
    ax.set_title(f"{title_prefix} particle counts vs R")
    ax.legend(fontsize=9)

    fig.tight_layout()
    if savepath is not None:
        fig.savefig(savepath, dpi=200)
    if show:
        plt.show()
    return fig



# Surface Density
def _get_component(gal, component="star", cold_gas_cut=("sfr", ">", 0.0), verbose=False):
    """
    Return a pynbody subsnap and a label string.
    component: "star" | "gas" | "cold_gas"
    cold_gas_cut: tuple (field, op, threshold) e.g. ("sfr", ">", 0.0)
    """
    if component == "star":
        p = gal.s
        label = r"\Sigma_\star"
        return p, label

    if component in ("gas", "cold_gas"):
        p = gal.g
        label = r"\Sigma_{\rm gas}"
        if component == "gas":
            return p, label

        # cold_gas
        field, op, thr = cold_gas_cut
        # check field exists
        keys = set(p.keys())
        # loadable_keys() 有时更可靠，但可能触发 lazy load；这里两者都试
        try:
            keys = keys.union(set(p.loadable_keys()))
        except Exception:
            pass

        if field not in keys:
            if verbose:
                print(f"[WARN] gas has no field '{field}', cannot select cold_gas; fallback to all gas.")
            return p, label

        arr = np.asarray(p[field])
        if op == ">":
            sel = arr > thr
        elif op == ">=":
            sel = arr >= thr
        elif op == "<":
            sel = arr < thr
        elif op == "<=":
            sel = arr <= thr
        else:
            raise ValueError("cold_gas_cut op must be one of: >,>=,<,<=")

        p2 = p[sel]
        label = r"\Sigma_{\rm cold\ gas}"
        return p2, label

    raise ValueError("component must be 'star', 'gas', or 'cold_gas'.")


def surface_density_map(gal, view="faceon", component="star",
                        extent_kpc=30.0, npix=600,
                        log10=True, clip=(1, 99.5),
                        cold_gas_cut=("sfr", ">", 0.0),
                        verbose=False):
    """
    Return (img, xedges, yedges, xlabel, ylabel, (vmin,vmax), label)

    Produces Σ in Msun/kpc^2 (linear) or log10 Σ (masked).
    component: 'star' | 'gas' | 'cold_gas'
    view: 'faceon' uses (x,y), 'edgeon' uses (x,z)
    """
    p, sig_label = _get_component(gal, component=component, cold_gas_cut=cold_gas_cut, verbose=verbose)

    if len(p) == 0:
        raise ValueError(f"No particles for component='{component}' in this object.")

    x = np.asarray(p["x"].in_units("kpc"))
    y = np.asarray(p["y"].in_units("kpc"))
    z = np.asarray(p["z"].in_units("kpc"))
    m = np.asarray(p["mass"].in_units("Msol"))

    if view == "faceon":
        X, Y = x, y
        xlabel, ylabel = "x [kpc]", "y [kpc]"
    elif view == "edgeon":
        X, Y = x, z
        xlabel, ylabel = "x [kpc]", "z [kpc]"
    else:
        raise ValueError("view must be 'faceon' or 'edgeon'.")

    rng = [[-extent_kpc, extent_kpc], [-extent_kpc, extent_kpc]]
    H, xedges, yedges = np.histogram2d(X, Y, bins=npix, range=rng, weights=m)

    dx = (2 * extent_kpc) / npix
    dy = (2 * extent_kpc) / npix
    Sigma = H / (dx * dy)  # Msun/kpc^2

    if log10:
        img = np.full_like(Sigma, np.nan, dtype=np.float64)
        mask = Sigma > 0
        img[mask] = np.log10(Sigma[mask])
    else:
        img = Sigma.astype(np.float64)

    finite = np.isfinite(img)
    if np.any(finite):
        vmin = np.percentile(img[finite], clip[0])
        vmax = np.percentile(img[finite], clip[1])
    else:
        vmin, vmax = None, None

    return img.T, xedges, yedges, xlabel, ylabel, (vmin, vmax), sig_label


def plot_projections(gal, component="star",
                     extent_kpc=30.0, npix=600,
                     log10=True, clip=(1, 99.5),
                     cold_gas_cut=("sfr", ">", 0.0),
                     title_prefix="", cmap_name="viridis",
                     show=True, savepath=None, verbose=False):
    """
    Two-panel faceon+edgeon projection for chosen component.
    component: 'star' | 'gas' | 'cold_gas'
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, view in zip(axes, ["faceon", "edgeon"]):
        img, xedges, yedges, xlabel, ylabel, (vmin, vmax), sig_label = surface_density_map(
            gal, view=view, component=component,
            extent_kpc=extent_kpc, npix=npix, log10=log10, clip=clip,
            cold_gas_cut=cold_gas_cut, verbose=verbose
        )

        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="white")  # NaN 背景

        im = ax.imshow(
            img,
            origin="lower",
            extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
            aspect="equal",
            interpolation="nearest",  # 不插值：更“锐”
            vmin=vmin, vmax=vmax,
            cmap=cmap
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title_prefix}{component} - {view}")

        cbar = plt.colorbar(im, ax=ax)
        
        unit = r"[M_\odot\,\mathrm{kpc}^{-2}]"

        if log10:
            cbar.set_label(rf"$\log_{{10}}\,{sig_label}\ {unit}$")
        else:
            cbar.set_label(rf"${sig_label}\ {unit}$")

    fig.tight_layout()
    if savepath is not None:
        fig.savefig(savepath, dpi=200)
    if show:
        plt.show()
    return fig