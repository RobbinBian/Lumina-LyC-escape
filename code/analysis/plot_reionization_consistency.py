#!/usr/bin/env python3
"""
Reionization self-consistency check from the post-processed LyC budget (fig15).

Integrates the Madau-style volume-filling equation
    dQ/dt = ndot_esc / <n_H> - Q / t_rec
using the cached global escaped emissivity (birth-cloud and outside-star
corrected), and accumulates the Thomson optical depth tau(<z). Compared against
the Planck 2018 tau constraint and canonical neutral-fraction measurements.

The birth-cloud factor f_esc_cloud = 0.18 entering ndot_esc was calibrated in
the on-the-fly Lumina run to reproduce the observed reionization history, so
this figure closes the loop on whether the post-processed photon budget
reproduces a consistent history.
"""

from __future__ import annotations

import sys
import json
import hashlib
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FixedLocator, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _build_rhd_electron_history import CACHE as RHD_CACHE, load_history as load_rhd_history

ROOT = Path(__file__).resolve().parents[2]
LUMINA_TAU_TABLE = ROOT / "data" / "reference" / "lumina_tau_cmb_smith2026.txt"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
# 2026-07-25: dust-free is now the paper default, so the dust-free emissivity
# cache takes precedence (later entries win in load_emissivity). The dtm caches
# stay listed as a fallback for snapshots the dust-free rebuild has not reached
# yet -- check the printed table if tau looks off.
# load_emissivity() walks reversed(EMIS_CACHES) and lets later entries
# overwrite, so the FIRST entry here has the highest precedence. Dust-free
# first (paper default since 2026-07-25); the dtm caches remain as a fallback
# for snapshots the dust-free rebuild has not reached yet.
# Keep the leading entry in step with CACHE/THESAN_BINS_CACHE in
# plot_global_emissivity_overview.py. The v1 entries stay only as a fallback for
# snapshots the current cache no longer carries. v7 (2026-08-10) actually
# changes numbers relative to v6/v5: 102/106 are back in EXCLUDED_SNAPS's
# complement after the 2026-08-09 pat-campaign re-merge, so this is not a
# no-op bump like v5 was.
EMIS_CACHES = (
    CACHE_DIR / "global_emissivity_overview_no086_parttype4mstar_v7_thesanbins_dustfree.npz",
    CACHE_DIR / "global_emissivity_overview_no086_parttype4mstar_v1_thesanbins_dustfree.npz",
    CACHE_DIR / "global_emissivity_overview_no086_parttype4mstar_v1_dustfree.npz",
    CACHE_DIR / "global_emissivity_overview_no086_parttype4mstar_v1.npz",
    CACHE_DIR / "global_emissivity_overview_v7.npz",
)

# Cosmology (Lumina / Planck 2018)
H0 = 67.66  # km/s/Mpc
OMEGA_M = 0.30964
OMEGA_L = 1.0 - OMEGA_M
OMEGA_B = 0.04897
X_H = 0.76
Y_HE = 0.24

# Constants (cgs)
MPC_CM = 3.0857e24
M_H = 1.6726e-24
SIGMA_T = 6.6524e-25
C_LIGHT = 2.9979e10
G_NEWTON = 6.674e-8
ALPHA_B = 2.59e-13  # case-B at 1e4 K [cm^3/s]

PLANCK_TAU = 0.0544
PLANCK_TAU_ERR = 0.0073
Z_TAU_LOW = 3.0
Z_TAU_MAX = 30.0

# Canonical neutral-fraction constraints (z, x_HI, err_lo, err_hi, label, limit)
XHI_POINTS = [
    (5.9, 0.06, 0.05, 0.05, "McGreer+15", "upper"),
    (7.09, 0.48, 0.26, 0.26, "Davies+18", "point"),
    (7.54, 0.60, 0.23, 0.20, "Davies+18", "point"),
    (7.0, 0.59, 0.15, 0.11, "Mason+18", "point"),
]


def load_tabulated_tau(path: Path = LUMINA_TAU_TABLE) -> dict[str, np.ndarray]:
    """Read the supplied cumulative optical depth without rescaling."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 2 or data.shape[0] < 2:
        raise ValueError("Optical-depth table requires at least two z, tau rows.")
    z, tau = data.T
    if (not np.isfinite(data).all() or z[0] != 0 or tau[0] != 0
            or np.any(np.diff(z) <= 0) or np.any(np.diff(tau) < 0)):
        raise ValueError("Expected finite, increasing z and nondecreasing tau starting at (0, 0).")
    return {"z": z, "tau": tau}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            # Matched to fig01c, which is the same 3.4 in wide at
            # \columnwidth, so equal point sizes render equal on the page.
            "font.size": 11.9,
            "axes.labelsize": 12.9,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 10.0,
            "axes.linewidth": 0.95,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


# Snapshots absent from the overview cache but present as catalogs.  snap 24
# (z=15.02) matters here twice over: without it the emissivity curve stops at
# z=11.9 while the axis runs to 16, and the tau integration replaces real data
# with a log-linear extrapolation over its entire z>12 tail.
# snap 66 is in catalogs_newgc and in the v7_dustfree overview cache, but not
# in the thesanbins cache this script prefers, so it is reduced from the
# catalog here like snap 24 rather than switching cache lineages mid-figure.
EXTRA_SNAPS = (24, 66)
# 2026-08-19: 102 REMOVED from this set. It is at z=5.73, not on the z<4.75
# branch this comment describes, and its catalogue is complete (25.83M rows,
# largest contiguous gid gap 180k against 131k for 097 and 236k for 111, and a
# 1e8-1e9 Msun share of 8.5% sitting between 097's 9.0% and 111's 6.9%).
# 126/136 stay provisional. snap136 is missing ~28 per cent of the intrinsic
# budget, and both come from the continuation run with an imposed uniform UVB
# plus self-shielding rather than the coupled transport, so they are drawn as
# open symbols (lower bounds) and the Becker & Bolton comparison leans on
# z=4.75.
# 2026-08-27: dropped from the figure entirely rather than drawn as open
# symbols. They are not in catalogs_newgc: they come from the continuation run
# with an imposed uniform UVB plus self-shielding, a different tree from the
# 15 snapshots this figure now uses.
PROVISIONAL_SNAPS: set[int] = set()
DROPPED_BRANCH_SNAPS = {126, 136}
# 2026-08-19: EMPTIED. Every reason recorded here has expired.
# 106 was excluded because "its catalog was deleted on 2026-07-22 for a full
# rebuild and no longer exists on disk". It exists, 27,259,897 rows, rebuilt
# and promoted 2026-08-17.
# 074/111 were excluded for a CROSSED group-catalogue vintage, measured then as
# 25.31% and 34.98% of their Ndot_int>0 rows sitting on groups with
# GroupLenType[:,4]==0. _diag_vintage_crossing.py re-run against catalogs_newgc
# now reads 0.00% for both, on every one of the 14 snapshots, with M_200
# bit-identical to Group_M_Crit200[gid]. The crossing is gone.
# Re-including 074/111 moves the numbers the old comment recorded for their
# removal, so the z_mid and tau values quoted in main.tex need re-checking
# against the new summary.
DROP_SNAPS: set[int] = set(DROPPED_BRANCH_SNAPS)


def reduce_catalog_emissivity(snap: int) -> tuple[float, float]:
    """(z, ndot_esc) for one snapshot, mirroring the overview reduction
    (Ndot_int * clipped f_esc + Ndot_outside, times the birth-cloud factor,
    plus the outside_only corr layer which already carries that factor)."""
    import h5py
    from plot_global_emissivity_overview import (
        CATALOG_DIR, F_ESC_CLOUD, VARIANT, box_volume_cmpc3,
    )
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5", "r") as handle:
        z = float(handle.attrs["Redshift"])
        volume = box_volume_cmpc3(handle)
        ndot = np.asarray(handle["Ndot_int"][:], dtype=np.float64)
        fesc = np.asarray(handle["f_esc"][:], dtype=np.float64)
        if "Ndot_outside" in handle:
            out = np.asarray(handle["Ndot_outside"][:], dtype=np.float64)
            out = np.where(np.isfinite(out) & (out > 0.0), out, 0.0)
        else:
            out = np.zeros_like(ndot)
        valid = np.isfinite(ndot + out) & ((ndot + out) > 0.0) & np.isfinite(fesc)
        total = float(np.sum(F_ESC_CLOUD * (ndot[valid] * np.clip(fesc[valid], 0, 1) + out[valid])))
        if "outside_only" in handle:
            oo_i = np.asarray(handle["outside_only"]["Ndot_int_corr"][:], dtype=np.float64)
            oo_e = np.asarray(handle["outside_only"]["Ndot_esc_corr"][:], dtype=np.float64)
            ok = np.isfinite(oo_i) & (oo_i > 0.0) & np.isfinite(oo_e)
            total += float(np.sum(oo_e[ok]))
    return z, total / volume


TABLE_CACHE = CACHE_DIR / "fig15_emissivity_table.npz"


def load_emissivity() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Union of cached snapshots (newer cache preferred): z, ndot_esc [s^-1 cMpc^-3].

    Cached to an npz keyed by EXTRA_SNAPS and DROP_SNAPS, the two things that
    change which snapshots end up in the table, so that a cosmetic edit does
    not reread a catalog for every extra snapshot.
    """
    # Include the actual input reductions so a catalog-budget rebuild invalidates this table.
    source_key = json.dumps([(str(p), p.stat().st_mtime_ns, p.stat().st_size)
                             for p in EMIS_CACHES if p.exists()])
    if TABLE_CACHE.exists():
        with np.load(TABLE_CACHE) as c:
            if ("source_key" in c and str(c["source_key"]) == source_key
                    and tuple(c["extra"]) == tuple(sorted(EXTRA_SNAPS))
                    and tuple(c["drop"]) == tuple(sorted(DROP_SNAPS))):
                return c["z"], c["ndot"], c["prov"]
            print("[cache] emissivity table key changed, rebuilding", flush=True)
    rows: dict[int, tuple[float, float]] = {}
    for cache in reversed(EMIS_CACHES):  # older first, newer overwrites
        if not cache.exists():
            continue
        d = np.load(cache, allow_pickle=True)
        for snap, z, esc, vol in zip(d["snap"], d["z"], d["total_esc"], d["volume"]):
            # 2026-08-19: the 086 skip is gone. "Pending clean rerun" refers to
            # the newgc rebuild, which is done (19,005,200 rows) and clears
            # _diag_vintage_crossing.py at 0.00%. Its other stated defect, a
            # missing Ndot_outside dataset, is also gone, _diag_gid_gaps.py
            # finds the field present in all 14 snapshots.
            if int(snap) in DROP_SNAPS:
                continue
            rows[int(snap)] = (float(z), float(esc) / float(vol))
    snap_of = {}
    for snap, (zz, nn) in rows.items():
        snap_of[zz] = snap
    for snap in EXTRA_SNAPS:
        if snap not in rows:
            zz, nn = reduce_catalog_emissivity(snap)
            rows[snap] = (zz, nn)
            snap_of[zz] = snap
    data = np.array(sorted(rows.values(), key=lambda t: t[0]))
    provisional = np.array([snap_of[zz] in PROVISIONAL_SNAPS for zz in data[:, 0]])
    TABLE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TABLE_CACHE, z=data[:, 0], ndot=data[:, 1], prov=provisional,
             extra=np.array(sorted(EXTRA_SNAPS)),
             drop=np.array(sorted(DROP_SNAPS), dtype=int), source_key=source_key)
    return data[:, 0], data[:, 1], provisional


def hubble(z: np.ndarray) -> np.ndarray:
    """H(z) in 1/s."""
    return H0 * 1.0e5 / MPC_CM * np.sqrt(OMEGA_M * (1 + z) ** 3 + OMEGA_L)


def clumping(z: np.ndarray, model: str) -> np.ndarray:
    if model == "shull12":
        return 2.9 * ((1 + z) / 6.0) ** -1.1
    return np.full_like(np.asarray(z, dtype=float), float(model))


def integrate_history(z_tab, log_ndot_tab, clump_model, z_start=20.0, z_end=4.0, nstep=16000):
    """Integrate dQ/dt with log-linear interpolation/extrapolation of ndot(z)."""
    rho_crit = 3.0 * (H0 * 1.0e5 / MPC_CM) ** 2 / (8.0 * np.pi * G_NEWTON)
    n_h = X_H * OMEGA_B * rho_crit / M_H  # comoving cm^-3
    n_h_cmpc = n_h * MPC_CM**3  # per cMpc^3

    zs = np.linspace(z_start, z_end, nstep)
    q = np.zeros_like(zs)

    def ndot_of_z(z):
        if z >= z_tab[-1]:
            slope = (log_ndot_tab[-1] - log_ndot_tab[-2]) / (z_tab[-1] - z_tab[-2])
            return 10 ** (log_ndot_tab[-1] + (z - z_tab[-1]) * slope)
        if z <= z_tab[0]:
            return 10 ** log_ndot_tab[0]
        return 10 ** np.interp(z, z_tab, log_ndot_tab)

    for i in range(1, nstep):
        z0, z1 = zs[i - 1], zs[i]
        zm = 0.5 * (z0 + z1)
        dt = (z0 - z1) / ((1 + zm) * hubble(np.array([zm]))[0])
        c_hii = clumping(np.array([zm]), clump_model)[0]
        n_h_phys = n_h * (1 + zm) ** 3
        t_rec = 1.0 / (c_hii * ALPHA_B * (1.0 + Y_HE / (4.0 * X_H)) * n_h_phys)
        dq = ndot_of_z(zm) / n_h_cmpc * dt - q[i - 1] / t_rec * dt
        q[i] = min(q[i - 1] + dq, 1.0)
    return zs, q, n_h


def thomson_tau(zs, q, n_h):
    """Homogeneous HII/HeII history, with fully ionized H/He below z=3."""
    order = np.argsort(zs)
    z_asc, q_asc = zs[order], q[order]
    z_input = np.unique(np.r_[Z_TAU_LOW, z_asc, Z_TAU_MAX])
    q_input = np.interp(z_input, z_asc, q_asc, left=1.0, right=0.0)
    ne_comoving = q_input * n_h * (1.0 + Y_HE / (4.0 * X_H))
    return rhd_thomson_tau(z_input, ne_comoving, n_h)


def rhd_thomson_tau(zs, ne_comoving, n_h, nstep=16000):
    """Integrate the measured mean electron density, including simulated helium.

    Following Smith et al. (2026), measured abundances are used above z=3
    and HII/HeIII below it. The two integrals meet at z=3 without averaging
    across the change in prescription. Hold the earliest measured comoving
    density constant over the short unsampled interval ending at z=30.
    """
    zs = np.asarray(zs, dtype=float)
    ne_comoving = np.asarray(ne_comoving, dtype=float)
    if (zs.ndim != 1 or zs.size < 2 or zs.shape != ne_comoving.shape
            or not np.all(np.isfinite(zs)) or not np.all(np.isfinite(ne_comoving))
            or np.any(ne_comoving < 0)):
        raise ValueError("Invalid RHD electron history")
    order = np.argsort(zs)
    zs, ne_comoving = zs[order], ne_comoving[order]
    if zs[0] > Z_TAU_LOW or zs[-1] <= Z_TAU_LOW or np.any(np.diff(zs) <= 0):
        raise ValueError("Electron history must have distinct redshifts bracketing z=3")
    if not np.isfinite(n_h) or n_h <= 0:
        raise ValueError("Mean hydrogen density must be finite and positive")
    z_high = np.unique(np.concatenate([
        np.linspace(Z_TAU_LOW, Z_TAU_MAX, nstep), zs[(zs >= Z_TAU_LOW) & (zs <= Z_TAU_MAX)],
    ]))
    helium_abundance = Y_HE / (4 * X_H)
    z_low = np.linspace(0, Z_TAU_LOW, 400)
    # Exact integral for a fully ionized gas in the adopted flat LCDM cosmology.
    h0 = H0 * 1e5 / MPC_CM
    low_tau = (SIGMA_T * C_LIGHT * n_h * (1 + 2 * helium_abundance)
               * 2 * (hubble(z_low) - hubble(0)) / (3 * OMEGA_M * h0**2))
    ne_high = np.interp(z_high, zs, ne_comoving)
    integrand = SIGMA_T * C_LIGHT * ne_high * (1 + z_high) ** 2 / hubble(z_high)
    high_tau = np.r_[0.0, np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(z_high))]
    return np.r_[z_low[:-1], z_high], np.r_[low_tau[:-1], low_tau[-1] + high_tau]


def main() -> None:
    setup_style()
    z_tab, ndot_tab, prov_tab = load_emissivity()
    print("Emissivity table (z, ndot_esc):")
    for z, n in zip(z_tab, ndot_tab):
        print(f"  z={z:6.3f}  {n:.3e}")
    log_tab = np.log10(ndot_tab)

    # Match fig01b's redshift spacing: plot against negative cosmic age.
    # This is a display transform; the reionization integration is unchanged.
    from plot_global_emissivity_overview import cosmic_time_gyr, read_plot_cosmology
    omega_m, omega_l, h = read_plot_cosmology(121)

    def x_from_z(z):
        return -cosmic_time_gyr(z, omega_m=omega_m, omega_l=omega_l, h=h)

    results = {}
    summary = {}
    for model, label in (("shull12", r"$C_{\rm HII}(z)$ (Shull+12)"), ("3", r"$C_{\rm HII}=3$")):
        zs, q, n_h = integrate_history(z_tab, log_tab, model)
        z_full, tau = thomson_tau(zs, q, n_h)
        results[model] = (zs, q, z_full, tau, label)
        z_mid = np.interp(0.5, q, zs)
        try:
            z_end = zs[np.argmax(q >= 0.999)]
        except ValueError:
            z_end = np.nan
        print(
            f"[{model:8s}] z_mid={z_mid:.2f} z(Q=0.999)={z_end:.2f} "
            f"tau={tau[-1]:.4f} (Planck {PLANCK_TAU}+-{PLANCK_TAU_ERR})"
        )
        summary[model] = dict(z_mid=float(z_mid), z_999=float(z_end), tau=float(tau[-1]))

    measured = load_rhd_history()
    rz = measured["redshift"]
    rq = measured["q_hii_volume"]
    order = np.argsort(rz)
    rz, rq = rz[order], rq[order]
    reference = load_tabulated_tau()
    rz_tau, rtau = reference["z"], reference["tau"]
    tau_at_catalog = np.interp(z_tab, rz_tau, rtau)
    tau_covered = (z_tab >= rz_tau[0]) & (z_tab <= rz_tau[-1])
    summary["parent_rhd"] = {
        "source": str(RHD_CACHE.relative_to(ROOT)),
        "z_mid": float(np.interp(0.5, rq[::-1], rz[::-1])),
        "tau": float(rtau[-1]),
        "tau_source": str(LUMINA_TAU_TABLE.relative_to(ROOT)),
        "tau_source_sha256": hashlib.sha256(LUMINA_TAU_TABLE.read_bytes()).hexdigest(),
        "tau_total_source": "Terminal value of the author-supplied cumulative table",
        "tau_at_catalog_z": [float(t) if ok else None for t, ok in zip(tau_at_catalog, tau_covered)],
        "tabulated_tau_z_range": [float(rz_tau[0]), float(rz_tau[-1])],
        "tau_at_last_tabulated_z": float(rtau[-1]),
        "reference": "Smith et al. (2026), arXiv:2605.18939, global mass-weighted history",
        "amplitude_rescaled": False,
        "xhi_at_catalog_z": [float(x) for x in 1.0 - np.interp(z_tab, rz, rq)],
        "z": z_tab.tolist(),
    }
    print(f"[RHD] z_mid={summary['parent_rhd']['z_mid']:.4f}, supplied tau={rtau[-1]:.10f}")
    for model, (zs, q, _, _, _) in results.items():
        summary[model]["xhi_at_catalog_z"] = (1.0 - np.interp(z_tab, zs[::-1], q[::-1])).tolist()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fig15_reionization_consistency_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Flush stack: constrained_layout keeps a gap it will not give up, so the
    # margins are set explicitly and the gridspec asked for none.
    fig, (ax_q, ax_tau) = plt.subplots(
        2, 1, figsize=(3.42, 4.9), sharex=True, gridspec_kw={"hspace": 0.0}
    )
    fig.subplots_adjust(left=0.181, right=0.980, top=0.99, bottom=0.10)

    colors = {"shull12": "#0072B2", "3": "#D55E00"}
    for model, (zs, q, z_full, tau, label) in results.items():
        ax_q.plot(x_from_z(zs), 1.0 - q, color=colors[model], lw=1.1, label=label)
        ax_tau.plot(x_from_z(z_full), tau, color=colors[model], lw=1.1)

    rhd_range = (rz >= z_tab.min()) & (rz <= z_tab.max())
    ax_q.plot(x_from_z(rz[rhd_range]), 1.0-rq[rhd_range], color="0.12", lw=1.3,
              ls="--", label="Lumina RHD", zorder=4)
    ax_tau.plot(x_from_z(rz_tau), rtau, color="0.12", lw=1.3, ls="--", zorder=4)

    for z, x, elo, ehi, label, kind in XHI_POINTS:
        if kind == "upper":
            ax_q.errorbar(x_from_z(z), x, yerr=[[0.0], [ehi]], fmt="v", ms=3.5, color="0.25",
                          elinewidth=0.7, capsize=1.5)
        else:
            ax_q.errorbar(x_from_z(z), x, yerr=[[elo], [ehi]], fmt="o", ms=2.8, color="0.25",
                          elinewidth=0.7, capsize=1.5)
    ax_q.errorbar([], [], fmt="o", ms=2.8, color="0.25", label="QSO/LAE\nconstraints")

    ax_q.set_ylabel(r"$x_{\rm HI}$", rotation=90, va="center")
    ax_q.set_ylim(-0.02, 1.02)
    ax_q.legend(loc="upper left", handlelength=1.2, handletextpad=0.5)

    ax_tau.axhspan(PLANCK_TAU - PLANCK_TAU_ERR, PLANCK_TAU + PLANCK_TAU_ERR,
                   color="0.85", zorder=0)
    ax_tau.axhline(PLANCK_TAU, color="0.55", lw=0.7, ls="--",
                   label=r"Planck 2018 $\tau$")
    ax_tau.set_xlabel("Redshift")
    ax_tau.set_ylabel(r"$\tau_{\rm CMB}$", rotation=90, va="center")
    ax_tau.set_xlim(x_from_z(4.75), x_from_z(15.6))
    # Omit the unused optical-depth range below 0.018.
    ax_tau.set_ylim(0.018, 0.064)
    ax_tau.legend(loc="lower right")

    # Keep all vertical labels centered on the same page-space column.
    for ax in (ax_q, ax_tau):
        ax.yaxis.set_label_coords(-0.19, 0.5)

    z_major = np.array([5, 6, 7, 8, 10, 12, 15], dtype=float)
    z_minor = np.arange(5.0, 15.6, 0.5)
    z_minor = z_minor[~np.isin(z_minor, z_major)]
    ax_tau.set_xticks(x_from_z(z_major), labels=[f"{z:.0f}" for z in z_major])
    ax_tau.xaxis.set_minor_locator(FixedLocator(x_from_z(z_minor)))
    for ax in (ax_q, ax_tau):
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    time_axis = ax_q.secondary_xaxis("top", functions=(lambda x: -x, lambda t: -t))
    time_axis.set_xlabel("Time  [Gyr]", labelpad=3.0)
    # Match the reference's time ticks over the displayed redshift range.
    time_major = np.arange(0.4, 1.21, 0.2)
    time_axis.set_xticks(time_major, labels=[f"{t:.1f}" for t in time_major])
    time_axis.xaxis.set_minor_locator(MultipleLocator(0.1))
    time_axis.tick_params(which="both", direction="in", pad=2.0)
    ax_q.tick_params(which="both", top=False)

    from lyc_plot_style import compact_figure_bbox
    export_bbox = compact_figure_bbox(fig)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig15_reionization_consistency.{ext}"
        fig.savefig(out, bbox_inches=export_bbox, pad_inches=0)
        import shutil
        shutil.copy2(out, ROOT / "text" / "fig" / out.name)
        print(f"[saved, synced] {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
