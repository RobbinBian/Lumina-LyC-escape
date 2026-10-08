#!/usr/bin/env python3
"""
Per-group intrinsic UV (1500A) luminosities and BPASS ionizing rates.

For one snapshot, reads the split-field PartType4 star data (FoF-ordered) and
GroupLenType from the simulation path that defines the catalog gid ordering
(config.get_simpath), assigns stars to FoF groups via the type-4 offsets, and
accumulates for every group:
  L_uv      -- intrinsic monochromatic luminosity at 1500A [erg/s/A]
  Ndot_bpass -- intrinsic H-ionizing photon rate [1/s] (validation column;
                should track the catalog Ndot_int + Ndot_outside)
  n_star    -- number of (non-wind) star particles

Output: {POOL}/catalogs/muv_{snap:03d}.hdf5 with rows for groups hosting
at least one star. M_UV(AB) = -2.5 log10(L_nu,1500) + 51.595 with
L_nu = L_lambda * lambda^2 / c.

Usage: python compute_group_uv_luminosity.py --snap 121
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_simpath, BPASS_FILE, POOL_BASE, SIMPATH_Z_HIGH

H0 = 67.66
OMEGA_M = 0.30964
OMEGA_L = 1.0 - OMEGA_M
HUBBLE = 0.6766
MASS_UNIT_MSUN = 1.0e10 / HUBBLE
C_ANG = 2.9979e18  # speed of light [Angstrom/s]
H_ERG_S = 6.6261e-27
LYMAN_LIMIT_ANG = 911.75
UV_WINDOW = (1450.0, 1550.0)
CHUNK = 50_000_000
OUT_DIR = Path(POOL_BASE) / "catalogs_newgc"

# Gnedin (2014, ApJ 793, 29) Appendix B dust attenuation, applied to the
# 1500A continuum only (2026-08-08, Aaron's request). tau_1500 = sigma_D *
# (Z/Z_sun) * N_eff(z), attenuation = exp(-tau). N_eff ramps from its
# calibrated SMC value at z<=6 to zero at z>=8, so this correction leaves
# z>=8 (most of this paper's redshift range) unchanged.
Z_SUN = 0.0127
SIGMA_D_1500_CM2 = 1.76e-21
N_EFF_MAX_CM2 = 5.0e21


def n_eff_cm2(z: float) -> float:
    return N_EFF_MAX_CM2 * float(np.clip(0.5 * (8.0 - z), 0.0, 1.0))


def cosmic_time_gyr(a: np.ndarray) -> np.ndarray:
    """Age of the universe at scale factor a [Gyr], flat LCDM (matter+Lambda)."""
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    h0_gyr = H0 * 1.022712e-3  # km/s/Mpc -> 1/Gyr
    x = (OMEGA_L / OMEGA_M) ** 0.5 * a**1.5
    return (2.0 / (3.0 * h0_gyr * OMEGA_L**0.5)) * np.arcsinh(x)


def build_bpass_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (log_age_yr, metallicity, L1500 table, Ndot table) per Msun."""
    with h5py.File(BPASS_FILE, "r") as fh:
        age_gyr = np.asarray(fh["age"], dtype=np.float64)
        metallicity = np.asarray(fh["metallicity"], dtype=np.float64)
        wavelength = np.asarray(fh["wavelength"], dtype=np.float64)
        spectra = np.asarray(fh["spectra"], dtype=np.float64)  # (Z, age, lambda)
    uv_sel = (wavelength >= UV_WINDOW[0]) & (wavelength <= UV_WINDOW[1])
    ion_sel = wavelength <= LYMAN_LIMIT_ANG
    l1500 = spectra[:, :, uv_sel].mean(axis=2)  # erg/s/A/Msun
    lam_ion = wavelength[ion_sel]
    ndot = np.trapz(
        spectra[:, :, ion_sel] * lam_ion / (H_ERG_S * C_ANG), lam_ion, axis=2
    )  # photons/s/Msun
    return np.log10(age_gyr * 1.0e9), metallicity, l1500, ndot


def bilinear_lookup(
    log_age: np.ndarray,
    met: np.ndarray,
    grid_log_age: np.ndarray,
    grid_met: np.ndarray,
    table: np.ndarray,
) -> np.ndarray:
    """Bilinear interpolation of table (Z, age) at points, clipped to grid."""
    la = np.clip(log_age, grid_log_age[0], grid_log_age[-1])
    zz = np.clip(met, grid_met[0], grid_met[-1])
    ia = np.clip(np.searchsorted(grid_log_age, la) - 1, 0, grid_log_age.size - 2)
    iz = np.clip(np.searchsorted(grid_met, zz) - 1, 0, grid_met.size - 2)
    fa = (la - grid_log_age[ia]) / (grid_log_age[ia + 1] - grid_log_age[ia])
    fz = (zz - grid_met[iz]) / (grid_met[iz + 1] - grid_met[iz])
    v00 = table[iz, ia]
    v01 = table[iz, ia + 1]
    v10 = table[iz + 1, ia]
    v11 = table[iz + 1, ia + 1]
    return (
        v00 * (1 - fz) * (1 - fa)
        + v01 * (1 - fz) * fa
        + v10 * fz * (1 - fa)
        + v11 * fz * fa
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snap", type=int, required=True)
    parser.add_argument("--simpath", type=str, default=None,
                        help="Override simpath (e.g. a mirror dir for a snap "
                             "with a stale/misaligned shared fof_subhalo_tab)")
    args = parser.parse_args()
    snap = args.snap

    simpath = args.simpath or get_simpath(snap)
    p4_path = Path(simpath) / "PartType4" / f"PartType4_{snap:03d}.hdf5"
    if not p4_path.exists():
        fallback_p4 = Path(SIMPATH_Z_HIGH) / "PartType4" / f"PartType4_{snap:03d}.hdf5"
        if fallback_p4.exists():
            print(f"[fallback] PartType4 not found at {p4_path}; using {fallback_p4}", flush=True)
            p4_path = fallback_p4
    glt_path = Path(simpath) / "Group" / "GroupLenType" / f"GroupLenType_{snap:03d}.hdf5"
    for path in (p4_path, glt_path):
        if not path.exists():
            raise FileNotFoundError(path)

    grid_log_age, grid_met, tab_l1500, tab_ndot = build_bpass_tables()
    print(f"[bpass] L1500 table range {tab_l1500.min():.3e}..{tab_l1500.max():.3e}")

    with h5py.File(glt_path, "r") as fh:
        len4 = np.asarray(fh["GroupLenType"][:, 4], dtype=np.int64)
    n_groups = len4.size
    offsets = np.concatenate([[0], np.cumsum(len4)])
    n_grouped = int(offsets[-1])
    print(f"[groups] {n_groups:,} groups, {n_grouped:,} grouped type-4 particles")

    # snapshot redshift from the group tab header
    tab_path = Path(simpath) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    with h5py.File(tab_path, "r") as fh:
        z_snap = float(fh["Header"].attrs["Redshift"])
    t_now = cosmic_time_gyr(1.0 / (1.0 + z_snap))[0]
    print(f"[snap {snap}] z={z_snap:.4f} t={t_now:.4f} Gyr")
    n_eff = n_eff_cm2(z_snap)
    print(f"[dust] Gnedin+14 N_eff={n_eff:.3e} cm^-2 at z={z_snap:.4f}")

    # interpolation grid for t(a_form)
    a_grid = np.linspace(1.0e-4, 1.0, 4096)
    t_grid = cosmic_time_gyr(a_grid)

    l_uv = np.zeros(n_groups, dtype=np.float64)
    l_uv_dustcorr = np.zeros(n_groups, dtype=np.float64)
    ndot = np.zeros(n_groups, dtype=np.float64)
    n_star = np.zeros(n_groups, dtype=np.int32)

    t0 = time.time()
    with h5py.File(p4_path, "r") as fh:
        ds_a = fh["GFM_StellarFormationTime"]
        ds_m = fh["GFM_InitialMass"]
        ds_z = fh["GFM_Metallicity"]
        n_total = ds_a.shape[0]
        if n_grouped > n_total:
            raise RuntimeError(f"grouped stars {n_grouped} > file rows {n_total}")
        for start in range(0, n_grouped, CHUNK):
            stop = min(start + CHUNK, n_grouped)
            a_form = np.asarray(ds_a[start:stop], dtype=np.float64)
            m_init = np.asarray(ds_m[start:stop], dtype=np.float64) * MASS_UNIT_MSUN
            met = np.asarray(ds_z[start:stop], dtype=np.float64)

            is_star = a_form > 0.0
            age_gyr = t_now - np.interp(a_form, a_grid, t_grid)
            age_gyr = np.clip(age_gyr, 1.0e-4, None)
            log_age = np.log10(age_gyr * 1.0e9)

            l_star = np.where(
                is_star,
                m_init * bilinear_lookup(log_age, met, grid_log_age, grid_met, tab_l1500),
                0.0,
            )
            tau_dust = SIGMA_D_1500_CM2 * (np.clip(met, 0.0, None) / Z_SUN) * n_eff
            l_star_dustcorr = l_star * np.exp(-tau_dust)
            n_star_chunk = is_star.astype(np.int64)
            nd_star = np.where(
                is_star,
                m_init * bilinear_lookup(log_age, met, grid_log_age, grid_met, tab_ndot),
                0.0,
            )

            gidx = np.searchsorted(offsets, np.arange(start, stop), side="right") - 1
            g0, g1 = gidx[0], gidx[-1]
            nbins = g1 - g0 + 1
            rel = gidx - g0
            l_uv[g0 : g1 + 1] += np.bincount(rel, weights=l_star, minlength=nbins)
            l_uv_dustcorr[g0 : g1 + 1] += np.bincount(rel, weights=l_star_dustcorr, minlength=nbins)
            ndot[g0 : g1 + 1] += np.bincount(rel, weights=nd_star, minlength=nbins)
            n_star[g0 : g1 + 1] += np.bincount(rel, weights=n_star_chunk, minlength=nbins).astype(np.int32)
            print(
                f"  [{stop/n_grouped*100:5.1f}%] rows {start:,}..{stop:,} "
                f"({time.time()-t0:6.1f}s)",
                flush=True,
            )

    hosts = np.nonzero(n_star > 0)[0]
    print(f"[result] {hosts.size:,} groups host stars")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = l_uv_dustcorr[hosts] / l_uv[hosts]
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size:
        print(
            f"[dust] group-summed attenuation L_dustcorr/L_int: "
            f"median={np.median(ratio):.4f} p16={np.percentile(ratio, 16):.4f} "
            f"p84={np.percentile(ratio, 84):.4f}",
            flush=True,
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"muv_{snap:03d}.hdf5"
    with h5py.File(out_path, "w") as fh:
        fh.attrs["Redshift"] = z_snap
        fh.attrs["snap"] = snap
        fh.attrs["simpath"] = str(simpath)
        fh.attrs["parttype4_path"] = str(p4_path)
        fh.attrs["grouplentype_path"] = str(glt_path)
        fh.attrs["uv_window_ang"] = UV_WINDOW
        fh.attrs["description"] = (
            "Per-FoF-group intrinsic BPASS 1500A luminosity [erg/s/A], "
            "dust-attenuated 1500A luminosity (Gnedin+14 Appendix B), "
            "ionizing photon rate [1/s], and star counts (winds excluded). "
            "gid indexes the FoF catalog at simpath."
        )
        fh.attrs["dust_correction"] = "Gnedin2014design Appendix B, applied to L_uv_1500 only"
        fh.attrs["dust_Z_sun"] = Z_SUN
        fh.attrs["dust_sigma_D_1500_cm2"] = SIGMA_D_1500_CM2
        fh.attrs["dust_N_eff_max_cm2"] = N_EFF_MAX_CM2
        fh.attrs["dust_N_eff_used_cm2"] = n_eff
        fh.create_dataset("gid", data=hosts.astype(np.int64), compression="gzip")
        fh.create_dataset("L_uv_1500", data=l_uv[hosts], compression="gzip")
        fh.create_dataset("L_uv_1500_dustcorr", data=l_uv_dustcorr[hosts], compression="gzip")
        fh.create_dataset("Ndot_bpass", data=ndot[hosts], compression="gzip")
        fh.create_dataset("n_star", data=n_star[hosts], compression="gzip")
    print(f"[saved] {out_path} ({time.time()-t0:.1f}s total)")


if __name__ == "__main__":
    main()
