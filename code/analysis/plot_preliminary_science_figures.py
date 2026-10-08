#!/usr/bin/env python3
"""
Preliminary Lumina LyC science figures.

Outputs four self-contained diagnostics:

  1. Massive/rare source takeover of the escaped-photon budget.
  2. Dust suppression as a function of redshift and halo mass.
  3. Per-star age origin of intrinsic and escaped photons.
  4. THESAN-scale subbox variance using FoF GroupPos.

All escaped photon rates include the fixed birth-cloud factor used elsewhere in
this project.  The COLT catalog f_esc is the halo/CGM transport factor.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize


PROJECT_DIR = "/home/yuanbian/project/LyC"
CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUTDIR = os.path.join(PROJECT_DIR, "figures", "prelim_science")

SCALAR_CACHE = os.path.join(OUTDIR, "prelim_scalar_stats_no086_v1.npz")
STAR_CACHE = os.path.join(OUTDIR, "prelim_star_age_stats_no086_v1.npz")
ENV_CACHE = os.path.join(OUTDIR, "prelim_subbox_env_stats_no086_v1.npz")

FIG1_PATH = os.path.join(OUTDIR, "fig1_budget_takeover.png")
FIG2_PATH = os.path.join(OUTDIR, "fig2_dust_suppression.png")
FIG3_PATH = os.path.join(OUTDIR, "fig3_star_age_origin.png")
FIG4_PATH = os.path.join(OUTDIR, "fig4_group_subbox_environment.png")

F_ESC_CLOUD = 0.18
L_BOX_CMPC = 500.0
CHUNK_SIZE = 500_000
STAR_CHUNK_SIZE = 5_000_000
SUBBOX_N = 5
EXCLUDED_SNAPS = {86}

LOGM_EDGES = np.arange(7.0, 13.55, 0.05)
LOGM_CENTERS = 0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:])
LOGN_ESC_EDGES = np.arange(44.0, 57.05, 0.05)
LOGN_ESC_CENTERS = 0.5 * (LOGN_ESC_EDGES[:-1] + LOGN_ESC_EDGES[1:])

DUST_MASS_EDGES = np.array([7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 11.5, 13.5])
DUST_MASS_LABELS = [
    r"$10^7$-$10^8$",
    r"$10^8$-$10^9$",
    r"$10^9$-$10^{10}$",
    r"$10^{10}$-$10^{10.5}$",
    r"$10^{10.5}$-$10^{11}$",
    r"$10^{11}$-$10^{11.5}$",
    r"$>10^{11.5}$",
]
MASS_THRESHOLDS = np.array([1.0e10, 10.0**10.5, 1.0e11])
MASS_THRESHOLD_LABELS = [
    r"$M_{\rm halo}>10^{10}M_\odot$",
    r"$M_{\rm halo}>10^{10.5}M_\odot$",
    r"$M_{\rm halo}>10^{11}M_\odot$",
]

AGE_EDGES_MYR = np.unique(
    np.concatenate(
        [
            np.linspace(0.0, 50.0, 201),
            np.array([75.0, 100.0, 150.0, 300.0, 1000.0, 5000.0]),
        ]
    )
)
AGE_CENTERS_MYR = 0.5 * (AGE_EDGES_MYR[:-1] + AGE_EDGES_MYR[1:])
AGE_LIMITS_MYR = np.array([3.0, 5.0, 10.0, 30.0])
STAR_AGE_SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 111, 116, 121]
# snap048 has a visibly different per-star age distribution: only ~39% of its
# escaped stellar photons are younger than 30 Myr, unlike adjacent snapshots.
# Keep it in the cache for auditing, but do not use it in the headline age CDF
# until the per-star age bookkeeping for that merged product has been checked.
STAR_AGE_PLOT_EXCLUDE_SNAPS = {48}
ENV_SNAPS = [57, 80, 121]

CMAP_Z = LinearSegmentedColormap.from_list(
    "lumina_prelim_z",
    ["#111111", "0.28", "#E69F00", "0.42", "#66A61E", "#009E73", "#0072B2", "#3B7BBF", "#5E3C99"],
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 220,
        }
    )


def add_code_path() -> None:
    code_dir = os.path.join(PROJECT_DIR, "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)


def get_simpath_for_snap(snap: int) -> str:
    add_code_path()
    from pipeline.config import get_simpath

    return get_simpath(snap)


def paired_catalog_snaps() -> list[int]:
    snaps: list[int] = []
    for name in os.listdir(CATALOG_DIR):
        if not (name.startswith("ion_") and name.endswith("_dtm.hdf5")):
            continue
        snap = int(name[4:7])
        if snap in EXCLUDED_SNAPS:
            continue
        if os.path.exists(os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dustfree.hdf5")):
            snaps.append(snap)
    return sorted(set(snaps))


def color_by_z(z: np.ndarray):
    norm = Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z)))
    return norm


def ratio(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray:
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    return np.divide(num_arr, den_arr, out=np.full_like(num_arr, np.nan), where=den_arr > 0)


def high_side_cut(x_centers: np.ndarray, weights: np.ndarray, fraction: float) -> float:
    total = float(np.nansum(weights))
    if total <= 0:
        return np.nan
    cum_high = np.cumsum(weights[::-1])[::-1]
    target = fraction * total
    ok = np.flatnonzero(cum_high >= target)
    if ok.size == 0:
        return np.nan
    idx = int(ok[-1])
    return float(x_centers[idx])


@dataclass
class ScalarRow:
    snap: int
    z: float
    n_valid: float
    total_int: float
    total_esc: float
    total_esc_df: float
    mass_int_hist: np.ndarray
    mass_esc_hist: np.ndarray
    mass_esc_df_hist: np.ndarray
    nesc_count_hist: np.ndarray
    nesc_esc_hist: np.ndarray


def compute_scalar_snapshot(snap: int) -> ScalarRow:
    dtm_path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    df_path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dustfree.hdf5")
    print(f"[scalar] snap{snap:03d}", flush=True)

    mass_int_hist = np.zeros(len(LOGM_CENTERS), dtype=np.float64)
    mass_esc_hist = np.zeros(len(LOGM_CENTERS), dtype=np.float64)
    mass_esc_df_hist = np.zeros(len(LOGM_CENTERS), dtype=np.float64)
    nesc_count_hist = np.zeros(len(LOGN_ESC_CENTERS), dtype=np.float64)
    nesc_esc_hist = np.zeros(len(LOGN_ESC_CENTERS), dtype=np.float64)
    total_int = 0.0
    total_esc = 0.0
    total_esc_df = 0.0
    n_valid = 0.0

    with h5py.File(dtm_path, "r", rdcc_nbytes=32 * 1024 * 1024) as fd, h5py.File(
        df_path, "r", rdcc_nbytes=32 * 1024 * 1024
    ) as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = fd["Ndot_int"].shape[0]

        # The dtm and dustfree row sets are not guaranteed identical (historic
        # partial merges differ by up to ~1e4 rows), so align the dust-free
        # twin by gid; unmatched halos get NaN and drop out of `valid`.
        df_gid = np.asarray(ff["gid"], dtype=np.int64)
        df_fesc_all = np.asarray(ff["f_esc"], dtype=np.float64)
        if np.any(np.diff(df_gid) < 0):
            order = np.argsort(df_gid)
            df_gid = df_gid[order]
            df_fesc_all = df_fesc_all[order]

        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % 5_000_000 == 0:
                print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            ndot = fd["Ndot_int"][start:stop]
            fesc_dtm = F_ESC_CLOUD * fd["f_esc"][start:stop]
            gid = np.asarray(fd["gid"][start:stop], dtype=np.int64)
            pos = np.minimum(np.searchsorted(df_gid, gid), df_gid.size - 1)
            matched = df_gid[pos] == gid
            fesc_df = np.where(matched, F_ESC_CLOUD * df_fesc_all[pos], np.nan)
            mhalo = fd["M_200"][start:stop] * mass_unit

            valid = (
                np.isfinite(ndot)
                & (ndot > 0)
                & np.isfinite(fesc_dtm)
                & np.isfinite(fesc_df)
                & np.isfinite(mhalo)
                & (mhalo > 0)
            )
            if not np.any(valid):
                continue

            ndot = ndot[valid]
            esc = ndot * np.clip(fesc_dtm[valid], 0.0, F_ESC_CLOUD)
            esc_df = ndot * np.clip(fesc_df[valid], 0.0, F_ESC_CLOUD)
            logm = np.log10(mhalo[valid])

            n_valid += float(ndot.size)
            total_int += float(np.sum(ndot))
            total_esc += float(np.sum(esc))
            total_esc_df += float(np.sum(esc_df))
            mass_int_hist += np.histogram(logm, bins=LOGM_EDGES, weights=ndot)[0]
            mass_esc_hist += np.histogram(logm, bins=LOGM_EDGES, weights=esc)[0]
            mass_esc_df_hist += np.histogram(logm, bins=LOGM_EDGES, weights=esc_df)[0]

            positive = esc > 0
            if np.any(positive):
                log_esc = np.log10(esc[positive])
                nesc_count_hist += np.histogram(log_esc, bins=LOGN_ESC_EDGES)[0]
                nesc_esc_hist += np.histogram(log_esc, bins=LOGN_ESC_EDGES, weights=esc[positive])[0]

    return ScalarRow(
        snap=snap,
        z=z,
        n_valid=n_valid,
        total_int=total_int,
        total_esc=total_esc,
        total_esc_df=total_esc_df,
        mass_int_hist=mass_int_hist,
        mass_esc_hist=mass_esc_hist,
        mass_esc_df_hist=mass_esc_df_hist,
        nesc_count_hist=nesc_count_hist,
        nesc_esc_hist=nesc_esc_hist,
    )


def load_or_compute_scalar(rebuild: bool = False) -> dict[str, np.ndarray]:
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(SCALAR_CACHE) and not rebuild:
        print(f"[cache] {SCALAR_CACHE}", flush=True)
        data = np.load(SCALAR_CACHE)
        return {key: data[key] for key in data.files}

    rows = [compute_scalar_snapshot(snap) for snap in paired_catalog_snaps()]
    rows = sorted(rows, key=lambda row: row.z)
    data = {
        "snap": np.array([row.snap for row in rows], dtype=np.int32),
        "z": np.array([row.z for row in rows], dtype=np.float64),
        "n_valid": np.array([row.n_valid for row in rows], dtype=np.float64),
        "total_int": np.array([row.total_int for row in rows], dtype=np.float64),
        "total_esc": np.array([row.total_esc for row in rows], dtype=np.float64),
        "total_esc_df": np.array([row.total_esc_df for row in rows], dtype=np.float64),
        "mass_int_hist": np.vstack([row.mass_int_hist for row in rows]),
        "mass_esc_hist": np.vstack([row.mass_esc_hist for row in rows]),
        "mass_esc_df_hist": np.vstack([row.mass_esc_df_hist for row in rows]),
        "nesc_count_hist": np.vstack([row.nesc_count_hist for row in rows]),
        "nesc_esc_hist": np.vstack([row.nesc_esc_hist for row in rows]),
    }
    np.savez(SCALAR_CACHE, **data)
    print(f"[write] {SCALAR_CACHE}", flush=True)
    return data


def plot_fig1_budget(data: dict[str, np.ndarray]) -> None:
    z = data["z"]
    order = np.argsort(z)[::-1]
    z_plot = z[order]
    mass_esc = data["mass_esc_hist"][order]
    total_esc = data["total_esc"][order]
    nesc_counts = data["nesc_count_hist"][order]
    nesc_esc = data["nesc_esc_hist"][order]

    threshold_fracs = []
    for threshold in MASS_THRESHOLDS:
        threshold_fracs.append(ratio(np.sum(mass_esc[:, LOGM_CENTERS >= np.log10(threshold)], axis=1), total_esc))
    threshold_fracs = np.vstack(threshold_fracs)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8), constrained_layout=True)
    ax_takeover, ax_cum, ax_lorenz = axes

    colors = ["#2563eb", "#f97316", "#dc2626"]
    for vals, label, color in zip(threshold_fracs, MASS_THRESHOLD_LABELS, colors):
        ax_takeover.plot(z_plot, vals, marker="o", lw=2.0, color=color, label=label)
    ax_takeover.set_xlim(z_plot.max() + 0.4, z_plot.min() - 0.25)
    ax_takeover.set_ylim(0.0, 1.03)
    ax_takeover.set_xlabel("Redshift")
    ax_takeover.set_ylabel("Escaped-photon fraction")
    ax_takeover.set_title("Massive-halo takeover")
    ax_takeover.legend(fontsize=8, loc="upper left")

    selected = choose_redshifts(z_plot, [15.0, 8.9, 6.6, 4.75])
    norm = color_by_z(z)
    for idx in selected:
        row = order[idx]
        hist = data["mass_esc_hist"][row]
        frac_gt = ratio(np.cumsum(hist[::-1])[::-1], np.sum(hist))
        ax_cum.plot(10.0**LOGM_CENTERS, frac_gt, lw=2.0, color=CMAP_Z(norm(z[row])), label=rf"$z={z[row]:.1f}$")
    ax_cum.axhline(0.5, color="0.55", lw=0.8, ls=":")
    ax_cum.axhline(0.8, color="0.55", lw=0.8, ls=":")
    ax_cum.set_xscale("log")
    ax_cum.set_xlim(1.0e8, 10.0**12.8)
    ax_cum.set_ylim(0.0, 1.03)
    ax_cum.set_xlabel(r"$M_{\rm halo}$ [$M_\odot$]")
    ax_cum.set_ylabel(r"Fraction from $>M_{\rm halo}$")
    ax_cum.set_title("Cumulative budget from massive end")
    ax_cum.legend(fontsize=8, loc="lower left")

    for idx in selected:
        counts = nesc_counts[idx]
        weights = nesc_esc[idx]
        total_count = float(np.sum(counts))
        total_weight = float(np.sum(weights))
        if total_count <= 0 or total_weight <= 0:
            continue
        x = np.concatenate([[0.0], np.cumsum(counts[::-1]) / total_count])
        y = np.concatenate([[0.0], np.cumsum(weights[::-1]) / total_weight])
        row = order[idx]
        ax_lorenz.plot(x, y, lw=2.0, color=CMAP_Z(norm(z[row])), label=rf"$z={z[row]:.1f}$")
    ax_lorenz.axhline(0.5, color="0.55", lw=0.8, ls=":")
    ax_lorenz.set_xscale("log")
    ax_lorenz.set_xlim(8.0e-4, 1.0)
    ax_lorenz.set_ylim(0.0, 1.03)
    ax_lorenz.set_xlabel(r"Fraction of haloes ordered by $\dot{N}_{\rm esc}$")
    ax_lorenz.set_ylabel("Cumulative escaped photons")
    ax_lorenz.set_title("Bright-source concentration")
    ax_lorenz.legend(fontsize=8, loc="lower right")

    fig.savefig(FIG1_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG1_PATH}", flush=True)


def aggregate_mass_bins(hist: np.ndarray) -> np.ndarray:
    out = np.zeros((hist.shape[0], len(DUST_MASS_EDGES) - 1), dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(DUST_MASS_EDGES[:-1], DUST_MASS_EDGES[1:])):
        mask = (LOGM_CENTERS >= lo) & (LOGM_CENTERS < hi)
        out[:, i] = np.sum(hist[:, mask], axis=1)
    return out


def plot_fig2_dust(data: dict[str, np.ndarray]) -> None:
    z = data["z"]
    order = np.argsort(z)[::-1]
    z_plot = z[order]
    esc = data["total_esc"][order]
    esc_df = data["total_esc_df"][order]
    mass_esc = data["mass_esc_hist"][order]
    mass_esc_df = data["mass_esc_df_hist"][order]

    total_ratio = ratio(esc, esc_df)
    hi = LOGM_CENTERS >= 10.5
    high_ratio = ratio(np.sum(mass_esc[:, hi], axis=1), np.sum(mass_esc_df[:, hi], axis=1))
    mass_ratio = ratio(aggregate_mass_bins(mass_esc), aggregate_mass_bins(mass_esc_df))

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.9), constrained_layout=True)
    ax_global, ax_mass, ax_heat = axes

    ax_global.plot(z_plot, total_ratio, marker="o", lw=2.2, color="#2563eb", label="All haloes")
    ax_global.plot(z_plot, high_ratio, marker="s", lw=2.0, color="#dc2626", label=r"$M_{\rm halo}>10^{10.5}M_\odot$")
    ax_global.set_xlim(z_plot.max() + 0.4, z_plot.min() - 0.25)
    ax_global.set_ylim(0.55, 1.04)
    ax_global.set_xlabel("Redshift")
    ax_global.set_ylabel(r"$\dot{N}_{\rm esc}^{\rm DTM}/\dot{N}_{\rm esc}^{\rm dustfree}$")
    ax_global.set_title("Global dust suppression")
    ax_global.legend(fontsize=8, loc="lower left")

    selected = choose_redshifts(z_plot, [10.0, 7.0, 6.6, 4.75])
    norm = color_by_z(z)
    centers = 0.5 * (DUST_MASS_EDGES[:-1] + DUST_MASS_EDGES[1:])
    for idx in selected:
        row = order[idx]
        ax_mass.plot(centers, mass_ratio[idx], marker="o", lw=1.9, color=CMAP_Z(norm(z[row])), label=rf"$z={z[row]:.1f}$")
    ax_mass.axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax_mass.set_ylim(0.55, 1.04)
    ax_mass.set_xlim(DUST_MASS_EDGES[0], DUST_MASS_EDGES[-1])
    ax_mass.set_xlabel(r"$\log_{10}(M_{\rm halo}/M_\odot)$")
    ax_mass.set_ylabel("DTM / dustfree")
    ax_mass.set_title("Suppression by halo mass")
    ax_mass.legend(fontsize=8, loc="lower left")

    loss = np.clip(1.0 - mass_ratio, 0.0, 0.5)
    im = ax_heat.imshow(
        loss.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        vmin=0.0,
        vmax=max(0.35, float(np.nanmax(loss))),
    )
    ax_heat.set_xticks(np.arange(len(z_plot)))
    ax_heat.set_xticklabels([f"{val:.1f}" for val in z_plot], rotation=45, ha="right")
    ax_heat.set_yticks(np.arange(len(DUST_MASS_LABELS)))
    ax_heat.set_yticklabels(DUST_MASS_LABELS)
    ax_heat.set_xlabel("Redshift")
    ax_heat.set_title("Dust loss fraction")
    cb = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.02)
    cb.set_label(r"$1-\dot{N}_{\rm esc}^{\rm DTM}/\dot{N}_{\rm esc}^{\rm dustfree}$")

    fig.savefig(FIG2_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG2_PATH}", flush=True)


@dataclass
class StarAgeRow:
    snap: int
    z: float
    n_rows: int
    total_int: float
    total_esc: float
    hist_int: np.ndarray
    hist_esc: np.ndarray


def compute_star_age_snapshot(snap: int) -> StarAgeRow | None:
    path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    print(f"[star-age] snap{snap:03d}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=32 * 1024 * 1024) as f:
        if "stars" not in f or "age_star" not in f["stars"]:
            print(f"  [skip] no stars group", flush=True)
            return None
        z = float(f.attrs["Redshift"])
        n_total = int(f["stars/age_star"].shape[0])
        hist_int = np.zeros(len(AGE_CENTERS_MYR), dtype=np.float64)
        hist_esc = np.zeros(len(AGE_CENTERS_MYR), dtype=np.float64)
        total_int = 0.0
        total_esc = 0.0
        n_rows = 0

        for start in range(0, n_total, STAR_CHUNK_SIZE):
            stop = min(start + STAR_CHUNK_SIZE, n_total)
            if start and start % 50_000_000 == 0:
                print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)
            age_myr = f["stars/age_star"][start:stop] * 1.0e3
            ndot_int = f["stars/Ndot_int"][start:stop]
            ndot_esc = f["stars/Ndot_esc"][start:stop]
            valid = (
                np.isfinite(age_myr)
                & (age_myr >= 0.0)
                & np.isfinite(ndot_int)
                & (ndot_int > 0.0)
                & np.isfinite(ndot_esc)
            )
            if not np.any(valid):
                continue
            age = age_myr[valid]
            ni = ndot_int[valid]
            ne = np.clip(ndot_esc[valid], 0.0, None)
            n_rows += int(age.size)
            total_int += float(np.sum(ni))
            total_esc += float(np.sum(ne))
            hist_int += np.histogram(age, bins=AGE_EDGES_MYR, weights=ni)[0]
            hist_esc += np.histogram(age, bins=AGE_EDGES_MYR, weights=ne)[0]

    return StarAgeRow(snap=snap, z=z, n_rows=n_rows, total_int=total_int, total_esc=total_esc, hist_int=hist_int, hist_esc=hist_esc)


def load_or_compute_star_age(rebuild: bool = False) -> dict[str, np.ndarray]:
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(STAR_CACHE) and not rebuild:
        print(f"[cache] {STAR_CACHE}", flush=True)
        data = np.load(STAR_CACHE)
        return {key: data[key] for key in data.files}

    available = set(paired_catalog_snaps())
    rows = []
    for snap in STAR_AGE_SNAPS:
        if snap not in available:
            continue
        row = compute_star_age_snapshot(snap)
        if row is not None:
            rows.append(row)
    rows = sorted(rows, key=lambda row: row.z)
    data = {
        "snap": np.array([row.snap for row in rows], dtype=np.int32),
        "z": np.array([row.z for row in rows], dtype=np.float64),
        "n_rows": np.array([row.n_rows for row in rows], dtype=np.float64),
        "total_int": np.array([row.total_int for row in rows], dtype=np.float64),
        "total_esc": np.array([row.total_esc for row in rows], dtype=np.float64),
        "hist_int": np.vstack([row.hist_int for row in rows]),
        "hist_esc": np.vstack([row.hist_esc for row in rows]),
        "age_edges_myr": AGE_EDGES_MYR.copy(),
        "age_centers_myr": AGE_CENTERS_MYR.copy(),
    }
    np.savez(STAR_CACHE, **data)
    print(f"[write] {STAR_CACHE}", flush=True)
    return data


def cdf_from_hist(hist: np.ndarray, total: np.ndarray) -> np.ndarray:
    return ratio(np.cumsum(hist, axis=1), total[:, None])


def plot_fig3_star_age(data: dict[str, np.ndarray]) -> None:
    use = ~np.isin(data["snap"], list(STAR_AGE_PLOT_EXCLUDE_SNAPS))
    z = data["z"][use]
    order = np.argsort(z)[::-1]
    z_plot = z[order]
    age = data["age_centers_myr"]
    hist_int = data["hist_int"][use][order]
    hist_esc = data["hist_esc"][use][order]
    total_int = data["total_int"][use][order]
    total_esc = data["total_esc"][use][order]
    cdf_int = cdf_from_hist(hist_int, total_int)
    cdf_esc = cdf_from_hist(hist_esc, total_esc)
    norm = color_by_z(z)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=True)
    ax_cdf, ax_compare, ax_frac = axes

    for i, zval in enumerate(z_plot):
        ax_cdf.plot(age, cdf_esc[i], lw=1.8, color=CMAP_Z(norm(zval)), label=rf"$z={zval:.1f}$")
    for age_limit in [3.0, 5.0, 10.0, 30.0]:
        ax_cdf.axvline(age_limit, color="0.75", lw=0.7, ls=":")
    ax_cdf.set_xlim(0.0, 30.0)
    ax_cdf.set_ylim(0.0, 1.02)
    ax_cdf.set_xlabel("Stellar age [Myr]")
    ax_cdf.set_ylabel("Cumulative escaped photons")
    ax_cdf.set_title("Escaped-photon age CDF")
    ax_cdf.legend(fontsize=7.5, loc="lower right", ncol=2)

    selected = choose_redshifts(z_plot, [8.9, 6.6])
    for idx in selected:
        zval = z_plot[idx]
        color = CMAP_Z(norm(zval))
        ax_compare.plot(age, cdf_esc[idx], color=color, lw=2.1, label=rf"Escaped, $z={zval:.1f}$")
        ax_compare.plot(age, cdf_int[idx], color=color, lw=1.8, ls="--", label=rf"Intrinsic, $z={zval:.1f}$")
    ax_compare.set_xlim(0.0, 30.0)
    ax_compare.set_ylim(0.0, 1.02)
    ax_compare.set_xlabel("Stellar age [Myr]")
    ax_compare.set_ylabel("Cumulative fraction")
    ax_compare.set_title("Intrinsic vs escaped weighting")
    ax_compare.legend(fontsize=7.5, loc="lower right")

    frac_rows = []
    for age_limit in AGE_LIMITS_MYR:
        idx_age = np.searchsorted(AGE_EDGES_MYR[1:], age_limit, side="right") - 1
        idx_age = max(0, min(idx_age, cdf_esc.shape[1] - 1))
        frac_rows.append(cdf_esc[:, idx_age])
    frac_rows = np.vstack(frac_rows)
    for vals, age_limit in zip(frac_rows, AGE_LIMITS_MYR):
        ax_frac.plot(z_plot, vals, marker="o", lw=1.8, label=rf"$<{age_limit:g}$ Myr")
    ax_frac.set_xlim(z_plot.max() + 0.4, z_plot.min() - 0.25)
    ax_frac.set_ylim(0.0, 1.02)
    ax_frac.set_xlabel("Redshift")
    ax_frac.set_ylabel("Escaped-photon fraction")
    ax_frac.set_title("Young-star contribution")
    ax_frac.legend(fontsize=8, loc="lower right")

    fig.savefig(FIG3_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG3_PATH}", flush=True)


def read_sorted_rows_by_runs(ds: h5py.Dataset, indices: np.ndarray, max_gap: int = 4096) -> np.ndarray:
    """Read sorted integer rows with a small number of contiguous HDF5 slices."""
    if indices.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    out = np.empty((indices.size,) + ds.shape[1:], dtype=ds.dtype)
    breaks = np.flatnonzero(np.diff(indices) > max_gap) + 1
    starts = np.concatenate([[0], breaks])
    stops = np.concatenate([breaks, [indices.size]])
    for a, b in zip(starts, stops):
        lo = int(indices[a])
        hi = int(indices[b - 1])
        block = ds[lo : hi + 1]
        out[a:b] = block[indices[a:b] - lo]
    return out


@dataclass
class EnvRow:
    snap: int
    z: float
    box_cmppc: float
    cell_esc: np.ndarray
    cell_int: np.ndarray
    cell_esc_massive: np.ndarray
    cell_count: np.ndarray


def fof_path_for_snap(snap: int) -> str:
    simpath = get_simpath_for_snap(snap)
    return os.path.join(simpath, f"fof_subhalo_tab_{snap:03d}.hdf5")


def compute_env_snapshot(snap: int) -> EnvRow:
    cat_path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    fof_path = fof_path_for_snap(snap)
    print(f"[env] snap{snap:03d}: {fof_path}", flush=True)
    n_cell = SUBBOX_N**3
    cell_esc = np.zeros(n_cell, dtype=np.float64)
    cell_int = np.zeros(n_cell, dtype=np.float64)
    cell_esc_massive = np.zeros(n_cell, dtype=np.float64)
    cell_count = np.zeros(n_cell, dtype=np.float64)

    with h5py.File(cat_path, "r", rdcc_nbytes=32 * 1024 * 1024) as fc, h5py.File(
        fof_path, "r", rdcc_nbytes=64 * 1024 * 1024
    ) as fg:
        z = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        box_ckpc_h = float(fg["Header"].attrs["BoxSize"])
        cell_ckpc_h = box_ckpc_h / SUBBOX_N
        n_total = fc["gid"].shape[0]
        pos_ds = fg["Group/GroupPos"]

        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % 5_000_000 == 0:
                print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            gid = fc["gid"][start:stop].astype(np.int64)
            ndot = fc["Ndot_int"][start:stop]
            fesc = F_ESC_CLOUD * fc["f_esc"][start:stop]
            mhalo = fc["M_200"][start:stop] * mass_unit
            valid = (
                np.isfinite(ndot)
                & (ndot > 0)
                & np.isfinite(fesc)
                & np.isfinite(mhalo)
                & (mhalo > 0)
                & (gid >= 0)
            )
            if not np.any(valid):
                continue

            gid_valid = gid[valid]
            ndot_valid = ndot[valid]
            esc = ndot_valid * np.clip(fesc[valid], 0.0, F_ESC_CLOUD)
            massive = mhalo[valid] >= 10.0**10.5

            # gid is sorted in the LyC catalog.  Keep the read helper defensive.
            if np.any(np.diff(gid_valid) < 0):
                order = np.argsort(gid_valid)
                gid_read = gid_valid[order]
                inv = np.empty_like(order)
                inv[order] = np.arange(order.size)
                pos = read_sorted_rows_by_runs(pos_ds, gid_read)[inv]
            else:
                pos = read_sorted_rows_by_runs(pos_ds, gid_valid)

            ijk = np.floor(pos / cell_ckpc_h).astype(np.int64)
            ijk = np.clip(ijk, 0, SUBBOX_N - 1)
            cell = ijk[:, 0] + SUBBOX_N * ijk[:, 1] + SUBBOX_N * SUBBOX_N * ijk[:, 2]
            cell_esc += np.bincount(cell, weights=esc, minlength=n_cell)
            cell_int += np.bincount(cell, weights=ndot_valid, minlength=n_cell)
            cell_esc_massive += np.bincount(cell, weights=esc * massive.astype(np.float64), minlength=n_cell)
            cell_count += np.bincount(cell, minlength=n_cell)

    return EnvRow(
        snap=snap,
        z=z,
        box_cmppc=L_BOX_CMPC,
        cell_esc=cell_esc,
        cell_int=cell_int,
        cell_esc_massive=cell_esc_massive,
        cell_count=cell_count,
    )


def load_or_compute_env(rebuild: bool = False) -> dict[str, np.ndarray]:
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(ENV_CACHE) and not rebuild:
        print(f"[cache] {ENV_CACHE}", flush=True)
        data = np.load(ENV_CACHE)
        return {key: data[key] for key in data.files}

    available = set(paired_catalog_snaps())
    rows = [compute_env_snapshot(snap) for snap in ENV_SNAPS if snap in available]
    rows = sorted(rows, key=lambda row: row.z)
    data = {
        "snap": np.array([row.snap for row in rows], dtype=np.int32),
        "z": np.array([row.z for row in rows], dtype=np.float64),
        "cell_esc": np.vstack([row.cell_esc for row in rows]),
        "cell_int": np.vstack([row.cell_int for row in rows]),
        "cell_esc_massive": np.vstack([row.cell_esc_massive for row in rows]),
        "cell_count": np.vstack([row.cell_count for row in rows]),
        "subbox_n": np.array(SUBBOX_N, dtype=np.int32),
        "subbox_length_cmpc": np.array(L_BOX_CMPC / SUBBOX_N, dtype=np.float64),
    }
    np.savez(ENV_CACHE, **data)
    print(f"[write] {ENV_CACHE}", flush=True)
    return data


def plot_fig4_environment(data: dict[str, np.ndarray]) -> None:
    z = data["z"]
    order = np.argsort(z)[::-1]
    z_plot = z[order]
    cell_esc = data["cell_esc"][order]
    cell_int = data["cell_int"][order]
    cell_esc_massive = data["cell_esc_massive"][order]
    full_rho_ratio = ratio(cell_esc, np.mean(cell_esc, axis=1)[:, None])
    massive_share = ratio(cell_esc_massive, cell_esc)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9), constrained_layout=True)
    ax_violin, ax_scatter, ax_line = axes

    selected = choose_redshifts(z_plot, [8.9, 7.0, 6.6, 4.75])
    violin_data = [full_rho_ratio[idx][np.isfinite(full_rho_ratio[idx])] for idx in selected]
    positions = np.arange(len(selected))
    parts = ax_violin.violinplot(violin_data, positions=positions, showmedians=True, widths=0.72)
    for body in parts["bodies"]:
        body.set_facecolor("#60a5fa")
        body.set_edgecolor("#1d4ed8")
        body.set_alpha(0.55)
    for key in ["cmedians", "cbars", "cmins", "cmaxes"]:
        parts[key].set_color("0.25")
        parts[key].set_linewidth(1.0)
    ax_violin.axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax_violin.set_yscale("log")
    ax_violin.set_ylim(0.08, 12.0)
    ax_violin.set_xticks(positions)
    ax_violin.set_xticklabels([f"{z_plot[idx]:.1f}" for idx in selected])
    ax_violin.set_xlabel("Redshift")
    ax_violin.set_ylabel(r"$\rho_{\rm esc}^{100\,cMpc}/\langle\rho_{\rm esc}\rangle$")
    ax_violin.set_title("THESAN-scale subbox variance")

    norm = color_by_z(z)
    for idx in selected:
        ax_scatter.scatter(
            massive_share[idx],
            full_rho_ratio[idx],
            s=18,
            alpha=0.60,
            color=CMAP_Z(norm(z_plot[idx])),
            label=rf"$z={z_plot[idx]:.1f}$",
        )
    ax_scatter.set_yscale("log")
    ax_scatter.set_xlim(-0.03, 1.03)
    ax_scatter.set_ylim(0.08, 12.0)
    ax_scatter.set_xlabel(r"Subbox escaped-photon share from $M>10^{10.5}M_\odot$")
    ax_scatter.set_ylabel(r"$\rho_{\rm esc}^{100\,cMpc}/\langle\rho_{\rm esc}\rangle$")
    ax_scatter.set_title("Rare massive sources drive bright cells")
    ax_scatter.legend(fontsize=8, loc="upper left")

    frac_massive50 = np.mean(massive_share > 0.5, axis=1)
    frac_massive80 = np.mean(massive_share > 0.8, axis=1)
    p16, p50, p84 = np.nanpercentile(full_rho_ratio, [16, 50, 84], axis=1)
    ax_line.fill_between(z_plot, p16, p84, color="#93c5fd", alpha=0.35, lw=0, label=r"$\rho_{\rm esc}$ 16-84%")
    ax_line.plot(z_plot, p50, color="#2563eb", marker="o", lw=1.8, label=r"median $\rho_{\rm esc}$ ratio")
    ax_line.plot(z_plot, frac_massive50, color="#f97316", marker="s", lw=1.8, label=r"$P(f_{\rm massive}>0.5)$")
    ax_line.plot(z_plot, frac_massive80, color="#dc2626", marker="^", lw=1.6, label=r"$P(f_{\rm massive}>0.8)$")
    ax_line.axhline(1.0, color="0.55", lw=0.8, ls=":")
    ax_line.set_xlim(z_plot.max() + 0.4, z_plot.min() - 0.25)
    ax_line.set_ylim(0.0, 1.35)
    ax_line.set_xlabel("Redshift")
    ax_line.set_ylabel("Fraction or ratio")
    ax_line.set_title("Subbox scatter and massive dominance")
    ax_line.legend(fontsize=7.5, loc="upper left")

    fig.savefig(FIG4_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG4_PATH}", flush=True)


def choose_redshifts(z_desc: np.ndarray, targets: list[float]) -> list[int]:
    out = []
    for target in targets:
        idx = int(np.nanargmin(np.abs(z_desc - target)))
        if idx not in out:
            out.append(idx)
    return out


def print_scalar_summary(data: dict[str, np.ndarray]) -> None:
    z = data["z"]
    total_ratio = ratio(data["total_esc"], data["total_esc_df"])
    mass_esc = data["mass_esc_hist"]
    massive_share = ratio(np.sum(mass_esc[:, LOGM_CENTERS >= 10.5], axis=1), data["total_esc"])
    print("\nKey scalar numbers:", flush=True)
    for i in np.argsort(z):
        m50 = high_side_cut(LOGM_CENTERS, mass_esc[i], 0.5)
        m80 = high_side_cut(LOGM_CENTERS, mass_esc[i], 0.8)
        print(
            f"  snap{int(data['snap'][i]):03d} z={z[i]:.3f} "
            f"global_fesc={data['total_esc'][i]/data['total_int'][i]:.4f} "
            f"logM50={m50:.2f} logM80={m80:.2f} "
            f"M>10.5 share={massive_share[i]:.3f} "
            f"DTM/DF={total_ratio[i]:.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Make preliminary Lumina LyC science figures.")
    parser.add_argument("--rebuild-scalar", action="store_true", help="Recompute scalar mass/dust/budget cache.")
    parser.add_argument("--rebuild-star", action="store_true", help="Recompute per-star age cache.")
    parser.add_argument("--rebuild-env", action="store_true", help="Recompute GroupPos subbox cache.")
    parser.add_argument("--skip-env", action="store_true", help="Skip the GroupPos subbox figure.")
    args = parser.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    setup_style()

    scalar = load_or_compute_scalar(rebuild=args.rebuild_scalar)
    print_scalar_summary(scalar)
    plot_fig1_budget(scalar)
    plot_fig2_dust(scalar)

    star = load_or_compute_star_age(rebuild=args.rebuild_star)
    plot_fig3_star_age(star)

    if not args.skip_env:
        env = load_or_compute_env(rebuild=args.rebuild_env)
        plot_fig4_environment(env)


if __name__ == "__main__":
    main()
