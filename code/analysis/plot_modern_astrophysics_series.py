#!/usr/bin/env python3
"""
Modern computational-astrophysics LyC figure series.

The script uses existing Lumina/THESAN-XL LyC analysis caches and writes a
compact set of journal-style multi-panel figures.  The visual grammar follows
TNG/THESAN/FIRE-style publication figures: serif fonts, Computer Modern math,
inward ticks, black fiducial curves, muted comparison colours, no plot titles,
and transparent percentile bands.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = ROOT / "figures" / "_intermediate_cache"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCALAR_CACHE = ROOT / "figures" / "prelim_science" / "prelim_scalar_stats_no086_v1.npz"
SUBBOX_CACHE = CACHE_ROOT / "prelim_science" / "prelim_subbox_env_stats_v1.npz"
STAR_CACHE = ROOT / "figures" / "prelim_science" / "prelim_star_age_stats_no086_v1.npz"
SCREEN_CACHE = CACHE_ROOT / "multi_z" / "science_direction_screen_stats_no086_v1.npz"
FULL_STATS_CACHE = CACHE_ROOT / "paper_clean" / "paper_clean_full_catalog_binned_stats_no086_v1.npz"
GEOM_CACHE = CACHE_ROOT / "geometry_effects" / "geometry_metrics_no086_v1.npz"
GEOM_EXPLORATION_CACHE = CACHE_ROOT / "geometry_exploration" / "geometry_exploration_metrics_no086_v1.npz"
DRIVER_CACHE = CACHE_ROOT / "literature_style_fesc_drivers" / "literature_style_fesc_driver_stats_no086_v1.npz"
NDOT_MU_SHAPE_CACHE = CACHE_ROOT / "modern_astrophysics_series" / "ndot_mu_shape_background_v1.npz"
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")

F_ESC_CLOUD = 0.18
BOX_CMPC = 500.0
BOX_VOLUME = BOX_CMPC**3
STAR_AGE_EXCLUDE_SNAPS = {48}
COSMO_OM0 = 0.30964144
COSMO_OL0 = 0.6902672
COSMO_H = 0.6766
T_HUBBLE_GYR = 9.778

LOGM_HIST_EDGES = np.arange(7.0, 13.55, 0.05)
LOGM_HIST_CENTERS = 0.5 * (LOGM_HIST_EDGES[:-1] + LOGM_HIST_EDGES[1:])

FID = "0.05"
BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
TEAL = "#009E73"
GRAY = "0.45"

MODEL_STYLES = {
    "fiducial": dict(color=FID, marker="o", ls="-", label="fiducial DTM"),
    "dustfree": dict(color=BLUE, marker="s", ls="--", label="dustfree"),
    "intrinsic": dict(color=ORANGE, marker="^", ls=":", label="intrinsic"),
}

SNAP_STYLES = {
    48: dict(color=BLUE, label=None),
    57: dict(color=TEAL, label=None),
    74: dict(color="#66A61E", label=None),
    80: dict(color="0.42", label=None),
    92: dict(color="#cf4c2a", label=None),
    97: dict(color="0.28", label=None),
    121: dict(color=FID, label=None),
}

# Unified redshift color scheme anchored to the fig06b representative colors.
SNAP_Z_COLORS: dict[int, str] = {
    24:  "#5E3C99",
    36:  "#3B7BBF",
    48:  BLUE,
    57:  TEAL,
    74:  "#66A61E",
    80:  "0.42",
    92:  "#8C6D31",
    97:  "0.28",
    121: FID,
}

SNAP_Z_VALUES: dict[int, float] = {
    24: 15.02, 36: 11.93, 48: 10.01, 57: 8.90,
    74: 7.46, 80: 6.99, 92: 6.29, 97: 5.99, 121: 4.75,
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.78,
            "lines.linewidth": 1.35,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.width": 0.78,
            "ytick.major.width": 0.78,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.minor.size": 2.2,
            "ytick.minor.size": 2.2,
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing cache: {path}")
    return path


def savefig(fig: plt.Figure, stem: str) -> None:
    fig.align_ylabels()
    for ext in ("pdf", "png"):
        path = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        print(f"[write] {path}", flush=True)
    plt.close(fig)


def ratio(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray:
    n = np.asarray(num, dtype=float)
    d = np.asarray(den, dtype=float)
    return np.divide(n, d, out=np.full_like(n, np.nan, dtype=float), where=d > 0)


def z_order_desc(z: np.ndarray) -> np.ndarray:
    return np.argsort(np.asarray(z, dtype=float))[::-1]


def apply_redshift_axis(ax: plt.Axes, z: np.ndarray, xlabel: bool = False) -> None:
    ax.set_xlim(float(np.nanmax(z)) + 0.45, float(np.nanmin(z)) - 0.45)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2.0))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.5))
    if xlabel:
        ax.set_xlabel(r"Redshift $z$")


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.045,
        0.925,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
    )


def hist_quantiles(centers: np.ndarray, hist: np.ndarray, qs=(0.16, 0.50, 0.84)) -> np.ndarray:
    weights = np.asarray(hist, dtype=float)
    if weights.ndim == 1:
        weights = weights[None, :]
    out = np.full((weights.shape[0], len(qs)), np.nan, dtype=float)
    x = np.asarray(centers, dtype=float)
    for i, row in enumerate(weights):
        ok = np.isfinite(x) & np.isfinite(row) & (row > 0)
        if np.count_nonzero(ok) == 0:
            continue
        xx = x[ok]
        ww = row[ok]
        order = np.argsort(xx)
        xx = xx[order]
        ww = ww[order]
        cdf = np.cumsum(ww) / np.sum(ww)
        out[i] = np.interp(qs, cdf, xx)
    return out


def binned_y_quantiles(
    x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    q = np.full((len(centers), 3), np.nan, dtype=float)
    n = np.zeros(len(centers), dtype=int)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (x >= lo) & (x < hi) & np.isfinite(y)
        n[i] = int(np.count_nonzero(mask))
        if n[i] >= min_count:
            q[i] = np.nanpercentile(y[mask], [16.0, 50.0, 84.0])
    return centers, q, n


def z_label(stats: np.lib.npyio.NpzFile, snap: int) -> str:
    return rf"$z={float(stats[f'snap{snap:03d}_z']):.1f}$"


def snap_style(stats: np.lib.npyio.NpzFile, snap: int) -> dict[str, str]:
    style = SNAP_STYLES.get(snap, dict(color=GRAY, label=None)).copy()
    style["label"] = z_label(stats, snap)
    return style


def high_mass_dust_ratio(mass_ratio: np.ndarray, mass_share: np.ndarray, threshold: float) -> np.ndarray:
    lower_edges = np.array([7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 11.5])
    mask = lower_edges >= threshold
    share = np.asarray(mass_share, dtype=float)[:, mask]
    ratios = np.asarray(mass_ratio, dtype=float)[:, mask]
    return ratio(np.nansum(share, axis=1), np.nansum(share / ratios, axis=1))


def geometry_mass_specs() -> list[tuple[float, float, str, str]]:
    return [
        (11.0, 11.5, r"$10^{11}$--$10^{11.5}$", BLUE),
        (11.5, 12.0, r"$10^{11.5}$--$10^{12}$", ORANGE),
        (12.0, 13.5, r"$>10^{12}M_\odot$", RED),
    ]


def load_geometry_rows() -> list[dict[str, np.ndarray | float | int]]:
    data = np.load(require(GEOM_CACHE))
    rows = []
    for snap in data["snaps"]:
        snap = int(snap)
        key = f"snap{snap:03d}_"
        rows.append(
            {
                "snap": snap,
                "z": float(data[key + "z"]),
                "gid": np.asarray(data[key + "gid"], dtype=np.int64),
                "log_mhalo": np.asarray(data[key + "log_mhalo"], dtype=float),
                "log_mstar": np.asarray(data[key + "log_mstar"], dtype=float),
                "log_ndot": np.asarray(data[key + "log_ndot"], dtype=float),
                "fesc_df": np.asarray(data[key + "fesc_df"], dtype=float),
                "fesc_dtm": np.asarray(data[key + "fesc_dtm"], dtype=float),
                "dust_supp": np.asarray(data[key + "dust_supp"], dtype=float),
                "a50": np.asarray(data[key + "a50_df"], dtype=float),
                "gini": np.asarray(data[key + "gini_df"], dtype=float),
            }
        )
    return sorted(rows, key=lambda row: float(row["z"]), reverse=True)


def geometry_mass_redshift_stats(
    rows: list[dict[str, np.ndarray | float | int]], min_count: int = 10
) -> dict[str, np.ndarray]:
    specs = geometry_mass_specs()
    z = np.array([float(row["z"]) for row in rows], dtype=float)
    shape = (len(specs), len(rows))
    out = {
        "z": z,
        "n": np.zeros(shape, dtype=float),
        "fesc_df": np.full(shape, np.nan, dtype=float),
        "dust_supp": np.full(shape, np.nan, dtype=float),
        "a50": np.full(shape, np.nan, dtype=float),
        "gini": np.full(shape, np.nan, dtype=float),
    }
    for j, row in enumerate(rows):
        logm = np.asarray(row["log_mhalo"], dtype=float)
        for i, (lo, hi, _label, _color) in enumerate(specs):
            sel = (logm >= lo) & (logm < hi)
            out["n"][i, j] = np.count_nonzero(sel)
            if out["n"][i, j] < min_count:
                continue
            fesc = np.asarray(row["fesc_df"], dtype=float)
            dust = np.asarray(row["dust_supp"], dtype=float)
            a50 = np.asarray(row["a50"], dtype=float)
            gini = np.asarray(row["gini"], dtype=float)
            ok_f = sel & np.isfinite(fesc) & (fesc > 0.0)
            ok_d = sel & np.isfinite(dust)
            ok_a = sel & np.isfinite(a50)
            ok_g = sel & np.isfinite(gini)
            if np.count_nonzero(ok_f) >= min_count:
                out["fesc_df"][i, j] = np.nanmedian(fesc[ok_f])
            if np.count_nonzero(ok_d) >= min_count:
                out["dust_supp"][i, j] = np.nanmedian(dust[ok_d])
            if np.count_nonzero(ok_a) >= min_count:
                out["a50"][i, j] = np.nanmedian(a50[ok_a])
            if np.count_nonzero(ok_g) >= min_count:
                out["gini"][i, j] = np.nanmedian(gini[ok_g])
    return out


def cosmic_age_gyr(z: np.ndarray | float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    a = np.clip(1.0 / (1.0 + z), 1.0e-8, 1.0)
    prefactor = T_HUBBLE_GYR / COSMO_H
    s = np.sqrt(COSMO_OL0 / COSMO_OM0) * a**1.5
    return (2.0 / (3.0 * np.sqrt(COSMO_OL0))) * np.arcsinh(s) * prefactor


def redshift_from_age_gyr(age_gyr: np.ndarray | float) -> np.ndarray:
    age = np.asarray(age_gyr, dtype=float)
    prefactor = T_HUBBLE_GYR / COSMO_H
    arg = age / prefactor * (3.0 * np.sqrt(COSMO_OL0) / 2.0)
    s = np.sinh(np.clip(arg, 1.0e-10, None))
    a = (s / np.sqrt(COSMO_OL0 / COSMO_OM0)) ** (2.0 / 3.0)
    return 1.0 / np.clip(a, 1.0e-8, 1.0) - 1.0


def add_cosmic_time_axis(ax: plt.Axes, label: bool = False) -> plt.Axes:
    top = ax.secondary_xaxis("top", functions=(cosmic_age_gyr, redshift_from_age_gyr))
    top.xaxis.set_major_locator(mticker.FixedLocator([0.3, 0.5, 0.7, 1.0, 1.3]))
    top.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    top.tick_params(direction="in", which="both", labelsize=6.8, pad=1.5)
    if label:
        top.set_xlabel(r"$t$ [Gyr]", labelpad=2.2, fontsize=7.0)
    return top


def annotate_age_markers(ax: plt.Axes, ages=(3.0, 5.0, 10.0)) -> None:
    for age in ages:
        ax.axvline(age, color="0.72", lw=0.65, ls=":", zorder=0)
    ax.text(
        0.035,
        0.18,
        "3, 5, 10 Myr",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="0.42",
    )


def annotate_mass_cut(ax: plt.Axes, x: float = 10.0**11.5, text: str = r"$10^{11.5}M_\odot$") -> None:
    ax.axvline(x, color="0.55", lw=0.7, ls=":", zorder=0)
    ax.text(
        x * 1.06,
        0.94,
        text,
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=6.7,
        color="0.35",
    )


def sum_mass_bins(hist: np.ndarray, edges: np.ndarray) -> np.ndarray:
    out = np.zeros((hist.shape[0], len(edges) - 1), dtype=float)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (LOGM_HIST_CENTERS >= lo) & (LOGM_HIST_CENTERS < hi)
        out[:, i] = np.nansum(hist[:, mask], axis=1)
    return out


def plot_global_budget() -> None:
    scalar = np.load(require(SCALAR_CACHE))
    subbox = np.load(require(SUBBOX_CACHE))
    screen = np.load(require(SCREEN_CACHE))

    order = z_order_desc(scalar["z"])
    z = scalar["z"][order]
    rho_int = scalar["total_int"][order] / BOX_VOLUME
    rho_df = scalar["total_esc_df"][order] / BOX_VOLUME
    rho_dtm = scalar["total_esc"][order] / BOX_VOLUME
    f_df = ratio(scalar["total_esc_df"][order], scalar["total_int"][order])
    f_dtm = ratio(scalar["total_esc"][order], scalar["total_int"][order])

    sub_order = z_order_desc(subbox["z"])
    z_sub = subbox["z"][sub_order]
    sub_vol = float(subbox["subbox_length_cmpc"]) ** 3
    cell_rho = subbox["cell_esc"][sub_order] / sub_vol
    rho_p16, rho_p50, rho_p84 = np.nanpercentile(cell_rho, [16.0, 50.0, 84.0], axis=1)
    cell_fesc = ratio(subbox["cell_esc"][sub_order], subbox["cell_int"][sub_order])
    f_p16, f_p50, f_p84 = np.nanpercentile(cell_fesc, [16.0, 50.0, 84.0], axis=1)

    dust_order = z_order_desc(screen["dust_z"])
    z_dust = screen["dust_z"][dust_order]
    total_ratio = screen["dust_esc_ratio"][dust_order]
    mass_ratio = screen["dust_mass_bin_ratio"][dust_order]
    mass_share = screen["dust_mass_bin_esc_share_dtm"][dust_order]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.48, 6.15),
        sharex=True,
        gridspec_kw=dict(hspace=0.05),
    )

    ax = axes[0]
    ax.fill_between(z_sub, rho_p16, rho_p84, color=FID, alpha=0.13, lw=0, label="100 cMpc, 16-84%")
    ax.plot(z_sub, rho_p50, color=GRAY, lw=0.95, ls="-.", label="100 cMpc median")
    ax.plot(z, rho_dtm, color=FID, marker="o", ms=3.2, label="fiducial DTM")
    ax.plot(z, rho_df, color=BLUE, marker="s", ms=3.0, ls="--", label="dustfree")
    ax.plot(z, rho_int, color=ORANGE, marker="^", ms=3.0, ls=":", label="intrinsic")
    ax.set_yscale("log")
    ax.set_ylabel(r"$\dot n$ [s$^{-1}$ cMpc$^{-3}$]")
    ax.legend(loc="lower left", handlelength=1.7, ncol=1)
    panel_label(ax, "(a)")

    ax = axes[1]
    ax.fill_between(z_sub, f_p16, f_p84, color=FID, alpha=0.13, lw=0)
    ax.plot(z_sub, f_p50, color=GRAY, lw=0.95, ls="-.")
    ax.plot(z, f_dtm, color=FID, marker="o", ms=3.2, label="fiducial DTM")
    ax.plot(z, f_df, color=BLUE, marker="s", ms=3.0, ls="--", label="dustfree")
    ax.axhline(F_ESC_CLOUD, color="0.60", lw=0.85, ls=":", zorder=0)
    ax.text(
        0.97,
        0.84,
        r"$f_{\rm esc}^{\rm ISM}=0.18$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="0.38",
    )
    ax.set_yscale("log")
    ax.set_ylim(0.035, 0.27)
    ax.set_ylabel(r"$\langle f_{\rm esc}\rangle_{\dot N}$")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    panel_label(ax, "(b)")

    ax = axes[2]
    ax.plot(z_dust, total_ratio, color=FID, marker="o", ms=3.2, label="all haloes")
    for threshold, color in [(10.5, BLUE), (11.0, ORANGE), (11.5, RED)]:
        ax.plot(
            z_dust,
            high_mass_dust_ratio(mass_ratio, mass_share, threshold),
            color=color,
            marker="o",
            ms=2.8,
            lw=1.15,
            label=rf"$M_{{\rm halo}}>10^{{{threshold:.1f}}}M_\odot$",
        )
    ax.axhline(1.0, color="0.45", lw=0.75, ls=":")
    ax.set_ylim(0.54, 1.035)
    ax.set_ylabel(r"$\dot N_{\rm esc}^{\rm DTM}/\dot N_{\rm esc}^{\rm dustfree}$")
    ax.legend(loc="lower left", handlelength=1.4)
    panel_label(ax, "(c)")
    apply_redshift_axis(ax, z, xlabel=True)

    for axis in axes[:-1]:
        apply_redshift_axis(axis, z)
        axis.tick_params(labelbottom=False)

    savefig(fig, "fig01_global_lyc_budget")


def plot_halo_mass_budget() -> None:
    scalar = np.load(require(SCALAR_CACHE))
    stats = np.load(require(FULL_STATS_CACHE))

    order = z_order_desc(scalar["z"])
    z = scalar["z"][order]
    mass_int = scalar["mass_int_hist"][order]
    mass_df = scalar["mass_esc_df_hist"][order]
    mass_dtm = scalar["mass_esc_hist"][order]

    q_int = np.vstack([hist_quantiles(LOGM_HIST_CENTERS, row)[0] for row in mass_int])
    q_df = np.vstack([hist_quantiles(LOGM_HIST_CENTERS, row)[0] for row in mass_df])
    q_dtm = np.vstack([hist_quantiles(LOGM_HIST_CENTERS, row)[0] for row in mass_dtm])

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.1), constrained_layout=True)
    ax = axes[0, 0]
    for q, color, ls, marker, label, alpha in [
        (q_dtm, FID, "-", "o", "fiducial DTM", 0.13),
        (q_df, BLUE, "--", "s", "dustfree", 0.11),
        (q_int, ORANGE, ":", "^", "intrinsic", 0.10),
    ]:
        q_mass = 10.0**q
        ax.fill_between(z, q_mass[:, 0], q_mass[:, 2], color=color, alpha=alpha, lw=0)
        ax.plot(z, q_mass[:, 1], color=color, ls=ls, marker=marker, ms=3.0, label=label)
    apply_redshift_axis(ax, z, xlabel=True)
    add_cosmic_time_axis(ax, label=True)
    ax.set_yscale("log")
    ax.set_ylim(1.0e8, 6.0e12)
    ax.set_ylabel(r"Photon-weighted $M_{\rm halo}$ [$M_\odot$]")
    ax.legend(loc="upper left", handlelength=1.6)
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    for threshold, color in [(10.0, BLUE), (10.5, TEAL), (11.0, ORANGE), (11.5, RED)]:
        mask = LOGM_HIST_CENTERS >= threshold
        share = ratio(np.nansum(mass_dtm[:, mask], axis=1), np.nansum(mass_dtm, axis=1))
        ax.plot(z, share, color=color, marker="o", ms=2.8, lw=1.15, label=rf"$>10^{{{threshold:.1f}}}M_\odot$")
    apply_redshift_axis(ax, z, xlabel=True)
    add_cosmic_time_axis(ax, label=False)
    ax.axhline(0.5, color="0.55", lw=0.7, ls=":", zorder=0)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Escaped-photon share")
    ax.legend(loc="upper left", handlelength=1.2, ncol=2)
    panel_label(ax, "(b)")

    ax = axes[1, 0]
    mass_centers = np.asarray(stats["mass_centers"], dtype=float)
    logf_centers = np.asarray(stats["logf_centers"], dtype=float)
    for snap in [48, 57, 92, 121]:
        key = f"snap{snap:03d}"
        if f"{key}_fesc_hist" not in stats.files:
            continue
        st = snap_style(stats, snap)
        hist = np.asarray(stats[f"{key}_fesc_hist"], dtype=float)
        count = np.nansum(hist, axis=1)
        q = hist_quantiles(logf_centers, hist)
        ok = (count >= 50) & np.isfinite(q[:, 1])
        halo_mass = 10.0**mass_centers[ok]
        q_fesc = 10.0**q[ok]
        ax.fill_between(halo_mass, q_fesc[:, 0], q_fesc[:, 2], color=st["color"], alpha=0.10, lw=0)
        ax.plot(halo_mass, q_fesc[:, 1], color=st["color"], lw=1.25, label=st["label"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e8, 10.0**12.85)
    ax.set_ylim(10.0**-2.15, 10.0**-0.55)
    annotate_mass_cut(ax)
    ax.set_xlabel(r"$M_{\rm halo}$ [$M_\odot$]")
    ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}$")
    ax.legend(loc="lower right", handlelength=1.4)
    panel_label(ax, "(c)")

    ax = axes[1, 1]
    for snap in [48, 57, 92, 121]:
        key = f"snap{snap:03d}"
        if f"{key}_highmass_nesc" not in stats.files:
            continue
        st = snap_style(stats, snap)
        nesc = np.asarray(stats[f"{key}_highmass_nesc"], dtype=float)
        nesc = nesc[np.isfinite(nesc) & (nesc > 0)]
        if nesc.size < 10:
            continue
        ranked = np.sort(nesc)[::-1]
        y = np.cumsum(ranked) / np.sum(ranked)
        x = np.arange(1, ranked.size + 1, dtype=float) / ranked.size
        ax.plot(x, y, color=st["color"], lw=1.25, label=st["label"])
    ax.set_xscale("log")
    ax.axvline(0.01, color="0.55", lw=0.7, ls=":", zorder=0)
    ax.text(0.012, 0.06, "top 1%", ha="left", va="bottom", fontsize=6.7, color="0.35")
    ax.set_xlim(8.0e-5, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"Rank fraction, $M_{\rm halo}>10^{11.5}M_\odot$")
    ax.set_ylabel("Cumulative escaped-photon share")
    ax.legend(loc="lower right", handlelength=1.4)
    panel_label(ax, "(d)")

    savefig(fig, "fig02_halo_mass_budget")


def plot_stellar_sources_and_dust() -> None:
    star = np.load(require(STAR_CACHE))
    stats = np.load(require(FULL_STATS_CACHE))

    keep = ~np.isin(star["snap"], list(STAR_AGE_EXCLUDE_SNAPS))
    keep &= np.nansum(star["hist_int"], axis=1) > 0
    order = z_order_desc(star["z"][keep])
    snaps = star["snap"][keep][order].astype(int)
    z = star["z"][keep][order]
    centers = star["age_centers_myr"]
    hist_int = star["hist_int"][keep][order]
    hist_esc = star["hist_esc"][keep][order]

    selected = int(snaps[np.argmin(np.abs(snaps - 92))])
    selected_idx = int(np.flatnonzero(snaps == selected)[0])
    z_selected = float(z[selected_idx])

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.1), constrained_layout=True)

    ax = axes[0, 0]
    positive_age = centers > 0
    for hist, color, ls, label in [
        (hist_esc[selected_idx], FID, "-", "escaped"),
        (hist_int[selected_idx], BLUE, "--", "intrinsic"),
    ]:
        total = np.nansum(hist)
        if total <= 0:
            continue
        cdf = np.cumsum(hist) / total
        ax.plot(centers[positive_age], cdf[positive_age], color=color, ls=ls, lw=1.35, label=label)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 300.0)
    ax.set_ylim(0.0, 1.02)
    annotate_age_markers(ax)
    ax.set_xlabel(r"Stellar age [Myr]")
    ax.set_ylabel("Cumulative photon fraction")
    ax.text(0.08, 0.80, rf"$z={z_selected:.1f}$", transform=ax.transAxes, ha="left", va="top", fontsize=7.3)
    ax.legend(loc="lower right", handlelength=1.6)
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    q_int = np.vstack([hist_quantiles(centers, row)[0] for row in hist_int])
    q_esc = np.vstack([hist_quantiles(centers, row)[0] for row in hist_esc])
    for q, color, ls, marker, label, alpha in [
        (q_esc, FID, "-", "o", "escaped", 0.13),
        (q_int, BLUE, "--", "s", "intrinsic", 0.11),
    ]:
        ax.fill_between(z, q[:, 0], q[:, 2], color=color, alpha=alpha, lw=0)
        ax.plot(z, q[:, 1], color=color, ls=ls, marker=marker, ms=2.8, label=label)
    ax.set_yscale("log")
    ax.set_ylim(0.25, 300.0)
    apply_redshift_axis(ax, z, xlabel=True)
    add_cosmic_time_axis(ax, label=True)
    ax.set_ylabel("Photon-weighted age [Myr]")
    ax.legend(loc="upper right", handlelength=1.5)
    panel_label(ax, "(b)")

    ax = axes[1, 0]

    def frac_younger(hist: np.ndarray, age_myr: float) -> np.ndarray:
        mask = centers <= age_myr
        return ratio(np.nansum(hist[:, mask], axis=1), np.nansum(hist, axis=1))

    ax.plot(z, frac_younger(hist_esc, 5.0), color=FID, ls="--", marker="o", ms=2.8, label="escaped, <5 Myr")
    ax.plot(z, frac_younger(hist_int, 5.0), color=BLUE, ls="--", marker="s", ms=2.8, label="intrinsic, <5 Myr")
    ax.plot(z, frac_younger(hist_esc, 10.0), color=FID, ls="-", marker="o", ms=2.8, label="escaped, <10 Myr")
    ax.plot(z, frac_younger(hist_int, 10.0), color=BLUE, ls="-", marker="s", ms=2.8, label="intrinsic, <10 Myr")
    apply_redshift_axis(ax, z, xlabel=True)
    ax.axhline(0.8, color="0.55", lw=0.7, ls=":", zorder=0)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("Photon fraction")
    ax.legend(loc="lower left", handlelength=1.5, ncol=1)
    panel_label(ax, "(c)")

    ax = axes[1, 1]
    mass_centers = np.asarray(stats["mass_centers"], dtype=float)
    dust_centers = np.asarray(stats["dust_ratio_centers"], dtype=float)
    for snap in [48, 57, 92, 121]:
        key = f"snap{snap:03d}"
        if f"{key}_dust_weight_hist" not in stats.files:
            continue
        st = snap_style(stats, snap)
        hist = np.asarray(stats[f"{key}_dust_weight_hist"], dtype=float)
        weight = np.nansum(hist, axis=1)
        q = hist_quantiles(dust_centers, hist)
        ok = (weight > 0) & np.isfinite(q[:, 1])
        halo_mass = 10.0**mass_centers[ok]
        ax.fill_between(halo_mass, q[ok, 0], q[ok, 2], color=st["color"], alpha=0.10, lw=0)
        ax.plot(halo_mass, q[ok, 1], color=st["color"], lw=1.25, label=st["label"])
    ax.axhline(1.0, color="0.45", lw=0.75, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1.0e8, 10.0**12.85)
    ax.set_ylim(0.47, 1.04)
    annotate_mass_cut(ax)
    ax.set_xlabel(r"$M_{\rm halo}$ [$M_\odot$]")
    ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$")
    ax.legend(loc="lower left", handlelength=1.4)
    panel_label(ax, "(d)")

    savefig(fig, "fig03_stellar_sources_dust")


def plot_halo_stellar_nested_panels() -> None:
    scalar = np.load(require(SCALAR_CACHE))
    star = np.load(require(STAR_CACHE))

    order = z_order_desc(scalar["z"])
    z = scalar["z"][order]
    mass_int = scalar["mass_int_hist"][order]
    mass_dtm = scalar["mass_esc_hist"][order]

    keep = ~np.isin(star["snap"], list(STAR_AGE_EXCLUDE_SNAPS))
    keep &= np.nansum(star["hist_int"], axis=1) > 0
    star_order = z_order_desc(star["z"][keep])
    z_star = star["z"][keep][star_order]
    age_centers = star["age_centers_myr"]
    hist_int = star["hist_int"][keep][star_order]
    hist_esc = star["hist_esc"][keep][star_order]

    def frac_younger(hist: np.ndarray, age_myr: float) -> np.ndarray:
        mask = age_centers <= age_myr
        return ratio(np.nansum(hist[:, mask], axis=1), np.nansum(hist, axis=1))

    esc_mass_quantiles = 10.0**hist_quantiles(LOGM_HIST_CENTERS, mass_dtm, qs=(0.50, 0.80, 0.90))

    # Width of the escaped-budget mass distribution: how many dex separate the
    # 80%/90% budget thresholds from the median one. Non-monotonic -- peaks at
    # the transition epoch, which is the figure's unifying feature.
    logq = np.log10(esc_mass_quantiles)
    spread80 = logq[:, 1] - logq[:, 0]
    spread90 = logq[:, 2] - logq[:, 0]
    z_transition = float(z[np.nanargmax(spread80)])

    # Non-uniform redshift axis: linear in cosmic time (same convention as
    # fig01b), so low-z ticks are spread out and high-z ticks bunch together,
    # rather than an evenly-spaced-in-z axis.
    def x_from_z(z_values: np.ndarray | float) -> np.ndarray:
        return -cosmic_age_gyr(z_values)

    x_star = x_from_z(z_star)
    x_z = x_from_z(z)
    z_major = np.asarray([4, 5, 6, 7, 8, 10, 12, 15], dtype=np.float64)
    z_minor = np.asarray([9, 11, 13, 14], dtype=np.float64)
    x_major = x_from_z(z_major)
    x_minor = x_from_z(z_minor)

    fig_z = plt.figure(figsize=(3.55, 4.90))
    grid_z = fig_z.add_gridspec(
        3,
        1,
        height_ratios=(0.72, 1.00, 0.48),
        left=0.18,
        right=0.98,
        bottom=0.11,
        top=0.935,
        hspace=0.0,
    )

    ax_age = fig_z.add_subplot(grid_z[0, 0])
    ax_mcut = fig_z.add_subplot(grid_z[1, 0], sharex=ax_age)
    ax_spread = fig_z.add_subplot(grid_z[2, 0], sharex=ax_age)

    for age_myr, color in [(3.0, FID), (5.0, BLUE), (10.0, ORANGE)]:
        delta_young = frac_younger(hist_esc, age_myr) - frac_younger(hist_int, age_myr)
        ax_age.plot(
            x_star,
            delta_young,
            color=color,
            lw=1.8,
            label=rf"$< {age_myr:g}$ Myr",
        )
    ax_age.axhline(0.0, color="0.55", lw=0.7, ls=":", zorder=0)
    ax_age.set_ylim(-0.015, 0.075)
    ax_age.set_ylabel(r"$\Delta F_\gamma(<t_\star)$")
    ax_age.text(
        0.045,
        0.18,
        "escaped - intrinsic",
        transform=ax_age.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="0.38",
    )
    ax_age.legend(loc="lower left", handlelength=1.15, borderpad=0.1, ncol=3, columnspacing=0.7, fontsize=6.6)
    top_time = ax_age.secondary_xaxis(
        "top", functions=(lambda xx: -np.asarray(xx, dtype=float), lambda tt: -np.asarray(tt, dtype=float))
    )
    top_time.set_xlabel(r"$t$ [Gyr]", labelpad=2.2, fontsize=7.0)
    top_time.xaxis.set_major_locator(mticker.FixedLocator([0.3, 0.5, 0.7, 1.0, 1.3]))
    top_time.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    top_time.tick_params(direction="in", which="both", labelsize=6.8, pad=1.5)

    for i, (color, label) in enumerate(
        [(FID, r"$M_{50}^{\rm esc}$"), (BLUE, r"$M_{80}^{\rm esc}$"), (RED, r"$M_{90}^{\rm esc}$")]
    ):
        ok = np.isfinite(esc_mass_quantiles[:, i]) & (esc_mass_quantiles[:, i] > 0)
        ax_mcut.plot(x_z[ok], esc_mass_quantiles[ok, i], color=color, lw=1.8, label=label)
    ax_mcut.axhline(10.0**11.5, color="0.55", lw=0.7, ls=":", zorder=0)
    ax_mcut.text(
        0.965,
        0.86,
        r"$M_{\rm halo}=10^{11.5}M_\odot$",
        transform=ax_mcut.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        color="0.38",
    )
    ax_mcut.set_yscale("log")
    ax_mcut.set_ylim(5.0e8, 2.0e12)
    ax_mcut.set_ylabel(r"$M_q^{\rm esc}$ [$M_\odot$]")
    ax_mcut.legend(loc="upper right", handlelength=1.05, borderpad=0.1, ncol=3, columnspacing=0.75, fontsize=6.6)

    ax_spread.plot(x_z, spread80, color=BLUE, lw=1.8,
                   label=r"$M_{80}^{\rm esc}/M_{50}^{\rm esc}$")
    ax_spread.plot(x_z, spread90, color=RED, lw=1.8,
                   label=r"$M_{90}^{\rm esc}/M_{50}^{\rm esc}$")
    ax_spread.set_ylim(0.0, 1.75)
    ax_spread.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    ax_spread.set_ylabel(r"spread [dex]")
    ax_spread.legend(loc="upper right", handlelength=1.05, borderpad=0.1,
                     ncol=1, columnspacing=0.75, fontsize=6.2, labelspacing=0.2)
    ax_spread.set_xlabel(r"Redshift $z$")

    # Transition epoch: widest budget spread coincides with the peak
    # young-star excess (panel a) -- mark it across all three panels.
    x_transition = x_from_z(z_transition)
    for ax in (ax_age, ax_mcut, ax_spread):
        ax.axvline(x_transition, color="0.72", lw=0.75, ls="--", zorder=0)

    pad = 0.035 * float(np.nanmax(x_z) - np.nanmin(x_z))
    for ax in (ax_age, ax_mcut, ax_spread):
        ax.xaxis.set_major_locator(mticker.FixedLocator(x_major))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter([f"{tick:.0f}" for tick in z_major]))
        ax.xaxis.set_minor_locator(mticker.FixedLocator(x_minor))
        ax.set_xlim(float(np.nanmin(x_z) - pad), float(np.nanmax(x_z) + pad))

    for ax in (ax_age, ax_mcut):
        ax.tick_params(labelbottom=False)

    savefig(fig_z, "fig06a_redshift_halo_stellar_stack")


def catalog_path(snap: int, variant: str = "dtm") -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def plot_halo_mass_fesc_sweep() -> None:
    """fig06b: f_esc vs halo mass + bright-end CDF of escaped photons."""
    SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 121]
    MASS_EDGES = np.arange(7.0, 13.51, 0.25)
    MASS_CTRS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
    LOGN_ESC_EDGES = np.arange(44.0, 55.71, 0.10)
    LOGN_ESC_CTRS = 0.5 * (LOGN_ESC_EDGES[:-1] + LOGN_ESC_EDGES[1:])
    N = len(MASS_CTRS)
    MIN_N = 50

    # Continuous colormap built from the discrete SNAP_Z_COLORS palette,
    # ordered low-z (near-black) → high-z (purple)
    _Z_MIN = SNAP_Z_VALUES[121]
    _Z_MAX = SNAP_Z_VALUES[24]
    _snaps_lo2hi = sorted(SNAP_Z_COLORS, key=lambda s: SNAP_Z_VALUES[s])
    _stops = [((SNAP_Z_VALUES[s] - _Z_MIN) / (_Z_MAX - _Z_MIN), SNAP_Z_COLORS[s])
              for s in _snaps_lo2hi]
    cmap_z = mcolors.LinearSegmentedColormap.from_list("snap_z", _stops)
    norm_z = mcolors.Normalize(vmin=_Z_MIN, vmax=_Z_MAX)

    def _zcolor(snap: int) -> tuple:
        return cmap_z(norm_z(SNAP_Z_VALUES[snap]))

    def _bin_catalog(snap: int, variant: str) -> dict | None:
        p = catalog_path(snap, variant)
        if not p.exists():
            return None
        try:
            with h5py.File(p, "r") as f:
                logm = np.log10(np.maximum(np.asarray(f["M_200"], dtype=float), 1e-10)) + 10.0
                fesc = np.asarray(f["f_esc"], dtype=float) * F_ESC_CLOUD
                ndot = np.asarray(f["Ndot_int"], dtype=float)
        except OSError:
            return None

        valid = np.isfinite(fesc) & (fesc >= 0.0) & np.isfinite(logm)
        valid &= np.isfinite(ndot) & (ndot >= 0.0)

        logm_v = logm[valid]
        fesc_v = fesc[valid]
        ndot_v = ndot[valid]
        nesc_v = ndot_v * fesc_v

        idx = np.digitize(logm_v, MASS_EDGES) - 1
        inrange = (idx >= 0) & (idx < N)
        idx, fesc_v = idx[inrange], fesc_v[inrange]
        ndot_v = ndot_v[inrange]
        nesc_v = nesc_v[inrange]

        order = np.argsort(idx)
        idx_s, fesc_s = idx[order], fesc_v[order]
        bounds = np.searchsorted(idx_s, np.arange(N + 1))

        med = np.full(N, np.nan)
        for i in range(N):
            a, b = int(bounds[i]), int(bounds[i + 1])
            if (b - a) >= MIN_N:
                med[i] = float(np.median(fesc_s[a:b]))

        esc_mass = np.bincount(idx, weights=ndot_v * fesc_v, minlength=N).astype(float)
        positive_esc = nesc_v > 0.0
        esc_lum, _ = np.histogram(np.log10(nesc_v[positive_esc]), bins=LOGN_ESC_EDGES, weights=nesc_v[positive_esc])

        int_total = float(np.sum(ndot_v))
        esc_total = float(np.sum(nesc_v))
        fesc_global = esc_total / int_total if int_total > 0.0 else np.nan

        return dict(med=med, esc_mass=esc_mass, esc_lum=esc_lum, fesc_global=fesc_global)

    dtm: dict[int, dict] = {}
    df: dict[int, dict] = {}
    for snap in SNAPS:
        res = _bin_catalog(snap, "dtm")
        if res is not None:
            dtm[snap] = res
        res = _bin_catalog(snap, "dustfree")
        if res is not None:
            df[snap] = res

    hm = 10.0**MASS_CTRS

    # ── layout ────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(4.15, 4.35))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=(1.10, 0.90),
        width_ratios=(1.0, 0.042),
        left=0.17, right=0.84, bottom=0.12, top=0.96,
        hspace=0.36, wspace=0.55,
    )
    ax_f = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_cbar = fig.add_subplot(gs[:, 1])

    # ── colorbar ──────────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap_z, norm=norm_z)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax_cbar)
    cbar.set_label(r"Redshift $z$", fontsize=7.2, labelpad=3)
    cbar.ax.tick_params(labelsize=6.3)
    cbar.set_ticks([SNAP_Z_VALUES[s] for s in SNAPS])
    cbar.set_ticklabels([f"{SNAP_Z_VALUES[s]:.1f}" for s in SNAPS])

    # ── top panel: global f_esc(z) ───────────────────────────────────────
    z_dtm = np.asarray([SNAP_Z_VALUES[snap] for snap in SNAPS if snap in dtm], dtype=float)
    fesc_dtm = np.asarray([dtm[snap]["fesc_global"] for snap in SNAPS if snap in dtm], dtype=float)
    z_df = np.asarray([SNAP_Z_VALUES[snap] for snap in SNAPS if snap in df], dtype=float)
    fesc_df = np.asarray([df[snap]["fesc_global"] for snap in SNAPS if snap in df], dtype=float)
    ok = np.isfinite(fesc_dtm) & (fesc_dtm > 0.0)
    ax_f.plot(z_dtm[ok], fesc_dtm[ok], color="0.08", marker="o", ms=2.8, lw=1.30, label="DTM")
    ok = np.isfinite(fesc_df) & (fesc_df > 0.0)
    ax_f.plot(z_df[ok], fesc_df[ok], color=BLUE, marker="s", ms=2.5, lw=1.10, ls="--", alpha=0.85, label="dustfree")

    apply_redshift_axis(ax_f, z_dtm, xlabel=True)
    ax_f.set_ylim(0.0, 0.22)
    ax_f.yaxis.set_major_locator(mticker.MultipleLocator(0.05))
    ax_f.yaxis.set_minor_locator(mticker.MultipleLocator(0.025))
    ax_f.set_ylabel(r"$f_{\rm esc,global}(z)$")
    ax_f.legend(
        loc="lower left",
        handlelength=1.65,
        borderpad=0.1,
    )
    panel_label(ax_f, "(a)")

    # ── bottom panel: bright-end CDF of escaped photon budget ────────────
    for snap in SNAPS:
        if snap not in dtm:
            continue
        c = _zcolor(snap)
        for data, ls, lw, alpha in ((dtm.get(snap), "-", 1.12, 1.0), (df.get(snap), "--", 0.85, 0.72)):
            if data is None:
                continue
            esc = np.asarray(data["esc_lum"], dtype=float)
            total = float(esc.sum())
            if total <= 0.0:
                continue
            cdf_above = np.cumsum(esc[::-1])[::-1] / total
            ok = np.isfinite(cdf_above) & (cdf_above > 0.0)
            ax_c.plot(10.0**LOGN_ESC_CTRS[ok], cdf_above[ok], color=c, lw=lw, ls=ls, alpha=alpha)

    ax_c.grid(axis="y", which="major", color="0.82", lw=0.55, ls=":")
    ax_c.set_xscale("log")
    ax_c.set_xlim(10.0**55.15, 10.0**46.0)
    ax_c.set_ylim(0.0, 1.02)
    ax_c.xaxis.set_major_locator(mticker.FixedLocator([1.0e55, 1.0e53, 1.0e51, 1.0e49, 1.0e47]))
    ax_c.xaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10.0))
    ax_c.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax_c.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_c.yaxis.set_major_locator(mticker.FixedLocator([0.0, 0.25, 0.50, 0.75, 1.00]))
    ax_c.yaxis.set_minor_locator(mticker.MultipleLocator(0.125))
    ax_c.set_xlabel(r"$\dot N_{\rm esc}$ [photons s$^{-1}$]")
    ax_c.set_ylabel("Cumulative escaped share")
    panel_label(ax_c, "(b)")

    savefig(fig, "fig06b_halo_mass_escape_stack")


def fold_mu_edge_to_face(mu: np.ndarray) -> np.ndarray:
    south = mu[:, :50]
    north = mu[:, 99:49:-1]
    return 0.5 * (south + north)[:, ::-1]


def normalized_mu_profiles(mu: np.ndarray) -> np.ndarray:
    prof = fold_mu_edge_to_face(np.asarray(mu, dtype=float))
    mean = np.nanmean(prof, axis=1)
    return np.divide(prof, mean[:, None], out=np.full_like(prof, np.nan), where=mean[:, None] > 0.0)


def classify_mu_profiles(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prof = normalized_mu_profiles(mu)
    mu_x = 0.01 + np.arange(50) * 0.02
    edge = np.nanmean(prof[:, mu_x < 0.15], axis=1)
    mid = np.nanmean(prof[:, (mu_x > 0.40) & (mu_x < 0.60)], axis=1)
    face = np.nanmean(prof[:, mu_x > 0.85], axis=1)
    amp = np.nanpercentile(prof, 90.0, axis=1) - np.nanpercentile(prof, 10.0, axis=1)

    shape = np.full(prof.shape[0], 4, dtype=np.int16)  # flat/isotropic
    flat = amp < 0.12
    bowl = (mid + 0.06 < np.minimum(edge, face)) & ~flat
    dome = (mid - 0.06 > np.maximum(edge, face)) & ~flat
    rising = (face - edge > 0.14) & ~flat & ~bowl & ~dome
    falling = (edge - face > 0.14) & ~flat & ~bowl & ~dome
    shape[bowl] = 0
    shape[dome] = 1
    shape[rising] = 2
    shape[falling] = 3
    return shape, prof


def load_or_build_ndot_mu_shape_cache(snaps: list[int]) -> np.lib.npyio.NpzFile:
    if NDOT_MU_SHAPE_CACHE.exists():
        return np.load(NDOT_MU_SHAPE_CACHE)

    import h5py
    import hdf5plugin  # noqa: F401

    NDOT_MU_SHAPE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(71203)
    payload: dict[str, np.ndarray | float | int] = {"snaps": np.asarray(snaps, dtype=np.int16)}
    max_background = 90000
    chunk = 1_000_000
    for snap in snaps:
        path = require(catalog_path(snap, "dtm"))
        with h5py.File(path, "r", rdcc_nbytes=96 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            n_total = int(handle["Ndot_int"].shape[0])
            sample_prob = min(1.0, max_background / max(n_total, 1))
            log_ndot_parts, log_nesc_parts, log_m_parts, fesc_parts = [], [], [], []
            for start in range(0, n_total, chunk):
                stop = min(start + chunk, n_total)
                ndot = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
                fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                mass = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * (1.0e10 / h)
                ok = (ndot > 0.0) & (fesc > 0.0) & (mass > 0.0) & np.isfinite(ndot) & np.isfinite(fesc) & np.isfinite(mass)
                if not np.any(ok):
                    continue
                ndot = ndot[ok]
                fesc = np.clip(fesc[ok], 1.0e-6, F_ESC_CLOUD)
                mass = mass[ok]
                log_ndot = np.log10(ndot)
                keep = rng.random(log_ndot.size) < sample_prob
                keep |= ((log_ndot > 53.3) & (rng.random(log_ndot.size) < 0.06))
                if not np.any(keep):
                    continue
                log_ndot_parts.append(log_ndot[keep].astype(np.float32))
                log_nesc_parts.append(np.log10(ndot[keep] * fesc[keep]).astype(np.float32))
                log_m_parts.append(np.log10(mass[keep]).astype(np.float32))
                fesc_parts.append(fesc[keep].astype(np.float32))

        log_ndot_bg = np.concatenate(log_ndot_parts) if log_ndot_parts else np.array([], dtype=np.float32)
        if log_ndot_bg.size > max_background:
            take = rng.choice(log_ndot_bg.size, size=max_background, replace=False)
            log_ndot_bg = log_ndot_bg[take]
            log_nesc_bg = np.concatenate(log_nesc_parts)[take]
            log_m_bg = np.concatenate(log_m_parts)[take]
            fesc_bg = np.concatenate(fesc_parts)[take]
        else:
            log_nesc_bg = np.concatenate(log_nesc_parts) if log_nesc_parts else np.array([], dtype=np.float32)
            log_m_bg = np.concatenate(log_m_parts) if log_m_parts else np.array([], dtype=np.float32)
            fesc_bg = np.concatenate(fesc_parts) if fesc_parts else np.array([], dtype=np.float32)

        key = f"snap{snap:03d}_"
        payload[key + "z"] = z
        payload[key + "bg_log_ndot"] = log_ndot_bg
        payload[key + "bg_log_nesc"] = log_nesc_bg
        payload[key + "bg_log_mhalo"] = log_m_bg
        payload[key + "bg_fesc"] = fesc_bg
        print(f"[cache] snap{snap:03d}: background sample={log_ndot_bg.size:,}", flush=True)

    np.savez_compressed(NDOT_MU_SHAPE_CACHE, **payload)
    print(f"[write] {NDOT_MU_SHAPE_CACHE}", flush=True)
    return np.load(NDOT_MU_SHAPE_CACHE)


def plot_geometry_anisotropy_shapes() -> None:
    """
    OLD 7-panel figure retained as a helper — call explicitly if needed.
    Panels (a)-(d): sample scatter, (e): escaped share, (f): profiles, (g): boxplot.
    """
    geom = np.load(require(GEOM_CACHE))
    snaps = [int(snap) for snap in geom["snaps"] if f"snap{int(snap):03d}_mu_dtm" in geom.files]
    bg = load_or_build_ndot_mu_shape_cache(snaps)
    shape_names = ["bowl", "dome", "face-bright", "edge-bright", "flat"]
    shape_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
    shape_markers = ["o", "s", "^", "v", "D"]
    shape_order = np.arange(len(shape_names))

    geom_rows = {}
    all_profiles, all_shapes, all_fesc, all_nesc = [], [], [], []
    for snap in snaps:
        key = f"snap{snap:03d}_"
        mu = np.asarray(geom[key + "mu_dtm"], dtype=float)
        shape, prof = classify_mu_profiles(mu)
        ndot = 10.0 ** np.asarray(geom[key + "log_ndot"], dtype=float)
        fesc = np.asarray(geom[key + "fesc_dtm"], dtype=float)
        log_m = np.asarray(geom[key + "log_mhalo"], dtype=float)
        ok = np.isfinite(ndot) & np.isfinite(fesc) & np.isfinite(log_m) & (ndot > 0.0) & (fesc > 0.0)
        row = {
            "z": float(geom[key + "z"]),
            "log_ndot": np.log10(ndot[ok]),
            "log_nesc": np.log10(ndot[ok] * fesc[ok]),
            "fesc": fesc[ok],
            "log_mhalo": log_m[ok],
            "shape": shape[ok],
            "profile": prof[ok],
            "nesc": ndot[ok] * fesc[ok],
        }
        geom_rows[snap] = row
        all_profiles.append(row["profile"])
        all_shapes.append(row["shape"])
        all_fesc.append(row["fesc"])
        all_nesc.append(row["nesc"])

    all_profiles_arr = np.vstack(all_profiles)
    all_shapes_arr = np.concatenate(all_shapes)
    all_fesc_arr = np.concatenate(all_fesc)
    all_nesc_arr = np.concatenate(all_nesc)
    mu_x = 0.01 + np.arange(50) * 0.02

    fig = plt.figure(figsize=(7.55, 5.85))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.22, 0.92], hspace=0.33)
    top = outer[0, 0].subgridspec(1, 4, wspace=0.13)
    bottom = outer[1, 0].subgridspec(1, 3, width_ratios=[1.0, 1.85, 0.95], wspace=0.46)
    scatter_axes = [fig.add_subplot(top[0, i]) for i in range(4)]
    ax_stack = fig.add_subplot(bottom[0, 0])
    ax_prof = fig.add_subplot(bottom[0, 1])
    ax_box = fig.add_subplot(bottom[0, 2])

    for i, (ax, snap) in enumerate(zip(scatter_axes, snaps)):
        key = f"snap{snap:03d}_"
        row = geom_rows[snap]
        bg_log_ndot = np.asarray(bg[key + "bg_log_ndot"], dtype=float)
        bg_fesc = np.asarray(bg[key + "bg_fesc"], dtype=float)
        bg_log_m = np.asarray(bg[key + "bg_log_mhalo"], dtype=float)
        small = bg_log_m < 11.0
        ax.scatter(10.0**bg_log_ndot[small], bg_fesc[small], s=0.42, color="0.72", alpha=0.055, linewidths=0, rasterized=True)
        ax.scatter(10.0**bg_log_ndot[~small], bg_fesc[~small], s=0.55, color="0.45", alpha=0.080, linewidths=0, rasterized=True)
        for sid, color, marker, name in zip(shape_order, shape_colors, shape_markers, shape_names):
            sel = row["shape"] == sid
            if np.count_nonzero(sel) == 0:
                continue
            size = np.clip(5.0 + 4.8 * (row["log_mhalo"][sel] - 11.0), 4.5, 14.0)
            edge = np.where(row["log_mhalo"][sel] >= 12.0, "0.08", "none")
            lw = np.where(row["log_mhalo"][sel] >= 12.0, 0.28, 0.0)
            ax.scatter(
                10.0 ** row["log_ndot"][sel],
                row["fesc"][sel],
                s=size,
                c=color,
                marker=marker,
                edgecolors=edge,
                linewidths=lw,
                alpha=0.48 if sid == 4 else 0.62,
                rasterized=True,
            )
        ax.axhline(F_ESC_CLOUD, color="0.50", lw=0.58, ls=":")
        panel_label(ax, f"({chr(ord('a') + i)})")
        ax.text(
            0.95,
            0.93,
            rf"$z={row['z']:.1f}$" + "\n" + rf"$N_{{\rm geom}}={row['fesc'].size:,}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.3,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.0e50, 2.0e56)
        ax.set_ylim(8.0e-4, 2.2e-1)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=4))
        ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=24))
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=4))
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=24))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel(r"$\dot N_{\rm int}$ [photons s$^{-1}$]")
        if i == 0:
            ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}$")
        else:
            ax.tick_params(labelleft=False)
    scatter_axes[0].text(
        0.035,
        0.055,
        r"gray: full catalog" + "\n" + r"color: angular-map haloes" + "\n" + r"black edge: $M_{\rm h}>10^{12}M_\odot$",
        transform=scatter_axes[0].transAxes,
        fontsize=5.3,
        ha="left",
        va="bottom",
    )

    z_vals = np.array([geom_rows[snap]["z"] for snap in snaps], dtype=float)
    bottom = np.zeros(len(snaps), dtype=float)
    for sid, color, name in zip(shape_order, shape_colors, shape_names):
        share = []
        for snap in snaps:
            row = geom_rows[snap]
            share.append(ratio(np.nansum(row["nesc"][row["shape"] == sid]), np.nansum(row["nesc"])))
        share = np.asarray(share, dtype=float)
        ax_stack.bar(z_vals, share, width=0.48, bottom=bottom, color=color, edgecolor="none", label=name)
        bottom += np.nan_to_num(share, nan=0.0)
    ax_stack.set_xlim(np.nanmax(z_vals) + 0.6, np.nanmin(z_vals) - 0.6)
    ax_stack.set_ylim(0.0, 1.0)
    ax_stack.set_xlabel(r"Redshift $z$")
    ax_stack.set_ylabel("Escaped share", labelpad=1.0)
    ax_stack.xaxis.set_major_locator(mticker.MultipleLocator(1.0))
    panel_label(ax_stack, "(e)")

    for sid, color, name in zip(shape_order, shape_colors, shape_names):
        sel = all_shapes_arr == sid
        if np.count_nonzero(sel) < 8:
            continue
        prof = np.where(all_profiles_arr[sel] > 0.0, all_profiles_arr[sel], np.nan)
        p16, med, p84 = np.nanpercentile(prof, [16.0, 50.0, 84.0], axis=0)
        ax_prof.fill_between(mu_x, p16, p84, color=color, alpha=0.08, lw=0)
        ax_prof.plot(mu_x, med, color=color, lw=1.22, label=name)
    ax_prof.axhline(1.0, color="0.45", lw=0.68, ls=":")
    ax_prof.set_xlim(0.0, 1.0)
    ax_prof.set_ylim(0.55, 1.62)
    ax_prof.set_xlabel(r"$|\mu|=|\cos\theta|$")
    ax_prof.set_ylabel(r"$R_\mu$", labelpad=1.0)
    ax_prof.xaxis.set_major_locator(mticker.MultipleLocator(0.5))
    ax_prof.xaxis.set_minor_locator(mticker.MultipleLocator(0.1))
    ax_prof.legend(loc="upper left", fontsize=5.6, handlelength=1.25, ncol=2, borderpad=0.1)
    ax_prof.text(
        0.98,
        0.07,
        r"$R_\mu=f_{\rm esc}(|\mu|)/\langle f_{\rm esc}\rangle_\Omega$",
        transform=ax_prof.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.6,
    )
    panel_label(ax_prof, "(f)")

    box_data = [all_fesc_arr[all_shapes_arr == sid] for sid in shape_order]
    box = ax_box.boxplot(
        box_data,
        positions=np.arange(len(shape_names)),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="0.05", lw=0.95),
        whiskerprops=dict(color="0.20", lw=0.75),
        capprops=dict(color="0.20", lw=0.75),
    )
    for patch, color in zip(box["boxes"], shape_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor("0.20")
        patch.set_linewidth(0.75)
    ax_box.set_xticks(np.arange(len(shape_names)))
    ax_box.set_xticklabels(["bowl", "dome", "face", "edge", "flat"], rotation=35, ha="right", fontsize=6.5)
    ax_box.set_yscale("log")
    ax_box.set_ylim(2.5e-2, 2.1e-1)
    ax_box.set_ylabel(r"$f_{\rm esc}^{\rm DTM}$")
    ax_box.yaxis.tick_right()
    ax_box.yaxis.set_label_position("right")
    ax_box.tick_params(labelleft=False, labelright=True)
    ax_box.yaxis.set_minor_formatter(mticker.NullFormatter())
    panel_label(ax_box, "(g)")

    savefig(fig, "fig04_geometry_anisotropy_shapes")


def plot_geometry_anisotropy() -> None:
    """
    Two-panel figure — one message per panel.

    (a)  Median A50^dustfree vs redshift z, by mass bin.
         Whiskers = 16–84 % halo scatter.
         Message: escape becomes MORE ISOTROPIC at lower z,
                  most dramatically for M > 10^12 Msun.

    (b)  Median f_esc vs redshift z, by mass bin.
         Solid = dustfree, dashed = full DTM.
         Message: geometry improvement (panel a) drives f_esc UP for massive halos,
                  while growing dust partially cancels it for lower-mass halos.
    """
    rows  = load_geometry_rows()
    specs = geometry_mass_specs()
    z_arr = np.array([float(r["z"]) for r in rows])
    N, M  = len(rows), len(specs)
    MIN_N = 10

    # Compute medians and 16/84 % per mass bin per snapshot
    med_a50  = np.full((M, N), np.nan)
    p16_a50  = np.full((M, N), np.nan)
    p84_a50  = np.full((M, N), np.nan)
    med_fdf  = np.full((M, N), np.nan)
    p16_fdf  = np.full((M, N), np.nan)
    p84_fdf  = np.full((M, N), np.nan)
    med_fdtm = np.full((M, N), np.nan)

    for j, row in enumerate(rows):
        logm  = np.asarray(row["log_mhalo"], dtype=float)
        a50   = np.asarray(row["a50"],       dtype=float)
        fdf   = np.asarray(row["fesc_df"],   dtype=float)
        fdtm  = np.asarray(row["fesc_dtm"],  dtype=float)
        for i, (lo, hi, _lbl, _col) in enumerate(specs):
            sel = (logm >= lo) & (logm < hi)
            ok_a = sel & np.isfinite(a50)
            ok_f = sel & np.isfinite(fdf)  & (fdf  > 0.0)
            ok_d = sel & np.isfinite(fdtm) & (fdtm > 0.0)
            if ok_a.sum() >= MIN_N:
                med_a50[i, j], p16_a50[i, j], p84_a50[i, j] = np.nanpercentile(
                    a50[ok_a], [50.0, 16.0, 84.0])
            if ok_f.sum() >= MIN_N:
                med_fdf[i, j], p16_fdf[i, j], p84_fdf[i, j] = np.nanpercentile(
                    fdf[ok_f], [50.0, 16.0, 84.0])
            if ok_d.sum() >= MIN_N:
                med_fdtm[i, j] = np.nanmedian(fdtm[ok_d])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.9, 2.80),
                                      constrained_layout=True)

    for ax, med, p16, p84, ylabel, yscale, ylim, plabel in [
        (ax_a,
         med_a50, p16_a50, p84_a50,
         r"Median $A_{50}^{\rm dustfree}$",
         "linear", (0.25, 0.510), "(a)"),
        (ax_b,
         med_fdf,  p16_fdf,  p84_fdf,
         r"Median $f_{\rm esc}^{\rm dustfree}$",
         "log", (0.052, 0.22), "(b)"),
    ]:
        for i, (lo, hi, label, color) in enumerate(specs):
            ok = np.isfinite(med[i])
            if ok.sum() < 1:
                continue
            zz = z_arr[ok]; yy = med[i][ok]
            ax.plot(zz, yy, color=color, lw=1.8, marker="o", ms=3.5,
                    label=label, zorder=5, solid_capstyle="round")
            lo16 = p16[i][ok]; hi84 = p84[i][ok]
            wok  = np.isfinite(lo16) & np.isfinite(hi84)
            if wok.sum():
                ax.vlines(zz[wok], lo16[wok], hi84[wok],
                          color=color, lw=1.2, alpha=0.45, zorder=4)
        apply_redshift_axis(ax, z_arr)
        ax.set_yscale(yscale)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"Redshift $z$")
        panel_label(ax, plabel)

    # DTM dashed overlay on panel (b)
    for i, (_lo, _hi, _label, color) in enumerate(specs):
        ok = np.isfinite(med_fdtm[i])
        if ok.sum() < 1:
            continue
        ax_b.plot(z_arr[ok], med_fdtm[i][ok],
                  color=color, lw=1.4, ls="--", marker="s", ms=2.5,
                  alpha=0.75, zorder=4)

    ax_a.yaxis.set_major_locator(mticker.MultipleLocator(0.05))
    ax_a.yaxis.set_minor_locator(mticker.MultipleLocator(0.01))
    ax_b.yaxis.set_major_locator(mticker.FixedLocator([0.06, 0.10, 0.18]))
    ax_b.yaxis.set_major_formatter(mticker.FixedFormatter(["0.06", "0.10", "0.18"]))
    ax_b.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.text(0.97, 0.05, "solid: dustfree\ndashed: DTM",
              transform=ax_b.transAxes, ha="right", va="bottom",
              fontsize=6.5, color="0.30")

    add_cosmic_time_axis(ax_a)
    add_cosmic_time_axis(ax_b, label=True)
    ax_a.legend(loc="lower right", fontsize=7.2,
                handlelength=1.3, labelspacing=0.22, borderpad=0.25)

    savefig(fig, "fig04_geometry_anisotropy")


def plot_geometry_sample_synthesis() -> None:
    rows = load_geometry_rows()
    stats = geometry_mass_redshift_stats(rows)
    mass_specs = geometry_mass_specs()
    ncols = len(rows)

    def physical_from_log(row: dict[str, np.ndarray | float | int], key: str) -> np.ndarray:
        return 10.0 ** np.asarray(row[key], dtype=float)

    dist_specs = [
        {
            "label": r"$M_{\rm h}$",
            "bins": np.logspace(11.0, 13.35, 34),
            "xscale": "log",
            "ticks": [1.0e11, 1.0e12, 1.0e13],
            "ticklabels": [r"$10^{11}$", r"$10^{12}$", r"$10^{13}$"],
            "series": [(lambda row: physical_from_log(row, "log_mhalo"), "0.35", "-", None)],
        },
        {
            "label": r"$M_\star$",
            "bins": np.logspace(9.45, 11.50, 32),
            "xscale": "log",
            "ticks": [1.0e10, 1.0e11],
            "ticklabels": [r"$10^{10}$", r"$10^{11}$"],
            "series": [(lambda row: physical_from_log(row, "log_mstar"), "0.35", "-", None)],
        },
        {
            "label": r"$\dot N_{\rm int}$",
            "bins": np.logspace(54.0, 56.5, 34),
            "xscale": "log",
            "ticks": [1.0e55, 1.0e56],
            "ticklabels": [r"$10^{55}$", r"$10^{56}$"],
            "series": [(lambda row: physical_from_log(row, "log_ndot"), ORANGE, "-", None)],
        },
        {
            "label": r"$f_{\rm esc}$",
            "bins": np.logspace(np.log10(0.035), np.log10(0.19), 32),
            "xscale": "log",
            "ticks": [0.05, 0.10, 0.18],
            "ticklabels": ["0.05", "0.10", "0.18"],
            "series": [
                (lambda row: np.asarray(row["fesc_dtm"], dtype=float), FID, "-", "DTM"),
                (lambda row: np.asarray(row["fesc_df"], dtype=float), BLUE, "--", "dustfree"),
            ],
        },
        {
            "label": r"$A_{50}$",
            "bins": np.linspace(0.23, 0.505, 36),
            "xscale": "linear",
            "ticks": [0.30, 0.40, 0.50],
            "ticklabels": ["0.30", "0.40", "0.50"],
            "series": [(lambda row: np.asarray(row["a50"], dtype=float), BLUE, "-", None)],
        },
        {
            "label": "Gini",
            "bins": np.linspace(0.0, 0.42, 34),
            "xscale": "linear",
            "ticks": [0.0, 0.2, 0.4],
            "ticklabels": ["0.0", "0.2", "0.4"],
            "series": [(lambda row: np.asarray(row["gini"], dtype=float), BLUE, "-", None)],
        },
        {
            "label": "dust loss",
            "bins": np.linspace(0.0, 0.75, 34),
            "xscale": "linear",
            "ticks": [0.0, 0.3, 0.6],
            "ticklabels": ["0.0", "0.3", "0.6"],
            "series": [(lambda row: np.asarray(row["dust_supp"], dtype=float), RED, "-", None)],
        },
    ]

    def draw_density(
        ax: plt.Axes, values: np.ndarray, bins: np.ndarray, color: str, ls: str = "-", label: str | None = None
    ) -> None:
        vals = np.asarray(values, dtype=float)
        vals = vals[np.isfinite(vals) & (vals >= bins[0]) & (vals <= bins[-1])]
        if vals.size < 5:
            return
        q16, q50, q84 = np.nanpercentile(vals, [16.0, 50.0, 84.0])
        ax.axvspan(q16, q84, color=color, alpha=0.045, lw=0)
        ax.axvline(q50, color=color, lw=0.62, ls=ls)
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled", color=color, alpha=0.075, lw=0)
        ax.hist(vals, bins=bins, density=True, histtype="step", color=color, lw=0.72, linestyle=ls, label=label)

    fig = plt.figure(figsize=(7.55, 6.85))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.50, 1.05], wspace=0.32)
    left = outer[0, 0].subgridspec(len(dist_specs), ncols, hspace=0.12, wspace=0.055)
    right = outer[0, 1].subgridspec(3, 1, hspace=0.13)
    fig.subplots_adjust(top=0.93)
    fig.text(
        0.31,
        0.975,
        "geometry-map subset: one column per redshift",
        ha="center",
        va="top",
        fontsize=6.7,
    )
    fig.text(
        0.77,
        0.975,
        "same redshifts: mass-bin medians",
        ha="center",
        va="top",
        fontsize=6.7,
    )

    dist_axes = np.empty((len(dist_specs), ncols), dtype=object)
    for i, spec in enumerate(dist_specs):
        for j, row in enumerate(rows):
            ax = fig.add_subplot(left[i, j])
            dist_axes[i, j] = ax
            bins = np.asarray(spec["bins"], dtype=float)
            for values_fn, color, ls, label in spec["series"]:
                draw_density(ax, values_fn(row), bins, color, ls=ls, label=label)
            ax.set_xscale(str(spec["xscale"]))
            ax.set_xlim(bins[0], bins[-1])
            ax.set_xticks(spec["ticks"])
            ax.set_xticklabels(spec["ticklabels"])
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.xaxis.get_offset_text().set_visible(False)
            ax.tick_params(axis="x", labelsize=4.9, pad=0.8)
            ax.tick_params(axis="y", left=False, right=False, labelleft=False)
            ax.set_yticks([])
            ax.yaxis.set_major_locator(mticker.NullLocator())
            ax.yaxis.set_major_formatter(mticker.NullFormatter())
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax.yaxis.get_offset_text().set_visible(False)
            ax.yaxis.get_offset_text().set_text("")
            if j == 0:
                ax.set_ylabel(str(spec["label"]), rotation=0, ha="right", va="center", labelpad=13.0, fontsize=6.0)
            if i == 0:
                ax.set_title(rf"$z={float(row['z']):.1f}$" + "\n" + rf"$N_{{\rm geom}}={len(row['gid']):,}$", fontsize=6.5, pad=2.6)
            if i == 3 and j == 0:
                ax.legend(loc="upper left", fontsize=4.9, handlelength=1.35, borderpad=0.1)
    for ax in dist_axes.flat:
        ax.set_yticks([])
        ax.yaxis.get_offset_text().set_visible(False)
        ax.yaxis.get_offset_text().set_text("")
    panel_label(dist_axes[0, 0], "(a)")

    ax_count = fig.add_subplot(right[0, 0])
    ax_escape = fig.add_subplot(right[1, 0])
    ax_geom = fig.add_subplot(right[2, 0])
    z = stats["z"]

    def side_panel_label(ax: plt.Axes, label: str) -> None:
        ax.text(
            1.0,
            1.02,
            label,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            clip_on=False,
        )

    for i, (_lo, _hi, label, color) in enumerate(mass_specs):
        y = stats["n"][i]
        ok = np.isfinite(y) & (y > 0.0)
        ax_count.plot(z[ok], y[ok], color=color, lw=1.25, marker="o", ms=2.7, label=label)
        for xval, yval in zip(z[ok], y[ok]):
            ax_count.text(xval, yval * 1.10, f"{int(yval):,}", color=color, fontsize=4.9, ha="center", va="bottom")
    side_panel_label(ax_count, "(b)")
    apply_redshift_axis(ax_count, z)
    ax_count.set_yscale("log")
    ax_count.set_ylim(20.0, max(7.0e4, np.nanmax(stats["n"]) * 1.75))
    ax_count.set_ylabel(r"$N_{\rm halo}$")
    ax_count.tick_params(labelbottom=False)
    ax_count.legend(loc="upper left", fontsize=5.6, handlelength=1.25, labelspacing=0.12, borderpad=0.1)

    ax_escape_t = ax_escape.twinx()
    for i, (_lo, _hi, _label, color) in enumerate(mass_specs):
        fesc = stats["fesc_df"][i]
        dust = stats["dust_supp"][i]
        ok_f = np.isfinite(fesc) & (fesc > 0.0)
        ok_d = np.isfinite(dust)
        ax_escape.plot(z[ok_f], fesc[ok_f], color=color, lw=1.25, marker="o", ms=2.7)
        ax_escape_t.plot(z[ok_d], dust[ok_d], color=color, lw=1.05, ls="--", marker="s", ms=2.3, alpha=0.86)
    side_panel_label(ax_escape, "(c)")
    apply_redshift_axis(ax_escape, z)
    ax_escape.set_yscale("log")
    ax_escape.set_ylim(0.055, 0.20)
    ax_escape.yaxis.set_major_locator(mticker.FixedLocator([0.06, 0.10, 0.18]))
    ax_escape.yaxis.set_major_formatter(mticker.FixedFormatter(["0.06", "0.10", "0.18"]))
    ax_escape.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_escape.set_ylabel(r"median $f_{\rm esc}^{\rm df}$")
    ax_escape_t.set_ylim(0.0, 0.62)
    ax_escape_t.set_ylabel("dust loss", color="0.35", labelpad=2.0)
    ax_escape_t.tick_params(axis="y", colors="0.35")
    ax_escape.tick_params(labelbottom=False)
    ax_escape.text(
        0.045,
        0.91,
        r"solid: $f_{\rm esc}$" + "\n" + "dashed: dust loss",
        transform=ax_escape.transAxes,
        fontsize=5.7,
        ha="left",
        va="top",
    )

    ax_geom_t = ax_geom.twinx()
    for i, (_lo, _hi, _label, color) in enumerate(mass_specs):
        a50 = stats["a50"][i]
        gini = stats["gini"][i]
        ok_a = np.isfinite(a50)
        ok_g = np.isfinite(gini)
        ax_geom.plot(z[ok_a], a50[ok_a], color=color, lw=1.25, marker="o", ms=2.7)
        ax_geom_t.plot(z[ok_g], gini[ok_g], color=color, lw=1.05, ls="--", marker="s", ms=2.3, alpha=0.86)
    side_panel_label(ax_geom, "(d)")
    apply_redshift_axis(ax_geom, z, xlabel=True)
    ax_geom.set_ylim(0.25, 0.505)
    ax_geom_t.set_ylim(0.0, 0.24)
    ax_geom.set_ylabel(r"median $A_{50}^{\rm df}$")
    ax_geom_t.set_ylabel("Gini", color="0.35", labelpad=2.0)
    ax_geom_t.tick_params(axis="y", colors="0.35")
    ax_geom.text(
        0.045,
        0.92,
        r"solid: $A_{50}$" + "\n" + "dashed: Gini",
        transform=ax_geom.transAxes,
        fontsize=5.7,
        ha="left",
        va="top",
    )

    savefig(fig, "fig04b_geometry_sample_synthesis")


def active_driver_xlim(stats: np.lib.npyio.NpzFile, snaps: list[int], min_count: int = 50) -> tuple[float, float]:
    x = np.asarray(stats["logeff_centers"], dtype=float)
    active = np.zeros_like(x, dtype=bool)
    for snap in snaps:
        key = f"snap{snap:03d}"
        if f"{key}_all_count_eff" in stats.files:
            active |= np.asarray(stats[f"{key}_all_count_eff"]) >= min_count
    if not np.any(active):
        return float(np.nanmin(x)), float(np.nanmax(x))
    vals = x[active]
    return float(max(np.nanmin(x), np.nanmin(vals) - 0.25)), float(min(np.nanmax(x), np.nanmax(vals) + 0.25))


def plot_compactness_drivers() -> None:
    stats = np.load(require(DRIVER_CACHE))
    snaps = [snap for snap in [48, 57, 92, 121] if f"snap{snap:03d}_z" in stats.files]
    x_log = np.asarray(stats["logeff_centers"], dtype=float)
    x = 10.0**x_log
    logf_centers = np.asarray(stats["logf_centers"], dtype=float)
    dust_centers = np.asarray(stats["dust_ratio_centers"], dtype=float)
    xlim_log = active_driver_xlim(stats, snaps)
    xlim = (10.0**xlim_log[0], 10.0**xlim_log[1])
    compactness_label = r"${\rm SFR}_{200}/(M_{\rm gas}R_{200}^{2})$"

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.1), constrained_layout=True, sharex=True)

    ax = axes[0, 0]
    for snap in snaps:
        key = f"snap{snap:03d}"
        st = snap_style(stats, snap)
        count = np.asarray(stats[f"{key}_all_count_eff"], dtype=float)
        q = hist_quantiles(logf_centers, np.asarray(stats[f"{key}_all_fesc_hist"], dtype=float))
        ok = (count >= 50) & np.isfinite(q[:, 1])
        q_fesc = 10.0**q[ok]
        ax.fill_between(x[ok], q_fesc[:, 0], q_fesc[:, 2], color=st["color"], alpha=0.10, lw=0)
        ax.plot(x[ok], q_fesc[:, 1], color=st["color"], lw=1.2, label=st["label"])
    ax.set_xlim(*xlim)
    ax.set_yscale("log")
    ax.set_ylim(10.0**-2.15, 10.0**-0.55)
    ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}$")
    ax.legend(loc="lower right", handlelength=1.3)
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    for snap in snaps:
        key = f"snap{snap:03d}"
        st = snap_style(stats, snap)
        count = np.asarray(stats[f"{key}_all_count_eff"], dtype=float)
        leaker = ratio(stats[f"{key}_all_leaker_005"], count)
        ok = (count >= 50) & np.isfinite(leaker)
        ax.plot(x[ok], leaker[ok], color=st["color"], lw=1.2, label=st["label"])
    ax.set_xlim(*xlim)
    ax.set_ylim(0.60, 1.02)
    ax.set_ylabel(r"$P(f_{\rm esc}>0.05)$")
    panel_label(ax, "(b)")

    ax = axes[1, 0]
    for snap in snaps:
        key = f"snap{snap:03d}"
        st = snap_style(stats, snap)
        escaped = np.asarray(stats[f"{key}_escaped_eff"], dtype=float)
        y = ratio(escaped, np.nansum(escaped))
        ok = np.isfinite(y) & (y > 0)
        ax.plot(x[ok], y[ok], color=st["color"], lw=1.2, label=st["label"])
    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 0.44)
    ax.set_xlabel(compactness_label)
    ax.set_ylabel("Escaped-photon contribution")
    panel_label(ax, "(c)")

    ax = axes[1, 1]
    for snap in snaps:
        key = f"snap{snap:03d}"
        st = snap_style(stats, snap)
        hist = np.asarray(stats[f"{key}_all_dust_ratio_hist"], dtype=float)
        count = np.nansum(hist, axis=1)
        q = hist_quantiles(dust_centers, hist)
        ok = (count >= 50) & np.isfinite(q[:, 1])
        ax.fill_between(x[ok], q[ok, 0], q[ok, 2], color=st["color"], alpha=0.10, lw=0)
        ax.plot(x[ok], q[ok, 1], color=st["color"], lw=1.2, label=st["label"])
    ax.axhline(1.0, color="0.45", lw=0.75, ls=":")
    ax.set_xlim(*xlim)
    ax.set_ylim(0.94, 1.03)
    ax.set_xlabel(compactness_label)
    ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$")
    panel_label(ax, "(d)")

    for ax in axes.flat:
        ax.set_xscale("log")
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    savefig(fig, "fig05_compactness_drivers")


def write_manifest() -> None:
    scalar = np.load(require(SCALAR_CACHE))
    order = z_order_desc(scalar["z"])
    z = scalar["z"][order]
    fesc = ratio(scalar["total_esc"][order], scalar["total_int"][order])

    lines = [
        "Modern computational-astrophysics LyC figure series",
        "=" * 56,
        "",
        "Output directory:",
        f"  {OUT_DIR}",
        "",
        "Figures:",
        "  fig01_global_lyc_budget: global photon budget, full-box and 100 cMpc variance, dust suppression.",
        "  fig02_halo_mass_budget: halo mass scale, high-mass contribution, fesc(M), rare massive leaker tail.",
        "  fig03_stellar_sources_dust: per-star age origin and dust transmission.",
        "  fig04_geometry_anisotropy: full-catalog Ndot-fesc background, massive angular-map haloes, and normalized fesc(mu) shape classes.",
        "  fig04b_geometry_sample_synthesis: geometry-sample distributions plus mass-redshift count, escape, dust, A50, and Gini trends.",
        "  fig05_compactness_drivers: effective SFR surface density as a driver of leakers and escaped photons.",
        "  fig06a_redshift_halo_stellar_stack: young-star excess, fesc plus escaped share, and escaped-photon mass thresholds.",
        "  fig06b_halo_mass_escape_stack: halo-mass fesc with dustfree overlay and bright-end escaped-photon CDF.",
        "",
        "Primary data products:",
        f"  {SCALAR_CACHE}",
        f"  {SUBBOX_CACHE}",
        f"  {STAR_CACHE}",
        f"  {FULL_STATS_CACHE}",
        f"  {GEOM_CACHE}",
        f"  {GEOM_EXPLORATION_CACHE}",
        f"  {DRIVER_CACHE}",
        "",
        "Style:",
        "  serif + Computer Modern math, inward ticks on all sides, no titles or gridlines,",
        "  black fiducial DTM curves, muted colourblind-safe comparison curves,",
        "  transparent 16-84 percentile bands where available, physical quantities on log-scaled axes.",
        "",
        "Selected global fiducial values:",
        "  z    <fesc>_Ndot",
    ]
    for zz, ff in zip(z, fesc):
        lines.append(f"  {zz:5.2f}  {ff:8.4f}")

    path = OUT_DIR / "README_modern_astrophysics_series.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {path}", flush=True)


def main() -> None:
    setup_style()
    plot_global_budget()
    plot_halo_mass_budget()
    plot_stellar_sources_and_dust()
    plot_halo_stellar_nested_panels()
    plot_halo_mass_fesc_sweep()
    plot_geometry_anisotropy()
    plot_geometry_sample_synthesis()
    plot_compactness_drivers()
    write_manifest()


if __name__ == "__main__":
    main()
