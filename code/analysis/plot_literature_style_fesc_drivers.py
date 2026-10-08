#!/usr/bin/env python3
"""
Literature-style fesc driver figures for Lumina.

The figure language follows common choices in Yeh+2023, SPHINX/FIRE, Katz+2023,
and TNG50: direct physical planes, mass-bin conditioning, leaker fractions, and
escaped-photon contribution functions.  No residual axes are used.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
CAT_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "final_lumina_science"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "literature_style_fesc_drivers"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CACHE = CACHE_DIR / "literature_style_fesc_driver_stats_no086_v1.npz"

F_ESC_CLOUD = 0.18
SNAPS = [48, 57, 80, 121]
PANEL_SNAPS = [48, 57, 80, 121]

LOGEFF_EDGES = np.linspace(-15.8, -9.0, 35)
LOGEFF_CENTERS = 0.5 * (LOGEFF_EDGES[:-1] + LOGEFF_EDGES[1:])
LOGF_EDGES = np.linspace(-5.0, -0.70, 87)
LOGF_CENTERS = 0.5 * (LOGF_EDGES[:-1] + LOGF_EDGES[1:])
DUST_RATIO_EDGES = np.linspace(0.0, 1.15, 70)
DUST_RATIO_CENTERS = 0.5 * (DUST_RATIO_EDGES[:-1] + DUST_RATIO_EDGES[1:])

MASS_BINS = [
    (8.0, 10.5, r"$8.0\leq\log M_{\rm halo}<10.5$", "#64748b"),
    (10.5, 11.0, r"$10.5\leq\log M_{\rm halo}<11.0$", "#059669"),
    (11.0, 11.5, r"$11.0\leq\log M_{\rm halo}<11.5$", "#ea580c"),
    (11.5, 13.5, r"$\log M_{\rm halo}\geq11.5$", "#7c3aed"),
]

Z_COLORS = {
    48: "#0891b2",
    57: "#059669",
    80: "#ca8a04",
    121: "#be123c",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.6,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.1,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 260,
        }
    )


def catalog_path(snap: int, variant: str) -> Path:
    return CAT_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def ratio(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def weighted_quantiles_from_hist(y_centers: np.ndarray, hist: np.ndarray) -> np.ndarray:
    out = np.full((hist.shape[0], 3), np.nan)
    for i, weights in enumerate(hist):
        ok = np.isfinite(weights) & (weights > 0)
        if np.count_nonzero(ok) == 0:
            continue
        y = y_centers[ok]
        w = weights[ok]
        cdf = np.cumsum(w) / np.sum(w)
        out[i] = np.interp([0.16, 0.50, 0.84], cdf, y)
    return out


def compute_cache() -> None:
    n_mass = len(MASS_BINS)
    n_eff = len(LOGEFF_CENTERS)
    n_logf = len(LOGF_CENTERS)
    n_dust = len(DUST_RATIO_CENTERS)

    payload: dict[str, np.ndarray | float | int] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logeff_edges": LOGEFF_EDGES,
        "logeff_centers": LOGEFF_CENTERS,
        "logf_edges": LOGF_EDGES,
        "logf_centers": LOGF_CENTERS,
        "dust_ratio_edges": DUST_RATIO_EDGES,
        "dust_ratio_centers": DUST_RATIO_CENTERS,
        "mass_bins": np.asarray([(lo, hi) for lo, hi, _label, _color in MASS_BINS], dtype=float),
    }

    for snap in SNAPS:
        dtm_path = catalog_path(snap, "dtm")
        df_path = catalog_path(snap, "dustfree")
        print(f"[read] snap{snap:03d}", flush=True)
        with h5py.File(dtm_path, "r", rdcc_nbytes=256 * 1024 * 1024) as fd, h5py.File(
            df_path, "r", rdcc_nbytes=256 * 1024 * 1024
        ) as ff:
            z = float(fd.attrs["Redshift"])
            h = float(fd.attrs["HubbleParam"])
            unit_mass = 1.0e10 / h
            n_total = min(len(fd["M_200"]), len(ff["M_200"]))

            fesc_hist = np.zeros((n_mass, n_eff, n_logf), dtype=np.float64)
            count_eff = np.zeros((n_mass, n_eff), dtype=np.float64)
            leaker_005 = np.zeros_like(count_eff)
            leaker_010 = np.zeros_like(count_eff)
            all_fesc_hist = np.zeros((n_eff, n_logf), dtype=np.float64)
            all_count_eff = np.zeros(n_eff, dtype=np.float64)
            all_leaker_005 = np.zeros(n_eff, dtype=np.float64)
            all_leaker_010 = np.zeros(n_eff, dtype=np.float64)
            escaped_eff = np.zeros(n_eff, dtype=np.float64)
            intrinsic_eff = np.zeros(n_eff, dtype=np.float64)
            dust_ratio_hist = np.zeros((n_mass, n_eff, n_dust), dtype=np.float64)
            all_dust_ratio_hist = np.zeros((n_eff, n_dust), dtype=np.float64)
            dust_esc_dtm = np.zeros((n_mass, n_eff), dtype=np.float64)
            dust_esc_df = np.zeros((n_mass, n_eff), dtype=np.float64)

            step = 850_000
            for start in range(0, n_total, step):
                stop = min(start + step, n_total)
                if start and start % (step * 10) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                mhalo = np.asarray(fd["M_200"][start:stop], dtype=np.float64) * unit_mass
                mgas = np.asarray(fd["M_gas"][start:stop], dtype=np.float64) * unit_mass
                sfr = np.asarray(fd["SFR_200"][start:stop], dtype=np.float64)
                r200 = np.asarray(fd["R_200"][start:stop], dtype=np.float64) / h / (1.0 + z)
                ndot = np.asarray(fd["Ndot_int"][start:stop], dtype=np.float64)
                fesc_dtm = np.asarray(fd["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                fesc_df = np.asarray(ff["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD

                valid = (
                    (mhalo > 0)
                    & (mgas > 0)
                    & (sfr > 0)
                    & (r200 > 0)
                    & (ndot > 0)
                    & np.isfinite(fesc_dtm)
                    & np.isfinite(fesc_df)
                )
                if np.count_nonzero(valid) == 0:
                    continue

                logm = np.log10(mhalo[valid])
                eff = sfr[valid] / mgas[valid] / r200[valid] ** 2
                logeff = np.log10(np.clip(eff, 10**LOGEFF_EDGES[0], 10**LOGEFF_EDGES[-1]))
                logf = np.log10(np.clip(fesc_dtm[valid], 10**LOGF_EDGES[0], 10**LOGF_EDGES[-1]))
                fesc_valid = fesc_dtm[valid]
                fesc_df_valid = fesc_df[valid]
                ndot_valid = ndot[valid]
                escaped = ndot_valid * np.clip(fesc_valid, 0.0, None)
                intrinsic = ndot_valid

                all_fesc_hist += np.histogram2d(logeff, logf, bins=[LOGEFF_EDGES, LOGF_EDGES])[0]
                all_count_eff += np.histogram(logeff, bins=LOGEFF_EDGES)[0]
                all_leaker_005 += np.histogram(logeff, bins=LOGEFF_EDGES, weights=(fesc_valid > 0.05).astype(float))[0]
                all_leaker_010 += np.histogram(logeff, bins=LOGEFF_EDGES, weights=(fesc_valid > 0.10).astype(float))[0]
                escaped_eff += np.histogram(logeff, bins=LOGEFF_EDGES, weights=escaped)[0]
                intrinsic_eff += np.histogram(logeff, bins=LOGEFF_EDGES, weights=intrinsic)[0]

                all_df_positive = fesc_df_valid > 0
                if np.count_nonzero(all_df_positive):
                    all_ratio_vals = np.clip(fesc_valid[all_df_positive] / fesc_df_valid[all_df_positive], 0.0, DUST_RATIO_EDGES[-1])
                    all_dust_ratio_hist += np.histogram2d(
                        logeff[all_df_positive], all_ratio_vals, bins=[LOGEFF_EDGES, DUST_RATIO_EDGES]
                    )[0]

                for i, (lo, hi, _label, _color) in enumerate(MASS_BINS):
                    m = (logm >= lo) & (logm < hi)
                    if np.count_nonzero(m) == 0:
                        continue
                    fesc_hist[i] += np.histogram2d(logeff[m], logf[m], bins=[LOGEFF_EDGES, LOGF_EDGES])[0]
                    count_eff[i] += np.histogram(logeff[m], bins=LOGEFF_EDGES)[0]
                    fesc_mass = fesc_valid[m]
                    leaker_005[i] += np.histogram(logeff[m], bins=LOGEFF_EDGES, weights=(fesc_mass > 0.05).astype(float))[0]
                    leaker_010[i] += np.histogram(logeff[m], bins=LOGEFF_EDGES, weights=(fesc_mass > 0.10).astype(float))[0]

                    df_positive = fesc_df_valid[m] > 0
                    if np.count_nonzero(df_positive):
                        ratio_vals = np.clip(fesc_valid[m][df_positive] / fesc_df_valid[m][df_positive], 0.0, DUST_RATIO_EDGES[-1])
                        dust_ratio_hist[i] += np.histogram2d(
                            logeff[m][df_positive], ratio_vals, bins=[LOGEFF_EDGES, DUST_RATIO_EDGES]
                        )[0]
                        dust_esc_dtm[i] += np.histogram(
                            logeff[m][df_positive],
                            bins=LOGEFF_EDGES,
                            weights=ndot_valid[m][df_positive] * fesc_valid[m][df_positive],
                        )[0]
                        dust_esc_df[i] += np.histogram(
                            logeff[m][df_positive],
                            bins=LOGEFF_EDGES,
                            weights=ndot_valid[m][df_positive] * fesc_df_valid[m][df_positive],
                        )[0]

        key = f"snap{snap:03d}"
        payload[f"{key}_z"] = z
        payload[f"{key}_fesc_hist"] = fesc_hist
        payload[f"{key}_count_eff"] = count_eff
        payload[f"{key}_leaker_005"] = leaker_005
        payload[f"{key}_leaker_010"] = leaker_010
        payload[f"{key}_all_fesc_hist"] = all_fesc_hist
        payload[f"{key}_all_count_eff"] = all_count_eff
        payload[f"{key}_all_leaker_005"] = all_leaker_005
        payload[f"{key}_all_leaker_010"] = all_leaker_010
        payload[f"{key}_escaped_eff"] = escaped_eff
        payload[f"{key}_intrinsic_eff"] = intrinsic_eff
        payload[f"{key}_dust_ratio_hist"] = dust_ratio_hist
        payload[f"{key}_all_dust_ratio_hist"] = all_dust_ratio_hist
        payload[f"{key}_dust_esc_dtm"] = dust_esc_dtm
        payload[f"{key}_dust_esc_df"] = dust_esc_df

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)


def load_stats() -> np.lib.npyio.NpzFile:
    if not CACHE.exists():
        compute_cache()
    return np.load(CACHE)


def panel_grid():
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.25), sharex=True, constrained_layout=True)
    return fig, axes.ravel()


def panel_snaps(stats: np.lib.npyio.NpzFile) -> list[int]:
    snaps = [int(s) for s in PANEL_SNAPS if f"snap{int(s):03d}_z" in stats.files]
    return sorted(snaps, key=lambda s: float(stats[f"snap{s:03d}_z"]), reverse=True)


def active_logeff_xlim(stats: np.lib.npyio.NpzFile, min_count: int = 50, pad: float = 0.25) -> tuple[float, float]:
    active = np.zeros_like(LOGEFF_CENTERS, dtype=bool)
    for snap in panel_snaps(stats):
        key = f"snap{snap:03d}"
        if f"{key}_all_count_eff" in stats.files:
            active |= stats[f"{key}_all_count_eff"] >= min_count
        active |= np.any(stats[f"{key}_count_eff"] >= min_count, axis=0)
    if not np.any(active):
        return float(LOGEFF_EDGES[0]), float(LOGEFF_EDGES[-1])
    x = LOGEFF_CENTERS[active]
    return float(max(LOGEFF_EDGES[0], np.nanmin(x) - pad)), float(min(LOGEFF_EDGES[-1], np.nanmax(x) + pad))


def format_panel(ax, z: float, xlim: tuple[float, float], ylabel: str | None = None) -> None:
    ax.text(0.94, 0.93, rf"$z={z:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=8.2)
    ax.set_xlim(*xlim)
    if ylabel:
        ax.set_ylabel(ylabel)


def set_bottom_xlabels(axes: np.ndarray, n_active: int) -> None:
    for idx, ax in enumerate(axes[:n_active]):
        if idx >= 3:
            ax.set_xlabel(r"$\log({\rm SFR}_{200}/M_{\rm gas}/R_{200}^2)$")


def mass_bin_legend_handles() -> list[Line2D]:
    return [Line2D([], [], color="0.05", lw=1.7, label="all valid haloes")] + [
        Line2D([], [], color=color, lw=1.5, label=label) for _lo, _hi, label, color in MASS_BINS
    ]


def plot_fesc_mass_bins(stats: np.lib.npyio.NpzFile) -> None:
    fig, axes = panel_grid()
    xlim = active_logeff_xlim(stats)
    for ax, snap in zip(axes, panel_snaps(stats)):
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        all_count = stats[f"{key}_all_count_eff"]
        all_q = weighted_quantiles_from_hist(LOGF_CENTERS, stats[f"{key}_all_fesc_hist"])
        all_ok = (all_count >= 50) & np.isfinite(all_q[:, 1])
        if np.count_nonzero(all_ok) >= 2:
            ax.fill_between(LOGEFF_CENTERS[all_ok], all_q[all_ok, 0], all_q[all_ok, 2], color="0.15", alpha=0.08, lw=0)
            ax.plot(LOGEFF_CENTERS[all_ok], all_q[all_ok, 1], color="0.05", lw=1.65, label="all valid haloes")
        for i, (_lo, _hi, label, color) in enumerate(MASS_BINS):
            hist = stats[f"{key}_fesc_hist"][i]
            count = stats[f"{key}_count_eff"][i]
            q = weighted_quantiles_from_hist(LOGF_CENTERS, hist)
            ok = (count >= 50) & np.isfinite(q[:, 1])
            if np.count_nonzero(ok) < 2:
                continue
            ax.fill_between(LOGEFF_CENTERS[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.12, lw=0)
            ax.plot(LOGEFF_CENTERS[ok], q[ok, 1], color=color, lw=1.35, label=label)
        ax.set_ylim(-1.65, -0.70)
        format_panel(ax, z, xlim, r"$\log f_{\rm esc}^{\rm DTM}$" if ax in [axes[0], axes[3]] else None)
    for ax in axes[len(panel_snaps(stats)) :]:
        ax.axis("off")
    set_bottom_xlabels(axes, len(panel_snaps(stats)))
    axes[-1].legend(handles=mass_bin_legend_handles(), loc="center", handlelength=1.5)
    fig.savefig(OUT_DIR / "fesc_vs_effective_sfr_density_mass_bins.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {OUT_DIR / 'fesc_vs_effective_sfr_density_mass_bins.png'}", flush=True)


def plot_leaker_fraction(stats: np.lib.npyio.NpzFile) -> None:
    fig, axes = panel_grid()
    xlim = active_logeff_xlim(stats)
    for ax, snap in zip(axes, panel_snaps(stats)):
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        all_count = stats[f"{key}_all_count_eff"]
        all_leaker = stats[f"{key}_all_leaker_010"]
        all_frac = ratio(all_leaker, all_count)
        all_err = np.sqrt(np.clip(all_frac * (1.0 - all_frac), 0.0, None) / np.maximum(all_count, 1.0))
        all_ok = (all_count >= 50) & np.isfinite(all_frac)
        if np.count_nonzero(all_ok) >= 2:
            ax.fill_between(
                LOGEFF_CENTERS[all_ok],
                np.clip(all_frac[all_ok] - all_err[all_ok], 0, 1),
                np.clip(all_frac[all_ok] + all_err[all_ok], 0, 1),
                color="0.15",
                alpha=0.08,
                lw=0,
            )
            ax.plot(LOGEFF_CENTERS[all_ok], all_frac[all_ok], color="0.05", lw=1.65, label="all valid haloes")
        count = stats[f"{key}_count_eff"]
        leaker = stats[f"{key}_leaker_010"]
        for i, (_lo, _hi, label, color) in enumerate(MASS_BINS):
            frac = ratio(leaker[i], count[i])
            n = count[i]
            err = np.sqrt(np.clip(frac * (1.0 - frac), 0.0, None) / np.maximum(n, 1.0))
            ok = (n >= 50) & np.isfinite(frac)
            if np.count_nonzero(ok) < 2:
                continue
            ax.fill_between(LOGEFF_CENTERS[ok], np.clip(frac[ok] - err[ok], 0, 1), np.clip(frac[ok] + err[ok], 0, 1), color=color, alpha=0.10, lw=0)
            ax.plot(LOGEFF_CENTERS[ok], frac[ok], color=color, lw=1.35, label=label)
        ax.set_ylim(0.0, 1.02)
        format_panel(ax, z, xlim, r"$P(f_{\rm esc}^{\rm DTM}>0.10)$" if ax in [axes[0], axes[3]] else None)
    for ax in axes[len(panel_snaps(stats)) :]:
        ax.axis("off")
    set_bottom_xlabels(axes, len(panel_snaps(stats)))
    axes[-1].legend(handles=mass_bin_legend_handles(), loc="center", handlelength=1.5)
    fig.savefig(OUT_DIR / "leaker_fraction_vs_effective_sfr_density.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {OUT_DIR / 'leaker_fraction_vs_effective_sfr_density.png'}", flush=True)


def plot_escaped_contribution(stats: np.lib.npyio.NpzFile) -> None:
    fig, ax = plt.subplots(figsize=(3.75, 2.95))
    xlim = active_logeff_xlim(stats)
    for snap in panel_snaps(stats):
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        escaped = np.asarray(stats[f"{key}_escaped_eff"], dtype=float)
        total = np.nansum(escaped)
        if total <= 0:
            continue
        cumulative_high = np.cumsum(escaped[::-1])[::-1] / total
        ax.plot(LOGEFF_CENTERS, cumulative_high, color=Z_COLORS[snap], lw=1.45, label=rf"$z={z:.1f}$")
    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"$\log({\rm SFR}_{200}/M_{\rm gas}/R_{200}^2)$ threshold")
    ax.set_ylabel("Escaped-photon share above threshold")
    ax.legend(loc="lower left", handlelength=1.5)
    fig.savefig(OUT_DIR / "escaped_photon_contribution_vs_effective_sfr_density.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {OUT_DIR / 'escaped_photon_contribution_vs_effective_sfr_density.png'}", flush=True)


def plot_dust_transmission_mass_bins(stats: np.lib.npyio.NpzFile) -> None:
    fig, axes = panel_grid()
    xlim = active_logeff_xlim(stats)
    for ax, snap in zip(axes, panel_snaps(stats)):
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        all_hist = stats[f"{key}_all_dust_ratio_hist"]
        all_n = np.sum(all_hist, axis=1)
        all_q = weighted_quantiles_from_hist(DUST_RATIO_CENTERS, all_hist)
        all_ok = (all_n >= 50) & np.isfinite(all_q[:, 1])
        if np.count_nonzero(all_ok) >= 2:
            ax.fill_between(LOGEFF_CENTERS[all_ok], all_q[all_ok, 0], all_q[all_ok, 2], color="0.15", alpha=0.08, lw=0)
            ax.plot(LOGEFF_CENTERS[all_ok], all_q[all_ok, 1], color="0.05", lw=1.65, label="all valid haloes")
        for i, (_lo, _hi, label, color) in enumerate(MASS_BINS):
            hist = stats[f"{key}_dust_ratio_hist"][i]
            n = np.sum(hist, axis=1)
            q = weighted_quantiles_from_hist(DUST_RATIO_CENTERS, hist)
            ok = (n >= 50) & np.isfinite(q[:, 1])
            if np.count_nonzero(ok) < 2:
                continue
            ax.fill_between(LOGEFF_CENTERS[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.12, lw=0)
            ax.plot(LOGEFF_CENTERS[ok], q[ok, 1], color=color, lw=1.35, label=label)
        ax.axhline(1.0, color="0.35", lw=0.8, ls=":")
        ax.set_ylim(0.35, 1.05)
        format_panel(ax, z, xlim, r"$f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$" if ax in [axes[0], axes[3]] else None)
    for ax in axes[len(panel_snaps(stats)) :]:
        ax.axis("off")
    set_bottom_xlabels(axes, len(panel_snaps(stats)))
    axes[-1].legend(handles=mass_bin_legend_handles(), loc="center", handlelength=1.5)
    fig.savefig(OUT_DIR / "dust_transmission_vs_effective_sfr_density_mass_bins.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {OUT_DIR / 'dust_transmission_vs_effective_sfr_density_mass_bins.png'}", flush=True)


def write_summary(stats: np.lib.npyio.NpzFile) -> None:
    lines = [
        "Literature-style fesc driver figures",
        "=" * 38,
        "All figures use direct physical quantities and mass-bin conditioning rather than residual axes.",
        "Leakers are defined as fesc_DTM > 0.10 after applying fesc_cloud=0.18.",
        "",
        "snap z total_escaped_fraction_from_logeff>-12 total_high_leaker_fraction",
    ]
    for snap in panel_snaps(stats):
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        escaped = stats[f"{key}_escaped_eff"]
        count = stats[f"{key}_all_count_eff"]
        leaker = stats[f"{key}_all_leaker_010"]
        hi_eff = LOGEFF_CENTERS > -12.0
        escaped_share = float(ratio(np.nansum(escaped[hi_eff]), np.nansum(escaped)))
        leaker_frac = float(ratio(np.nansum(leaker), np.nansum(count)))
        lines.append(f"{snap:03d} {z:5.2f} {escaped_share:9.3f} {leaker_frac:9.3f}")
    out = OUT_DIR / "literature_style_fesc_drivers_summary.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)


def main() -> None:
    setup_style()
    stats = load_stats()
    plot_fesc_mass_bins(stats)
    plot_leaker_fraction(stats)
    plot_escaped_contribution(stats)
    plot_dust_transmission_mass_bins(stats)
    write_summary(stats)


if __name__ == "__main__":
    main()
