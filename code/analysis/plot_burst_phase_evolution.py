#!/usr/bin/env python3
"""
Stacked burst-phase evolution for a fixed halo-mass bin.

This is a population-level diagnostic, not a merger-tree track.  It asks whether
the redshift evolution of SFR, intrinsic ionizing production, escape fraction,
and escaped ionizing production peak at the same time for comparable halos.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANT = "dtm"
F_ESC_CLOUD = 0.18
MASS_BIN = (11.35, 11.85)
CHUNK = 1_500_000


@dataclass
class SnapStats:
    snap: int
    z: float
    time_gyr: float
    n_halos: int
    sfr_p16: float
    sfr_med: float
    sfr_p84: float
    ndot_p16: float
    ndot_med: float
    ndot_p84: float
    fesc_p16: float
    fesc_med: float
    fesc_p84: float
    fesc_nw: float
    nesc_p16: float
    nesc_med: float
    nesc_p84: float
    sfr_sum: float
    ndot_sum: float
    nesc_sum: float


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.82,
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


def available_snaps() -> list[int]:
    snaps: list[int] = []
    pattern = re.compile(r"ion_(\d{3})_" + re.escape(VARIANT) + r"\.hdf5$")
    for path in CATALOG_DIR.glob(f"ion_*_{VARIANT}.hdf5"):
        match = pattern.match(path.name)
        if match:
            snaps.append(int(match.group(1)))
    return sorted(set(snaps))


def cosmic_time_gyr(z: float, omega_m: float, omega_l: float, h: float) -> float:
    """Flat LCDM age at redshift z in Gyr."""
    a = 1.0 / (1.0 + z)
    hubble_time_gyr = 9.778 / h
    if omega_l <= 0.0:
        return float(2.0 / (3.0 * np.sqrt(omega_m)) * hubble_time_gyr * a ** 1.5)
    prefactor = 2.0 / (3.0 * np.sqrt(omega_l))
    arg = np.sqrt(omega_l / omega_m) * a ** 1.5
    return float(hubble_time_gyr * prefactor * np.arcsinh(arg))


def finite_log_percentiles(values: np.ndarray, floor: float) -> tuple[float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    vals = np.log10(np.clip(vals, floor, None))
    return tuple(float(x) for x in np.nanpercentile(vals, [16.0, 50.0, 84.0]))


def finite_percentiles(values: np.ndarray) -> tuple[float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    return tuple(float(x) for x in np.nanpercentile(vals, [16.0, 50.0, 84.0]))


def read_snap_stats(snap: int) -> SnapStats | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not path.exists():
        return None

    sfr_chunks: list[np.ndarray] = []
    ndot_chunks: list[np.ndarray] = []
    fesc_chunks: list[np.ndarray] = []
    nesc_chunks: list[np.ndarray] = []

    try:
        handle_cm = h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024)
    except OSError as exc:
        print(f"[skip {snap:03d}] could not open {path.name}: {exc}", flush=True)
        return None

    with handle_cm as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        omega_m = float(handle.attrs["Omega0"])
        omega_l = float(handle.attrs["OmegaLambda"])
        time_gyr = cosmic_time_gyr(z, omega_m, omega_l, h)
        n_total = int(handle["M_200"].shape[0])

        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            slc = slice(start, stop)
            mhalo = np.asarray(handle["M_200"][slc], dtype=np.float64) * 1.0e10 / h
            with np.errstate(divide="ignore", invalid="ignore"):
                log_mhalo = np.log10(mhalo)
            sel = (
                (log_mhalo >= MASS_BIN[0])
                & (log_mhalo < MASS_BIN[1])
                & np.isfinite(log_mhalo)
            )
            if not np.any(sel):
                continue

            sfr = np.asarray(handle["SFR_200"][slc], dtype=np.float64)[sel]
            ndot = np.asarray(handle["Ndot_int"][slc], dtype=np.float64)[sel]
            fesc = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"][slc], dtype=np.float64)[sel], 0.0, 1.0)
            valid = np.isfinite(sfr) & np.isfinite(ndot) & np.isfinite(fesc) & (ndot > 0.0)
            if not np.any(valid):
                continue
            sfr = np.clip(sfr[valid], 0.0, None)
            ndot = ndot[valid]
            fesc = fesc[valid]
            nesc = ndot * fesc
            sfr_chunks.append(sfr)
            ndot_chunks.append(ndot)
            fesc_chunks.append(fesc)
            nesc_chunks.append(nesc)

    if not ndot_chunks:
        return None

    sfr_all = np.concatenate(sfr_chunks)
    ndot_all = np.concatenate(ndot_chunks)
    fesc_all = np.concatenate(fesc_chunks)
    nesc_all = np.concatenate(nesc_chunks)
    sfr_p16, sfr_med, sfr_p84 = finite_log_percentiles(sfr_all, 1.0e-5)
    ndot_p16, ndot_med, ndot_p84 = finite_log_percentiles(ndot_all, 1.0)
    fesc_p16, fesc_med, fesc_p84 = finite_percentiles(fesc_all)
    nesc_p16, nesc_med, nesc_p84 = finite_log_percentiles(nesc_all, 1.0)
    fesc_nw = float(np.average(fesc_all, weights=ndot_all)) if np.sum(ndot_all) > 0.0 else np.nan

    return SnapStats(
        snap=snap,
        z=z,
        time_gyr=time_gyr,
        n_halos=int(ndot_all.size),
        sfr_p16=sfr_p16,
        sfr_med=sfr_med,
        sfr_p84=sfr_p84,
        ndot_p16=ndot_p16,
        ndot_med=ndot_med,
        ndot_p84=ndot_p84,
        fesc_p16=fesc_p16,
        fesc_med=fesc_med,
        fesc_p84=fesc_p84,
        fesc_nw=fesc_nw,
        nesc_p16=nesc_p16,
        nesc_med=nesc_med,
        nesc_p84=nesc_p84,
        sfr_sum=float(np.sum(sfr_all)),
        ndot_sum=float(np.sum(ndot_all)),
        nesc_sum=float(np.sum(nesc_all)),
    )


def collect_stats() -> list[SnapStats]:
    rows: list[SnapStats] = []
    for snap in available_snaps():
        stats = read_snap_stats(snap)
        if stats is not None and stats.n_halos >= 20:
            rows.append(stats)
            print(f"[snap {snap:03d}] z={stats.z:.2f} N={stats.n_halos:,}", flush=True)
        elif stats is not None:
            print(f"[skip {snap:03d}] only N={stats.n_halos:,} in mass bin", flush=True)
    rows.sort(key=lambda row: row.time_gyr)
    return rows


def arrays(rows: list[SnapStats], field: str) -> np.ndarray:
    return np.asarray([getattr(row, field) for row in rows], dtype=np.float64)


def add_redshift_axis(ax: plt.Axes, times: np.ndarray, redshifts: np.ndarray) -> None:
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    if times.size <= 7:
        idx = np.arange(times.size)
    else:
        idx = np.linspace(0, times.size - 1, 7).round().astype(int)
    top.set_xticks(times[idx])
    top.set_xticklabels([f"{redshifts[i]:.1f}" for i in idx])
    top.set_xlabel("Redshift")
    top.tick_params(direction="in", pad=1.5)


def plot_timeseries(rows: list[SnapStats]) -> Path:
    setup_style()
    t = arrays(rows, "time_gyr")
    z = arrays(rows, "z")

    fig, axes = plt.subplots(4, 1, figsize=(4.65, 6.35), sharex=True)
    specs = [
        ("sfr", r"SFR", r"$\log\,{\rm SFR}\;(M_\odot\,{\rm yr}^{-1})$", "#2a9d8f"),
        ("ndot", r"$\dot N_{\rm int}$", r"$\log\,\dot N_{\rm int}\;({\rm s}^{-1})$", "#264653"),
        ("fesc", r"Halo $f_{\rm esc}$", r"Halo $f_{\rm esc}$", "#d95f02"),
        ("nesc", r"$\dot N_{\rm esc}$", r"$\log\,\dot N_{\rm esc}\;({\rm s}^{-1})$", "#1f5fbf"),
    ]

    for ax, (prefix, label, ylabel, color) in zip(axes, specs):
        med = arrays(rows, f"{prefix}_med")
        lo = arrays(rows, f"{prefix}_p16")
        hi = arrays(rows, f"{prefix}_p84")
        ax.fill_between(t, lo, hi, color=color, alpha=0.16, lw=0)
        ax.plot(t, med, color=color, lw=1.35, marker="o", ms=3.2, label="median")
        if prefix == "fesc":
            ax.plot(t, arrays(rows, "fesc_nw"), color="0.15", lw=1.05, ls="--", label=r"$\dot N_{\rm int}$-weighted mean")
            ax.legend(loc="upper left", handlelength=2.2)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", color="0.88", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        peak = int(np.nanargmax(med))
        ax.plot(t[peak], med[peak], marker="s", ms=3.4, mfc="white", mec=color, mew=0.85)
        ax.text(0.985, 0.82, label, transform=ax.transAxes, ha="right", va="center", fontsize=8.1)

    add_redshift_axis(axes[0], t, z)
    axes[-1].set_xlabel("Cosmic time (Gyr)")
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.075, top=0.925, hspace=0.08)
    out = OUT_DIR / "fig16_burst_phase_stacked_timeseries.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def normalize_curve(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(vals)
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    if np.count_nonzero(finite) == 0:
        return out
    lo = np.nanmin(vals[finite])
    hi = np.nanmax(vals[finite])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        out[finite] = 0.5
    else:
        out[finite] = (vals[finite] - lo) / (hi - lo)
    return out


def plot_normalized_delay(rows: list[SnapStats]) -> Path:
    setup_style()
    t = arrays(rows, "time_gyr")
    z = arrays(rows, "z")
    curves = [
        (r"SFR", arrays(rows, "sfr_med"), "#2a9d8f"),
        (r"$\dot N_{\rm int}$", arrays(rows, "ndot_med"), "#264653"),
        (r"Halo $f_{\rm esc}$", arrays(rows, "fesc_med"), "#d95f02"),
        (r"$\dot N_{\rm esc}$", arrays(rows, "nesc_med"), "#1f5fbf"),
    ]

    fig, ax = plt.subplots(figsize=(4.85, 2.75))
    for label, y, color in curves:
        yy = normalize_curve(y)
        ax.plot(t, yy, color=color, lw=1.45, marker="o", ms=3.2, label=label)
        peak = int(np.nanargmax(yy))
        ax.plot(t[peak], yy[peak], marker="s", ms=3.4, mfc="white", mec=color, mew=0.85)

    ax.set_ylabel("normalized median")
    ax.set_xlabel("Cosmic time (Gyr)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, which="major", color="0.88", lw=0.42)
    ax.legend(loc="lower right", ncol=2, handlelength=2.0, columnspacing=1.0)
    add_redshift_axis(ax, t, z)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.18, top=0.80)
    out = OUT_DIR / "fig16_burst_phase_normalized_delay.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def write_summary(rows: list[SnapStats]) -> Path:
    summary = OUT_DIR / "fig16_burst_phase_evolution_summary.txt"
    t = arrays(rows, "time_gyr")
    z = arrays(rows, "z")
    fields = [
        ("SFR_median", "sfr_med"),
        ("Ndot_int_median", "ndot_med"),
        ("fesc_median", "fesc_med"),
        ("fesc_Ndot_weighted", "fesc_nw"),
        ("Ndot_esc_median", "nesc_med"),
    ]
    lines = [
        "Stacked burst-phase evolution",
        "population-level mass-bin statistic; no merger-tree tracking",
        f"variant {VARIANT}",
        f"fesc_cloud_factor {F_ESC_CLOUD:.6f}",
        f"mass_bin_logMhalo {MASS_BIN[0]:.3f} {MASS_BIN[1]:.3f}",
        "snap z cosmic_time_Gyr N logSFR_med logNdot_int_med fesc_med fesc_Ndot_weighted logNdot_esc_med",
    ]
    for row in rows:
        lines.append(
            f"{row.snap:03d} {row.z:.8f} {row.time_gyr:.8f} {row.n_halos:d} "
            f"{row.sfr_med:.6f} {row.ndot_med:.6f} {row.fesc_med:.8f} {row.fesc_nw:.8f} {row.nesc_med:.6f}"
        )
    lines.append("peak_summary")
    for label, field in fields:
        y = arrays(rows, field)
        idx = int(np.nanargmax(y))
        lines.append(f"{label} peak_snap {rows[idx].snap:03d} peak_z {z[idx]:.6f} peak_time_Gyr {t[idx]:.6f}")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    rows = collect_stats()
    if len(rows) < 3:
        raise RuntimeError("Need at least three snapshots with enough halos")
    out1 = plot_timeseries(rows)
    out2 = plot_normalized_delay(rows)
    summary = write_summary(rows)
    print(f"[write] {out1}", flush=True)
    print(f"[write] {out1.with_suffix('.pdf')}", flush=True)
    print(f"[write] {out2}", flush=True)
    print(f"[write] {out2.with_suffix('.pdf')}", flush=True)
    print(f"[write] {summary}", flush=True)


if __name__ == "__main__":
    main()
