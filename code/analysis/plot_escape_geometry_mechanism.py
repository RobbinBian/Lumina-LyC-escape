#!/usr/bin/env python3
"""Plot escape/source/opacity geometry mechanism diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm
import build_escape_geometry_mechanism_cache as geom


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
SNAPS = geom.SNAPSHOTS_WITH_MAPS
MIN_MEDIAN_COUNT = 20
MATCH_BIN_WIDTH = 0.15
FIG_A_DEFAULT_UPPER = {
    "d_esc": 0.18,
    "q_esc": 0.18,
    "a50_esc": 0.55,
    "gini_esc": 0.25,
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.82,
            "lines.linewidth": 1.25,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "savefig.dpi": 340,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{stem}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    for src in (out, out.with_suffix(".pdf")):
        shutil.copy2(src, TEXT_FIG_DIR / src.name)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def load_escape_source(snaps: tuple[int, ...] = SNAPS) -> list[dict[str, np.ndarray]]:
    rows: list[dict[str, np.ndarray]] = []
    for snap in snaps:
        path = geom.escape_source_cache_path(snap)
        if not path.exists():
            print(f"[skip] missing escape/source cache for snap{snap:03d}: {path}", flush=True)
            continue
        with np.load(path, allow_pickle=False) as data:
            row = {key: data[key] for key in data.files}
        rows.append(row)
    return rows


def load_los(snaps: tuple[int, ...] = SNAPS) -> dict[int, dict[str, np.ndarray]]:
    out: dict[int, dict[str, np.ndarray]] = {}
    for snap in snaps:
        path = geom.los_merged_path(snap)
        if not path.exists():
            parts = sorted(geom.PARTIAL_DIR.glob(f"los_geometry_snap{snap:03d}_task*_v1.npz"))
            if not parts:
                continue
            chunks: dict[str, list[np.ndarray]] = {}
            scalars: dict[str, np.ndarray] = {}
            for part in parts:
                with np.load(part, allow_pickle=False) as data:
                    for key in data.files:
                        arr = data[key]
                        if arr.shape == ():
                            scalars.setdefault(key, arr)
                        else:
                            chunks.setdefault(key, []).append(arr)
            row: dict[str, np.ndarray] = dict(scalars)
            for key, vals in chunks.items():
                row[key] = np.concatenate(vals)
        else:
            with np.load(path, allow_pickle=False) as data:
                row = {key: data[key] for key in data.files}
        out[int(snap)] = row
    return out


def write_cache_summary(rows: list[dict[str, np.ndarray]], los: dict[int, dict[str, np.ndarray]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Escape/source/opacity geometry mechanism cache summary",
        "# source_ok counts halos with recovered source geometry; los_ok counts source-weighted LOS opacity rows.",
        "# source_legacy counts source_ok halos recovered through the Flagship_new particle fallback.",
        "snap z Nmap source_ok source_legacy has_gas_fields los_rows los_ok",
    ]
    for row in sorted(rows, key=lambda item: int(item["snap"])):
        snap = int(row["snap"])
        source_status = np.asarray(row.get("source_status", []), dtype=int)
        source_ok = int(np.count_nonzero(source_status == geom.SOURCE_STATUS_OK)) if source_status.size else 0
        path_flag = np.asarray(row.get("source_path_flag", []), dtype=int)
        source_legacy = int(np.count_nonzero((source_status == geom.SOURCE_STATUS_OK) & (path_flag == 1))) if path_flag.size else 0
        los_row = los.get(snap)
        if los_row is None:
            los_rows = 0
            los_ok = 0
        else:
            los_status = np.asarray(los_row.get("los_status", []), dtype=int)
            los_rows = int(los_status.size)
            los_ok = int(np.count_nonzero(los_status == geom.SOURCE_STATUS_OK))
        lines.append(
            f"{snap:03d} {float(row['z']):.5f} {len(row['gid'])} {source_ok} {source_legacy} "
            f"{int(bool(row.get('has_gas_fields', False)))} {los_rows} {los_ok}"
        )
    out = OUT_DIR / "fig_geometry_cache_summary.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy2(out, TEXT_FIG_DIR / out.name)
    print(f"[write] {out}", flush=True)


def binned_percentiles(x: np.ndarray, y: np.ndarray, bins: np.ndarray, min_count: int = MIN_MEDIAN_COUNT):
    centers = 0.5 * (bins[:-1] + bins[1:])
    lo = np.full(centers.size, np.nan)
    med = np.full(centers.size, np.nan)
    hi = np.full(centers.size, np.nan)
    count = np.zeros(centers.size, dtype=np.int64)
    finite = np.isfinite(x) & np.isfinite(y)
    for i in range(centers.size):
        sel = finite & (x >= bins[i]) & (x < bins[i + 1])
        count[i] = int(np.count_nonzero(sel))
        if count[i] >= min_count:
            lo[i], med[i], hi[i] = np.nanpercentile(y[sel], [16, 50, 84])
    return centers, lo, med, hi, count


def add_redshift_colorbar(fig: plt.Figure, cax_rect: list[float]) -> None:
    cmap, norm = redshift_cmap_norm()
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes(cax_rect)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Redshift", labelpad=1)
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")


def density_background(ax: plt.Axes, x: np.ndarray, y: np.ndarray, *, ylim: tuple[float, float]) -> None:
    finite = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(finite) < 50:
        return
    ax.hexbin(
        x[finite],
        y[finite],
        gridsize=42,
        xscale="log",
        mincnt=2,
        cmap="Greys",
        norm=LogNorm(vmin=1),
        linewidths=0.0,
        alpha=0.26,
    )


def plot_escape_population(rows: list[dict[str, np.ndarray]]) -> Path:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    fig, axes = plt.subplots(4, 1, figsize=(3.42, 6.65), sharex=True)
    specs = [
        ("d_esc", r"$D_{\rm esc}$"),
        ("q_esc", r"$Q_{\rm esc}$"),
        ("a50_esc", r"$A_{50,{\rm esc}}$", (0.0, 0.55)),
        ("gini_esc", r"$G_{\rm esc}$"),
    ]
    mass_bins = np.arange(8.0, 12.75 + 0.15, 0.15)
    for ax, spec in zip(axes, specs):
        key, ylabel = spec[:2]
        all_y = np.concatenate([row[key] for row in rows if key in row])
        finite_y = all_y[np.isfinite(all_y)]
        if len(spec) == 3:
            ylim = spec[2]
        elif finite_y.size:
            upper = float(np.nanpercentile(finite_y, 99.2) * 1.28)
            upper = min(1.0, max(FIG_A_DEFAULT_UPPER[key], upper))
            ylim = (0.0, upper)
        else:
            ylim = (0.0, FIG_A_DEFAULT_UPPER[key])
        all_x_mass = np.concatenate([10.0 ** np.asarray(row["log_mhalo"], dtype=float) for row in rows if key in row])
        density_background(ax, all_x_mass, all_y, ylim=ylim)
        for row in rows:
            z = float(row["z"])
            x = np.asarray(row["log_mhalo"], dtype=float)
            y = np.asarray(row[key], dtype=float)
            ok_scatter = np.isfinite(x) & np.isfinite(y)
            scatter_idx = np.flatnonzero(ok_scatter)
            if scatter_idx.size:
                rng = np.random.default_rng(int(row["snap"]) + 211)
                if scatter_idx.size > 4500:
                    scatter_idx = rng.choice(scatter_idx, size=4500, replace=False)
                alpha = 0.42 if scatter_idx.size < 100 else 0.10
                size = 5.0 if scatter_idx.size < 100 else 2.2
                ax.scatter(10.0**x[scatter_idx], y[scatter_idx], s=size, color=cmap(norm(z)), alpha=alpha, rasterized=True)
            centers, lo, med, hi, count = binned_percentiles(x, y, mass_bins)
            ok = np.isfinite(med)
            if np.count_nonzero(ok) < 2:
                continue
            ax.plot(10.0**centers[ok], med[ok], color=cmap(norm(z)), lw=1.45)
        ax.set_xscale("log")
        ax.set_xlim(1.0e8, 3.0e12)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[-1].set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    add_redshift_colorbar(fig, [0.17, 0.938, 0.70, 0.018])
    fig.subplots_adjust(left=0.19, right=0.975, bottom=0.075, top=0.905, hspace=0.0)
    return save(fig, "fig_geometry_a_escape_anisotropy_population")


def plot_source_alignment(rows: list[dict[str, np.ndarray]]) -> Path:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    all_d_esc = np.concatenate([np.asarray(row["d_esc"], dtype=float) for row in rows])
    finite_d = all_d_esc[np.isfinite(all_d_esc)]
    d_upper = 1.0
    if finite_d.size:
        d_upper = min(1.0, max(0.18, float(np.nanpercentile(finite_d, 99.2) * 1.35)))
    fig, axes = plt.subplots(2, 2, figsize=(6.65, 5.1))
    axes = axes.ravel()
    specs = [
        ("d_src", "d_esc", r"$D_{\rm src}$", r"$D_{\rm esc}$", (0.0, 1.0), (0.0, d_upper)),
        ("neff_src", "d_esc", r"$N^{\rm eff}_{\rm src}$", r"$D_{\rm esc}$", (1.0, 1.0e5), (0.0, d_upper)),
        ("r_src_r200", "fesc", r"$r_{\rm src}/R_{200}$", r"$f_{\rm esc}$", (1.0e-3, 1.0), (1.0e-3, 0.22)),
        ("cos_esc_src", "fesc", r"$\cos\alpha_{\rm esc,src}$", r"$f_{\rm esc}$", (-1.0, 1.0), (1.0e-3, 0.22)),
    ]
    for ax, (xkey, ykey, xlabel, ylabel, xlim, ylim) in zip(axes, specs):
        for row in rows:
            ok_source = np.asarray(row["source_status"], dtype=int) == geom.SOURCE_STATUS_OK
            x = np.asarray(row[xkey], dtype=float)
            y = np.asarray(row[ykey], dtype=float)
            ok = ok_source & np.isfinite(x) & np.isfinite(y)
            if np.count_nonzero(ok) == 0:
                continue
            rng = np.random.default_rng(int(row["snap"]) + 901)
            keep = np.flatnonzero(ok)
            if keep.size > 5000:
                keep = rng.choice(keep, size=5000, replace=False)
            alpha = 0.42 if keep.size < 100 else 0.10
            size = 5.0 if keep.size < 100 else 2.5
            ax.scatter(x[keep], y[keep], s=size, alpha=alpha, color=cmap(norm(float(row["z"]))), rasterized=True)
            if xlim[0] > 0:
                bins = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 18)
                centers, lo, med, hi, count = binned_percentiles(np.log10(x[ok]), y[ok], np.log10(bins), min_count=30)
                xx = 10.0**centers
            else:
                bins = np.linspace(xlim[0], xlim[1], 22)
                xx, lo, med, hi, count = binned_percentiles(x[ok], y[ok], bins, min_count=30)[:5]
            good = np.isfinite(med)
            if np.count_nonzero(good) >= 2:
                ax.plot(xx[good], med[good], color=cmap(norm(float(row["z"]))), lw=1.35)
        if xlim[0] > 0:
            ax.set_xscale("log")
        if ykey == "fesc":
            ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if ykey == "d_esc":
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        ax.tick_params(which="both", direction="in", top=True, right=True)
        if xlim[0] > 0:
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
            ax.xaxis.set_minor_formatter(NullFormatter())
    add_redshift_colorbar(fig, [0.20, 0.935, 0.60, 0.020])
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.095, top=0.885, wspace=0.055, hspace=0.055)
    return save(fig, "fig_geometry_b_source_escape_alignment")


def join_los_with_escape(rows: list[dict[str, np.ndarray]], los: dict[int, dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
    joined = []
    for row in rows:
        snap = int(row["snap"])
        if snap not in los:
            continue
        los_row = los[snap]
        gid = np.asarray(row["gid"], dtype=np.int64)
        los_gid = np.asarray(los_row["gid"], dtype=np.int64)
        order = np.argsort(gid)
        loc = np.searchsorted(gid[order], los_gid)
        ok = (loc < gid.size) & (gid[order][np.clip(loc, 0, gid.size - 1)] == los_gid)
        if not np.any(ok):
            continue
        idx = order[loc[ok]]
        out = {key: np.asarray(value)[idx] if np.asarray(value).shape != () and np.asarray(value).shape[0] == gid.size else value for key, value in row.items()}
        for key, value in los_row.items():
            arr = np.asarray(value)
            if arr.shape != () and arr.shape[0] == los_gid.size:
                out[key] = arr[ok]
            elif arr.shape == ():
                out[key] = arr
        joined.append(out)
    return joined


def plot_opacity_alignment(rows: list[dict[str, np.ndarray]]) -> Path | None:
    if not rows:
        print("[skip] no LOS rows for Fig C", flush=True)
        return None
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.75))
    specs = [
        ("fomega_tau_lt1", "fesc", r"$f_\Omega(\tau_{\rm eff}<1)$", r"$f_{\rm esc}$", (0.0, 1.0)),
        ("d_lowtau", "d_esc", r"$D_{\rm low\tau}$", r"$D_{\rm esc}$", (0.0, 1.0)),
        ("tau_contrast_p90_p10", "fesc", r"$P_{90}(\tau_{\rm eff})/P_{10}(\tau_{\rm eff})$", r"$f_{\rm esc}$", (1.0, 1.0e4)),
    ]
    last = None
    for ax, (xkey, ykey, xlabel, ylabel, xlim) in zip(axes, specs):
        x = np.concatenate([np.asarray(row[xkey], dtype=float) for row in rows])
        y = np.concatenate([np.asarray(row[ykey], dtype=float) for row in rows])
        c = np.concatenate([np.asarray(row["cos_esc_lowtau"], dtype=float) for row in rows])
        status = np.concatenate([np.asarray(row["los_status"], dtype=int) for row in rows])
        ok = (status == geom.SOURCE_STATUS_OK) & np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
        if np.count_nonzero(ok) == 0:
            continue
        cnorm = Normalize(-1.0, 1.0)
        cmap = "coolwarm"
        last = ax.scatter(x[ok], y[ok], c=c[ok], s=5.0, cmap=cmap, norm=cnorm, alpha=0.55, rasterized=True)
        if xlim[0] > 0:
            ax.set_xscale("log")
        if ykey == "fesc":
            ax.set_yscale("log")
            ax.set_ylim(1.0e-3, 0.22)
        else:
            ax.set_ylim(0.0, 1.0)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if ykey == "d_esc":
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        ax.tick_params(which="both", direction="in", top=True, right=True)
    if last is not None:
        cbar = fig.colorbar(last, ax=axes, pad=0.012, fraction=0.035)
        cbar.set_label(r"$\cos\alpha_{\rm esc,low\tau}$", labelpad=2)
    fig.subplots_adjust(left=0.072, right=0.895, bottom=0.16, top=0.96, wspace=0.30)
    return save(fig, "fig_geometry_c_opacity_alignment")


def matched_indices(row: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    logm = np.asarray(row["log_mhalo"], dtype=float)
    logn = np.asarray(row["log_ndot"], dtype=float)
    fesc = np.asarray(row["fesc"], dtype=float)
    status = np.asarray(row.get("los_status", np.zeros_like(fesc, dtype=np.int16)), dtype=int)
    valid = (status == geom.SOURCE_STATUS_OK) & np.isfinite(logm) & np.isfinite(logn) & np.isfinite(fesc)
    if np.count_nonzero(valid) < 20:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    high_thr = np.nanpercentile(fesc[valid], 75.0)
    low_thr = np.nanpercentile(fesc[valid], 25.0)
    bins_m = np.floor(logm / MATCH_BIN_WIDTH).astype(int)
    bins_n = np.floor(logn / MATCH_BIN_WIDTH).astype(int)
    low: list[int] = []
    high: list[int] = []
    rng = np.random.default_rng(int(row["snap"]) + 1701)
    for key in set(zip(bins_m[valid], bins_n[valid])):
        in_bin = valid & (bins_m == key[0]) & (bins_n == key[1])
        hi = np.flatnonzero(in_bin & (fesc >= high_thr))
        lo = np.flatnonzero(in_bin & (fesc <= low_thr))
        n = min(hi.size, lo.size)
        if n <= 0:
            continue
        high.extend(rng.choice(hi, size=n, replace=False).tolist())
        low.extend(rng.choice(lo, size=n, replace=False).tolist())
    return np.asarray(low, dtype=int), np.asarray(high, dtype=int)


def plot_matched_diagnostic(rows: list[dict[str, np.ndarray]]) -> Path | None:
    if not rows:
        print("[skip] no LOS rows for Fig D", flush=True)
        return None
    setup_style()
    metrics = [
        ("d_src", r"$D_{\rm src}$", (0.0, 1.0), False),
        ("neff_src", r"$N^{\rm eff}_{\rm src}$", (1.0, 1.0e5), True),
        ("r_src_r200", r"$r_{\rm src}/R_{200}$", (1.0e-3, 1.0), True),
        ("fomega_tau_lt1", r"$f_\Omega(\tau_{\rm eff}<1)$", (0.0, 1.0), False),
        ("cos_esc_lowtau", r"$\cos\alpha_{\rm esc,low\tau}$", (-1.0, 1.0), False),
    ]
    lows: dict[str, list[float]] = {key: [] for key, *_ in metrics}
    highs: dict[str, list[float]] = {key: [] for key, *_ in metrics}
    n_pairs = 0
    for row in rows:
        lo_idx, hi_idx = matched_indices(row)
        n_pairs += int(min(lo_idx.size, hi_idx.size))
        for key, *_ in metrics:
            arr = np.asarray(row[key], dtype=float)
            lows[key].extend(arr[lo_idx][np.isfinite(arr[lo_idx])].tolist())
            highs[key].extend(arr[hi_idx][np.isfinite(arr[hi_idx])].tolist())
    if n_pairs == 0:
        print("[skip] no matched high/low pairs", flush=True)
        return None
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.05, 2.65))
    low_color = "#2b6cb0"
    high_color = "#c53030"
    for ax, (key, label, ylim, logy) in zip(axes, metrics):
        for x0, vals, color in ((0.85, np.asarray(lows[key], dtype=float), low_color), (1.15, np.asarray(highs[key], dtype=float), high_color)):
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            if logy:
                vals = vals[vals > 0.0]
            q16, q50, q84 = np.nanpercentile(vals, [16, 50, 84])
            ax.plot([x0, x0], [q16, q84], color=color, lw=1.4)
            ax.scatter([x0], [q50], color=color, s=16, zorder=3)
            jitter = np.random.default_rng(42).normal(0.0, 0.018, size=min(vals.size, 400))
            sample = vals if vals.size <= 400 else np.random.default_rng(42).choice(vals, size=400, replace=False)
            ax.scatter(np.full(sample.size, x0) + jitter[: sample.size], sample, s=2, color=color, alpha=0.10, rasterized=True)
        ax.set_xlim(0.55, 1.45)
        ax.set_ylim(*ylim)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks([0.85, 1.15])
        ax.set_xticklabels(["low", "high"], rotation=30)
        ax.set_ylabel(label)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[0].legend(
        handles=[
            Line2D([0], [0], color=low_color, lw=1.4, marker="o", ms=3, label="matched low leakers"),
            Line2D([0], [0], color=high_color, lw=1.4, marker="o", ms=3, label="matched high leakers"),
        ],
        loc="upper left",
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.20, top=0.965, wspace=0.0)
    out = save(fig, "fig_geometry_d_matched_leaker_mechanism")
    summary = OUT_DIR / "fig_geometry_d_matched_leaker_mechanism_summary.txt"
    summary.write_text(f"matched_pairs {n_pairs}\n", encoding="utf-8")
    shutil.copy2(summary, TEXT_FIG_DIR / summary.name)
    return out


def parse_snaps(text: str) -> tuple[int, ...]:
    if text.strip().lower() in {"all", ""}:
        return SNAPS
    return tuple(int(item) for item in text.replace(",", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", default="all")
    args = parser.parse_args()
    snaps = parse_snaps(args.snaps)
    rows = load_escape_source(snaps)
    if not rows:
        raise SystemExit("No escape/source caches found. Run build_escape_geometry_mechanism_cache.py first.")
    los = load_los(snaps)
    write_cache_summary(rows, los)
    plot_escape_population(rows)
    plot_source_alignment(rows)
    joined = join_los_with_escape(rows, los)
    plot_opacity_alignment(joined)
    plot_matched_diagnostic(joined)


if __name__ == "__main__":
    main()
