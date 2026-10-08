#!/usr/bin/env python3
"""Candidate massive-halo leaker morphology figure series."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FixedLocator, LogLocator, LogFormatterMathtext, MaxNLocator, NullFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.patheffects as pe

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm
import plot_massive_leaker_morphology_lines as base


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
SUMMARY_PATH = OUT_DIR / "fig_massive_leaker_morphology_gallery_summary.txt"
GEOMETRY_CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "escape_geometry_mechanism"
SOURCE_AGE_CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
KINEMATICS_CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
FLAGSHIP_NEW_OUTPUT = Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output")

MIN_PHASE_COUNT = 20
GALLERY_SNAPS = (97, 121)
MSUN_G = 1.98847e33
KPC_CM = 3.0856775814913673e21
M_PROTON_G = 1.67262192369e-24
FULL_COLUMN_INDEX_THRESHOLD = 5000


def setup_style() -> None:
    base.setup_style()
    plt.rcParams.update(
        {
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
        }
    )


def save(fig: plt.Figure, stem: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    shutil.copy2(png, TEXT_FIG_DIR / png.name)
    shutil.copy2(pdf, TEXT_FIG_DIR / pdf.name)
    print(f"[write] {png}", flush=True)
    return png


def rank(values: np.ndarray) -> np.ndarray:
    return base.percentile_rank(np.log10(np.clip(values, 1.0e-99, None)))


def binned(rank_x: np.ndarray, y: np.ndarray, min_count: int = 8) -> tuple[np.ndarray, np.ndarray]:
    return base.binned_median_by_percentile(rank_x, y, min_count=min_count)


def all_rows(stats: dict[str, np.ndarray], key: str, model: str = "dtm") -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    for snap in np.asarray(stats["snaps"], dtype=int):
        prefix = f"snap{snap:03d}"
        arr = np.asarray(stats[f"{prefix}_{key}_{model}"], dtype=float)
        xs.append(arr)
        zs.append(np.full(arr.size, float(stats[f"{prefix}_z"]), dtype=float))
    return np.concatenate(xs), np.concatenate(zs)


def plot_selection_comparison(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    metric_rows = (
        ("a50", r"$A_{50}$", (0.36, 0.52)),
        ("gini", "Gini", (0.0, 0.20)),
        ("top10", "Top 10% flux fraction", (0.095, 0.150)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.080)),
    )
    x_modes = (
        ("fesc", r"Within-snapshot percentile of $f_{\rm esc}$"),
        ("nesc", r"Within-snapshot percentile of $\dot{N}_{\rm esc}$"),
    )
    model_styles = {"dtm": ("-", "DTM"), "dustfree": ("--", "Dust-free")}
    cmap, norm = redshift_cmap_norm()
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]

    fig, axes = plt.subplots(4, 2, figsize=(6.45, 5.55), sharex=True)
    for col, (x_mode, xlabel) in enumerate(x_modes):
        axes[0, col].set_title(
            r"Ranked by $f_{\rm esc}$" if x_mode == "fesc" else r"Ranked by $\dot{N}_{\rm esc}$",
            fontsize=8.8,
        )
        for row, (metric, ylabel, ylim) in enumerate(metric_rows):
            ax = axes[row, col]
            for snap in snaps:
                prefix = f"snap{snap:03d}"
                z = float(stats[f"{prefix}_z"])
                for model, (ls, _) in model_styles.items():
                    x = np.asarray(stats[f"{prefix}_{x_mode}_{model}"], dtype=float)
                    y = np.asarray(stats[f"{prefix}_{metric}_{model}"], dtype=float)
                    centers, med = binned(rank(x), y)
                    ok = np.isfinite(med)
                    if np.count_nonzero(ok) >= 2:
                        ax.plot(centers[ok], med[ok], color=cmap(norm(z)), ls=ls, lw=1.25, alpha=0.96)
            ax.axvspan(90.0, 100.0, color="0.91", lw=0, zorder=-5)
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 3:
                ax.set_xlabel(xlabel)
                ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="0.15", lw=1.35, ls="-", label="DTM"),
            Line2D([0], [0], color="0.15", lw=1.35, ls="--", label="Dust-free"),
        ],
        loc="upper left",
        handlelength=1.8,
    )
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.22, 0.942, 0.60, 0.017])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", labelpad=2)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.105, top=0.885, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_selection_comparison")


def binned_phase(x: np.ndarray, y: np.ndarray, v: np.ndarray, xedges: np.ndarray, yedges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count, _, _ = np.histogram2d(x, y, bins=(xedges, yedges))
    val = np.full((len(xedges) - 1, len(yedges) - 1), np.nan, dtype=float)
    ix = np.searchsorted(xedges, x, side="right") - 1
    iy = np.searchsorted(yedges, y, side="right") - 1
    good = (ix >= 0) & (ix < val.shape[0]) & (iy >= 0) & (iy < val.shape[1]) & np.isfinite(v)
    for i in range(val.shape[0]):
        rows = good & (ix == i)
        if not np.any(rows):
            continue
        for j in np.unique(iy[rows]):
            mask = rows & (iy == j)
            if np.count_nonzero(mask) >= MIN_PHASE_COUNT:
                val[i, int(j)] = np.nanmedian(v[mask])
    return count.T, val.T


def plot_phase_plane(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    fesc, _ = all_rows(stats, "fesc", "dtm")
    nesc, _ = all_rows(stats, "nesc", "dtm")
    logf = np.log10(np.clip(fesc, 1.0e-5, 0.18))
    logn = np.log10(np.clip(nesc, 1.0e49, None))
    xedges = np.linspace(np.log10(0.018), np.log10(0.18), 42)
    yedges = np.linspace(53.0, 55.25, 42)
    count, _, _ = np.histogram2d(logf, logn, bins=(xedges, yedges))
    count = count.T
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    X, Y = np.meshgrid(10**xc, 10**yc)

    panels = (
        ("a50", r"$A_{50}$", "viridis", (0.36, 0.52)),
        ("gini", "Gini", "magma", (0.0, 0.20)),
        ("top10", "Top 10% flux fraction", "cividis", (0.10, 0.15)),
        ("dipole", r"$D_{\rm esc}$", "plasma", (0.0, 0.08)),
    )
    fig, axes = plt.subplots(2, 2, figsize=(6.25, 4.8), sharex=True, sharey=True)
    for ax, (key, title, cmap, vrange) in zip(axes.flat, panels):
        val, _ = all_rows(stats, key, "dtm")
        _, grid = binned_phase(logf, logn, val, xedges, yedges)
        im = ax.pcolormesh(X, Y, grid, shading="auto", cmap=cmap, vmin=vrange[0], vmax=vrange[1], rasterized=True)
        levels = [20, 60, 200, 800, 2500, 8000]
        finite_levels = [lev for lev in levels if np.nanmax(count) >= lev]
        if finite_levels:
            ax.contour(X, Y, count, levels=finite_levels, colors="0.25", linewidths=0.55, alpha=0.75)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10 ** xedges[0], 10 ** xedges[-1])
        ax.set_ylim(10 ** yedges[0], 10 ** yedges[-1])
        ax.set_title(title, fontsize=8.8)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.10]))
        ax.set_xticklabels(["0.02", "0.05", "0.10"])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([1.0e53, 1.0e54, 1.0e55]))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        cax = inset_axes(ax, width="3.8%", height="42%", loc="upper left", borderpad=0.70)
        cbar = fig.colorbar(im, cax=cax, orientation="vertical")
        cbar.ax.tick_params(labelsize=6.5, pad=1)
    axes[1, 0].set_xlabel(r"$f_{\rm esc}$")
    axes[1, 1].set_xlabel(r"$f_{\rm esc}$")
    axes[0, 0].set_ylabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
    axes[1, 0].set_ylabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    fig.subplots_adjust(left=0.12, right=0.965, bottom=0.105, top=0.94, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_phase_plane")


def ring_pixel_centers(nside: int = base.N_SIDE_MAP) -> tuple[np.ndarray, np.ndarray]:
    lon: list[float] = []
    lat: list[float] = []
    npix = 12 * nside**2
    ncap = 2 * nside * (nside - 1)
    for ipix in range(1, npix + 1):
        if ipix <= ncap:
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ipix)))
            iphi = ipix - 2 * iring * (iring - 1)
            z_coord = 1.0 - iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        elif ipix <= npix - ncap:
            ip = ipix - ncap - 1
            iring = ip // (4 * nside) + nside
            iphi = ip % (4 * nside) + 1
            z_coord = (2 * nside - iring) * 2.0 / (3.0 * nside)
            shift = 0.5 if ((iring + nside) % 2 == 0) else 0.0
            phi = (iphi - shift) * np.pi / (2.0 * nside)
        else:
            ip = npix - ipix + 1
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ip)))
            iphi = ip - 2 * iring * (iring - 1)
            z_coord = -1.0 + iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        lon.append(((phi + np.pi) % (2.0 * np.pi)) - np.pi)
        lat.append(np.arcsin(np.clip(z_coord, -1.0, 1.0)))
    return np.asarray(lon), np.asarray(lat)


LON, LAT = ring_pixel_centers()


def fold_mu(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mu.size != 100:
        x = np.linspace(0.0, 1.0, mu.size)
        mean = np.nanmean(mu)
        return x, np.divide(mu, mean, out=np.full_like(mu, np.nan, dtype=float), where=mean > 0)
    south = mu[:50]
    north = mu[99:49:-1]
    folded = 0.5 * (south + north)
    folded = folded[::-1]
    x = np.linspace(0.01, 0.99, 50)
    mean = np.nanmean(folded)
    return x, np.divide(folded, mean, out=np.full_like(folded, np.nan), where=mean > 0)


@dataclass
class Case:
    label: str
    snap: int
    gid: int
    index: int
    score: float


def choose_cases(stats: dict[str, np.ndarray]) -> list[Case]:
    cases: list[Case] = []
    used: set[tuple[int, int]] = set()
    for snap in GALLERY_SNAPS:
        prefix = f"snap{snap:03d}"
        if f"{prefix}_gid" not in stats:
            continue
        gid = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        f = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
        nesc = np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float)
        ndot = np.asarray(stats[f"{prefix}_ndot_int"], dtype=float)
        a50 = np.asarray(stats[f"{prefix}_a50_dtm"], dtype=float)
        gini = np.asarray(stats[f"{prefix}_gini_dtm"], dtype=float)
        dip = np.asarray(stats[f"{prefix}_dipole_dtm"], dtype=float)
        rf, rn, ri = rank(f), rank(nesc), rank(ndot)
        ra, rg, rd = base.percentile_rank(a50), base.percentile_rank(gini), base.percentile_rank(dip)

        specs = (
            ("high-fesc broad", rf + ra - rg - rd),
            ("high-Nesc directional", rn + rg + rd - ra),
            ("bright trapped", ri - rf + rg + rd),
            ("ordinary control", -np.abs(rf - 50) - np.abs(rn - 50) - np.abs(ra - 50)),
        )
        for label, score in specs:
            ok = np.isfinite(score)
            if not np.any(ok):
                continue
            order = np.argsort(score[ok])[::-1]
            idxs = np.flatnonzero(ok)[order]
            for idx in idxs:
                key = (snap, int(gid[idx]))
                if key not in used:
                    cases.append(Case(label, snap, int(gid[idx]), int(idx), float(score[idx])))
                    used.add(key)
                    break
        if len(cases) >= 4:
            break
    return cases[:4]


def read_case_maps(case: Case) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    p_d = base.catalog_path(case.snap, "dtm")
    p_f = base.catalog_path(case.snap, "dustfree")
    with h5py.File(p_d, "r") as fd, h5py.File(p_f, "r") as ff:
        common, idx_d, idx_f, scalar_d, _scalar_f = base.load_common_ids(fd, ff)
        loc = np.flatnonzero(common == case.gid)
        if loc.size == 0:
            raise RuntimeError(f"Could not find gid {case.gid} in snap{case.snap:03d}")
        row_d = int(idx_d[loc[0]])
        row_f = int(idx_f[loc[0]])
        scalar = int(scalar_d[loc[0]])
        h = float(fd.attrs["HubbleParam"])
        meta = {
            "z": float(fd.attrs["Redshift"]),
            "log_mhalo": float(np.log10(float(fd["M_200"][scalar]) * 1.0e10 / h)),
            "log_ndot_esc": float(np.log10(float(fd["Ndot_int"][scalar]) * base.F_ESC_CLOUD * float(fd["f_esc"][scalar]))),
            "fesc": float(base.F_ESC_CLOUD * float(fd["f_esc"][scalar])),
            "a50": float(base.a50_rows(base.F_ESC_CLOUD * np.asarray(fd["map"][row_d], dtype=float)[None, :])[0]),
            "gini": float(base.gini_rows(base.F_ESC_CLOUD * np.asarray(fd["map"][row_d], dtype=float)[None, :])[0]),
            "top10": float(base.top10_rows(base.F_ESC_CLOUD * np.asarray(fd["map"][row_d], dtype=float)[None, :])[0]),
            "dipole": float(base.dipole_rows(base.F_ESC_CLOUD * np.asarray(fd["map"][row_d], dtype=float)[None, :])[0]),
        }
        map_d = base.F_ESC_CLOUD * np.asarray(fd["map"][row_d], dtype=float)
        map_f = base.F_ESC_CLOUD * np.asarray(ff["map"][row_f], dtype=float)
        mu_d = base.F_ESC_CLOUD * np.asarray(fd["mu"][row_d], dtype=float) if "mu" in fd else None
        mu_f = base.F_ESC_CLOUD * np.asarray(ff["mu"][row_f], dtype=float) if "mu" in ff else None
    return meta, map_d, map_f, mu_d, mu_f


def plot_gallery(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    cases = choose_cases(stats)
    fig = plt.figure(figsize=(6.55, 5.55))
    gs = fig.add_gridspec(4, 4, left=0.055, right=0.985, bottom=0.075, top=0.935, wspace=0.0, hspace=0.0)
    f_norm = LogNorm(vmin=1.0e-4, vmax=0.18)
    s_norm = Normalize(vmin=-1.0, vmax=1.0)
    f_cmap = "inferno"
    s_cmap = "coolwarm"
    summary = [
        "# label snap gid z logMhalo logNesc fesc A50 Gini top10 D_esc",
    ]
    for row, case in enumerate(cases):
        meta, map_d, map_f, mu_d, mu_f = read_case_maps(case)
        supp = np.divide(map_d, map_f, out=np.full_like(map_d, np.nan), where=map_f > 0)
        panels = (map_d, map_f, np.log10(np.clip(supp, 1.0e-3, 1.0e3)))
        titles = ("DTM map", "Dust-free map", "Dust effect")
        for col in range(3):
            ax = fig.add_subplot(gs[row, col], projection="mollweide")
            if col < 2:
                ax.scatter(LON, LAT, c=panels[col], s=5.2, marker="s", cmap=f_cmap, norm=f_norm, linewidths=0, rasterized=True)
            else:
                ax.scatter(LON, LAT, c=panels[col], s=5.2, marker="s", cmap=s_cmap, norm=s_norm, linewidths=0, rasterized=True)
            ax.grid(False)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            if row == 0:
                ax.set_title(titles[col], fontsize=8.1, pad=2)
            if col == 0:
                ax.text(
                    -0.06,
                    0.50,
                    case.label + "\n" + rf"$z={meta['z']:.2f}$",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=6.6,
                )
        axp = fig.add_subplot(gs[row, 3])
        for mu, color, ls, label in ((mu_d, "#7f1d1d", "-", "DTM"), (mu_f, "#1d4ed8", "--", "Dust-free")):
            if mu is None:
                continue
            x, y = fold_mu(mu)
            axp.plot(x, y, color=color, ls=ls, lw=1.15, label=label)
        axp.axhline(1.0, color="0.60", lw=0.6, ls=":")
        axp.set_xlim(0, 1)
        axp.set_ylim(0.0, 2.6)
        axp.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
        axp.tick_params(which="both", direction="in", top=True, right=True, labelsize=6.2)
        axp.yaxis.tick_right()
        axp.tick_params(labelleft=False, labelright=True)
        axp.xaxis.set_minor_locator(AutoMinorLocator(2))
        axp.yaxis.set_minor_locator(AutoMinorLocator(2))
        if row == 0:
            axp.set_title(r"$f(\mu)/\langle f\rangle$", fontsize=8.1, pad=2)
            axp.legend(loc="upper left", handlelength=1.5, fontsize=5.9)
        if row < len(cases) - 1:
            axp.tick_params(labelbottom=False)
        else:
            axp.set_xlabel(r"$|\cos\theta|$", labelpad=1)
        summary.append(
            f"{case.label.replace(' ', '_')} {case.snap:03d} {case.gid} {meta['z']:.6f} "
            f"{meta['log_mhalo']:.6f} {meta['log_ndot_esc']:.6f} {meta['fesc']:.8e} "
            f"{meta['a50']:.6f} {meta['gini']:.6f} {meta['top10']:.6f} {meta['dipole']:.6f}"
        )

    cax1 = fig.add_axes([0.18, 0.965, 0.25, 0.014])
    cbar1 = fig.colorbar(ScalarMappable(norm=f_norm, cmap=f_cmap), cax=cax1, orientation="horizontal")
    cbar1.set_label(r"$f_{\rm esc}$", labelpad=1)
    cbar1.ax.tick_params(labelsize=6.4, pad=1)
    cax2 = fig.add_axes([0.55, 0.965, 0.25, 0.014])
    cbar2 = fig.colorbar(ScalarMappable(norm=s_norm, cmap=s_cmap), cax=cax2, orientation="horizontal")
    cbar2.set_label(r"$\log_{10}(f_{\rm DTM}/f_{\rm dustfree})$", labelpad=1)
    cbar2.ax.tick_params(labelsize=6.4, pad=1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text("\n".join(summary) + "\n")
    shutil.copy2(SUMMARY_PATH, TEXT_FIG_DIR / SUMMARY_PATH.name)
    return save(fig, "fig_massive_leaker_morphology_gallery")


def plot_dust_shift(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    rows = (
        ("a50", r"$\Delta A_{50}$"),
        ("gini", r"$\Delta{\rm Gini}$"),
        ("top10", r"$\Delta$ top 10%"),
        ("dipole", r"$\Delta D_{\rm esc}$"),
    )
    x_modes = (
        ("fesc", r"Within-snapshot percentile of $f_{\rm esc}^{\rm dustfree}$"),
        ("nesc", r"Within-snapshot percentile of $\dot{N}_{\rm esc}^{\rm dustfree}$"),
    )
    cmap, norm = redshift_cmap_norm()
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    fig, axes = plt.subplots(4, 2, figsize=(6.45, 5.55), sharex=True)
    all_meds: dict[tuple[int, int], list[float]] = {}
    for col, (x_mode, xlabel) in enumerate(x_modes):
        axes[0, col].set_title(
            r"Ranked by dust-free $f_{\rm esc}$" if x_mode == "fesc" else r"Ranked by dust-free $\dot{N}_{\rm esc}$",
            fontsize=8.8,
        )
        for row, (metric, ylabel) in enumerate(rows):
            ax = axes[row, col]
            meds_for_axis = []
            for snap in snaps:
                prefix = f"snap{snap:03d}"
                z = float(stats[f"{prefix}_z"])
                x = np.asarray(stats[f"{prefix}_{x_mode}_dustfree"], dtype=float)
                delta = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float) - np.asarray(stats[f"{prefix}_{metric}_dustfree"], dtype=float)
                centers, med = binned(rank(x), delta)
                ok = np.isfinite(med)
                if np.count_nonzero(ok) >= 2:
                    meds_for_axis.extend(med[ok].tolist())
                    ax.plot(centers[ok], med[ok], color=cmap(norm(z)), lw=1.25, alpha=0.96)
            ax.axhline(0.0, color="0.35", lw=0.65, ls=":")
            ax.axvspan(90.0, 100.0, color="0.91", lw=0, zorder=-5)
            ax.set_xlim(0.0, 100.0)
            if meds_for_axis:
                lo, hi = np.nanpercentile(meds_for_axis, [2, 98])
                pad = max(0.01, 0.18 * (hi - lo))
                ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 3:
                ax.set_xlabel(xlabel)
                ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
            else:
                ax.tick_params(labelbottom=False)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.22, 0.942, 0.60, 0.017])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", labelpad=2)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.105, top=0.885, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_dust_morphology_shift")


def add_redshift_colorbar(fig: plt.Figure, left: float = 0.24, width: float = 0.52) -> None:
    cmap, norm = redshift_cmap_norm()
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([left, 0.940, width, 0.017])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", labelpad=2)


def plot_clean_selection_comparison(stats: dict[str, np.ndarray]) -> Path:
    """Paper-facing version: only opening angle and dipole."""
    setup_style()
    rows = (
        ("a50", r"$A_{50}$", (0.36, 0.52)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.080)),
    )
    x_modes = (
        ("fesc", r"Within-snapshot percentile of $f_{\rm esc}$"),
        ("nesc", r"Within-snapshot percentile of $\dot{N}_{\rm esc}$"),
    )
    cmap, norm = redshift_cmap_norm()
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 3.35), sharex=True)
    for col, (x_mode, xlabel) in enumerate(x_modes):
        axes[0, col].set_title(
            r"Efficient leakers" if x_mode == "fesc" else r"Luminous leakers",
            fontsize=8.8,
        )
        for row, (metric, ylabel, ylim) in enumerate(rows):
            ax = axes[row, col]
            for snap in snaps:
                prefix = f"snap{snap:03d}"
                z = float(stats[f"{prefix}_z"])
                for model, ls in (("dtm", "-"), ("dustfree", "--")):
                    x = np.asarray(stats[f"{prefix}_{x_mode}_{model}"], dtype=float)
                    y = np.asarray(stats[f"{prefix}_{metric}_{model}"], dtype=float)
                    centers, med = binned(rank(x), y)
                    ok = np.isfinite(med)
                    if np.count_nonzero(ok) >= 2:
                        ax.plot(centers[ok], med[ok], color=cmap(norm(z)), ls=ls, lw=1.45, alpha=0.96)
            ax.axvspan(90.0, 100.0, color="0.91", lw=0, zorder=-5)
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel(xlabel)
                ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
            else:
                ax.tick_params(labelbottom=False)
    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="0.15", lw=1.35, ls="-", label="DTM"),
            Line2D([0], [0], color="0.15", lw=1.35, ls="--", label="Dust-free"),
        ],
        loc="upper left",
        handlelength=1.8,
    )
    add_redshift_colorbar(fig, left=0.24, width=0.52)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.15, top=0.86, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_clean_selection")


def quadrant_stats(stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    labels = ("low-eff low-L", "high-eff only", "bright directional", "both high")
    out: dict[str, list[float]] = {"z": [], "snap": []}
    for label in labels:
        for key in ("number_frac", "nesc_frac", "a50", "dipole", "count"):
            out[f"{label}_{key}"] = []
    for snap in np.asarray(stats["snaps"], dtype=int):
        prefix = f"snap{snap:03d}"
        f = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
        nesc = np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float)
        a50 = np.asarray(stats[f"{prefix}_a50_dtm"], dtype=float)
        dip = np.asarray(stats[f"{prefix}_dipole_dtm"], dtype=float)
        rf = rank(f)
        rn = rank(nesc)
        masks = (
            (rf < 75.0) & (rn < 75.0),
            (rf >= 75.0) & (rn < 75.0),
            (rf < 75.0) & (rn >= 75.0),
            (rf >= 75.0) & (rn >= 75.0),
        )
        total_nesc = np.nansum(nesc)
        out["z"].append(float(stats[f"{prefix}_z"]))
        out["snap"].append(float(snap))
        for label, mask in zip(labels, masks):
            count = int(np.count_nonzero(mask))
            out[f"{label}_count"].append(float(count))
            out[f"{label}_number_frac"].append(count / max(1, f.size))
            out[f"{label}_nesc_frac"].append(float(np.nansum(nesc[mask]) / total_nesc) if total_nesc > 0 else np.nan)
            out[f"{label}_a50"].append(float(np.nanmedian(a50[mask])) if count else np.nan)
            out[f"{label}_dipole"].append(float(np.nanmedian(dip[mask])) if count else np.nan)
    return {key: np.asarray(value, dtype=float) for key, value in out.items()}


def plot_geometry_budget_quadrants(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    q = quadrant_stats(stats)
    order = np.argsort(q["z"])[::-1]
    z = q["z"][order]
    labels = ("both high", "bright directional", "high-eff only", "low-eff low-L")
    colors = {
        "both high": "#7f1d1d",
        "bright directional": "#d97706",
        "high-eff only": "#2563eb",
        "low-eff low-L": "0.68",
    }
    display = {
        "both high": "high efficiency + high luminosity",
        "bright directional": "high luminosity only",
        "high-eff only": "high efficiency only",
        "low-eff low-L": "neither high",
    }

    fig, axes = plt.subplots(3, 1, figsize=(3.45, 5.15), sharex=True)
    bottom = np.zeros_like(z, dtype=float)
    for label in labels:
        y = q[f"{label}_nesc_frac"][order]
        axes[0].fill_between(z, bottom, bottom + y, color=colors[label], lw=0, alpha=0.92, label=display[label])
        bottom += y
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel(r"Escaped budget fraction")
    axes[0].legend(loc="upper left", fontsize=5.9, handlelength=1.2)

    for label in labels[:3]:
        axes[1].plot(z, q[f"{label}_a50"][order], color=colors[label], lw=1.55)
        axes[2].plot(z, q[f"{label}_dipole"][order], color=colors[label], lw=1.55)
    axes[1].set_ylabel(r"Median $A_{50}$")
    axes[2].set_ylabel(r"Median $D_{\rm esc}$")
    axes[2].set_xlabel("Redshift")
    axes[2].set_xlim(np.nanmax(z), np.nanmin(z))
    for ax in axes:
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.10, top=0.975, hspace=0.0)
    return save(fig, "fig_massive_leaker_geometry_budget_quadrants")


def choose_two_gallery_cases(stats: dict[str, np.ndarray]) -> list[Case]:
    cases = choose_cases(stats)
    wanted = ("high-fesc broad", "high-Nesc directional")
    return [case for label in wanted for case in cases if case.label == label]


def plot_clean_gallery(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    cases = choose_two_gallery_cases(stats)
    fig = plt.figure(figsize=(6.55, 2.95))
    gs = fig.add_gridspec(2, 4, left=0.055, right=0.985, bottom=0.14, top=0.88, wspace=0.0, hspace=0.0)
    f_norm = LogNorm(vmin=1.0e-4, vmax=0.18)
    s_norm = Normalize(vmin=-1.0, vmax=1.0)
    summary = ["# label snap gid z logMhalo logNesc fesc A50 Gini top10 D_esc"]
    for row, case in enumerate(cases):
        meta, map_d, map_f, mu_d, mu_f = read_case_maps(case)
        supp = np.divide(map_d, map_f, out=np.full_like(map_d, np.nan), where=map_f > 0)
        panels = (map_d, map_f, np.log10(np.clip(supp, 1.0e-3, 1.0e3)))
        titles = ("DTM map", "Dust-free map", "Dust effect")
        for col in range(3):
            ax = fig.add_subplot(gs[row, col], projection="mollweide")
            if col < 2:
                ax.scatter(LON, LAT, c=panels[col], s=5.2, marker="s", cmap="inferno", norm=f_norm, linewidths=0, rasterized=True)
            else:
                ax.scatter(LON, LAT, c=panels[col], s=5.2, marker="s", cmap="coolwarm", norm=s_norm, linewidths=0, rasterized=True)
            ax.grid(False)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            if row == 0:
                ax.set_title(titles[col], fontsize=8.1, pad=2)
            if col == 0:
                ax.text(-0.06, 0.5, case.label + "\n" + rf"$z={meta['z']:.2f}$", transform=ax.transAxes, ha="right", va="center", fontsize=6.8)
        axp = fig.add_subplot(gs[row, 3])
        for mu, color, ls, label in ((mu_d, "#7f1d1d", "-", "DTM"), (mu_f, "#1d4ed8", "--", "Dust-free")):
            if mu is None:
                continue
            x, y = fold_mu(mu)
            axp.plot(x, y, color=color, ls=ls, lw=1.25, label=label)
        axp.axhline(1.0, color="0.60", lw=0.6, ls=":")
        axp.set_xlim(0, 1)
        axp.set_ylim(0.0, 2.6)
        axp.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
        axp.yaxis.tick_right()
        axp.tick_params(which="both", direction="in", top=True, right=True, labelleft=False, labelright=True, labelsize=6.2)
        axp.xaxis.set_minor_locator(AutoMinorLocator(2))
        axp.yaxis.set_minor_locator(AutoMinorLocator(2))
        if row == 0:
            axp.set_title(r"$f(\mu)/\langle f\rangle$", fontsize=8.1, pad=2)
            axp.legend(loc="upper left", handlelength=1.5, fontsize=5.9)
            axp.tick_params(labelbottom=False)
        else:
            axp.set_xlabel(r"$|\cos\theta|$", labelpad=1)
        summary.append(
            f"{case.label.replace(' ', '_')} {case.snap:03d} {case.gid} {meta['z']:.6f} "
            f"{meta['log_mhalo']:.6f} {meta['log_ndot_esc']:.6f} {meta['fesc']:.8e} "
            f"{meta['a50']:.6f} {meta['gini']:.6f} {meta['top10']:.6f} {meta['dipole']:.6f}"
        )
    cax1 = fig.add_axes([0.22, 0.945, 0.23, 0.016])
    cb1 = fig.colorbar(ScalarMappable(norm=f_norm, cmap="inferno"), cax=cax1, orientation="horizontal")
    cb1.set_label(r"$f_{\rm esc}$", labelpad=1)
    cb1.ax.xaxis.set_ticks_position("top")
    cb1.ax.xaxis.set_label_position("top")
    cax2 = fig.add_axes([0.56, 0.945, 0.23, 0.016])
    cb2 = fig.colorbar(ScalarMappable(norm=s_norm, cmap="coolwarm"), cax=cax2, orientation="horizontal")
    cb2.set_label(r"$\log_{10}(f_{\rm DTM}/f_{\rm dustfree})$", labelpad=1)
    cb2.ax.xaxis.set_ticks_position("top")
    cb2.ax.xaxis.set_label_position("top")
    out_summary = OUT_DIR / "fig_massive_leaker_morphology_clean_gallery_summary.txt"
    out_summary.write_text("\n".join(summary) + "\n")
    shutil.copy2(out_summary, TEXT_FIG_DIR / out_summary.name)
    return save(fig, "fig_massive_leaker_morphology_clean_gallery")


def plot_clean_dust_shift(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    rows = (("a50", r"$\Delta A_{50}$"), ("dipole", r"$\Delta D_{\rm esc}$"))
    x_modes = (
        ("fesc", r"Within-snapshot percentile of $f_{\rm esc}^{\rm dustfree}$"),
        ("nesc", r"Within-snapshot percentile of $\dot{N}_{\rm esc}^{\rm dustfree}$"),
    )
    cmap, norm = redshift_cmap_norm()
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 3.25), sharex=True)
    for col, (x_mode, xlabel) in enumerate(x_modes):
        axes[0, col].set_title(
            r"Ranked by dust-free $f_{\rm esc}$" if x_mode == "fesc" else r"Ranked by dust-free $\dot{N}_{\rm esc}$",
            fontsize=8.8,
        )
        for row, (metric, ylabel) in enumerate(rows):
            ax = axes[row, col]
            vals = []
            for snap in snaps:
                prefix = f"snap{snap:03d}"
                z = float(stats[f"{prefix}_z"])
                x = np.asarray(stats[f"{prefix}_{x_mode}_dustfree"], dtype=float)
                delta = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float) - np.asarray(stats[f"{prefix}_{metric}_dustfree"], dtype=float)
                centers, med = binned(rank(x), delta)
                ok = np.isfinite(med)
                if np.count_nonzero(ok) >= 2:
                    vals.extend(med[ok].tolist())
                    ax.plot(centers[ok], med[ok], color=cmap(norm(z)), lw=1.45)
            ax.axhline(0.0, color="0.35", lw=0.65, ls=":")
            ax.axvspan(90.0, 100.0, color="0.91", lw=0, zorder=-5)
            ax.set_xlim(0, 100)
            if vals:
                lo, hi = np.nanpercentile(vals, [2, 98])
                pad = max(0.003, 0.18 * (hi - lo))
                ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel(xlabel)
                ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
            else:
                ax.tick_params(labelbottom=False)
    add_redshift_colorbar(fig, left=0.24, width=0.52)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.15, top=0.86, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_dust_morphology_shift_clean")


def binned_quantiles_by_rank(rank_x: np.ndarray, y: np.ndarray, xedges: np.ndarray, min_count: int = 8) -> tuple[np.ndarray, np.ndarray]:
    quant = np.full((3, len(xedges) - 1), np.nan, dtype=float)
    for i, (lo, hi) in enumerate(zip(xedges[:-1], xedges[1:])):
        mask = (rank_x >= lo) & (rank_x < hi) if hi < xedges[-1] else (rank_x >= lo) & (rank_x <= hi)
        mask &= np.isfinite(y)
        if np.count_nonzero(mask) >= min_count:
            quant[:, i] = np.nanpercentile(y[mask], [16, 50, 84])
    return 0.5 * (xedges[:-1] + xedges[1:]), quant


def conditional_metric_hist(rank_x: np.ndarray, y: np.ndarray, xedges: np.ndarray, yedges: np.ndarray) -> np.ndarray:
    hist, _, _ = np.histogram2d(rank_x, y, bins=(xedges, yedges))
    with np.errstate(divide="ignore", invalid="ignore"):
        hist = np.divide(hist, np.nanmax(hist, axis=1)[:, None], out=np.zeros_like(hist), where=np.nanmax(hist, axis=1)[:, None] > 0)
    return hist.T


def plot_selected4_morphology_heatmap(stats: dict[str, np.ndarray]) -> Path:
    """Selected-redshift distribution version of the morphology selection figure."""
    setup_style()
    selected = [57, 80, 97, 121]
    xedges = np.asarray([0, 20, 35, 50, 65, 80, 90, 95, 100], dtype=float)
    xcent = 0.5 * (xedges[:-1] + xedges[1:])
    groups = (
        ("fesc", r"Ranked by $f_{\rm esc}$"),
        ("nesc", r"Ranked by $\dot{N}_{\rm esc}$"),
    )
    metrics = (
        ("a50", r"$A_{50}$", np.linspace(0.36, 0.52, 34)),
        ("dipole", r"$D_{\rm esc}$", np.linspace(0.0, 0.085, 34)),
    )
    fig, axes = plt.subplots(4, 4, figsize=(6.9, 5.75), sharex=True)
    im_last = None
    for gidx, (xmode, group_title) in enumerate(groups):
        for midx, (metric, ylabel, yedges) in enumerate(metrics):
            row = gidx * len(metrics) + midx
            for col, snap in enumerate(selected):
                ax = axes[row, col]
                prefix = f"snap{snap:03d}"
                z = float(stats[f"{prefix}_z"])
                x = rank(np.asarray(stats[f"{prefix}_{xmode}_dtm"], dtype=float))
                y = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
                hist = conditional_metric_hist(x, y, xedges, yedges)
                im_last = ax.pcolormesh(xedges, yedges, hist, cmap="Blues", vmin=0.0, vmax=1.0, shading="auto", rasterized=True)
                centers, q = binned_quantiles_by_rank(x, y, xedges)
                ok = np.isfinite(q[1])
                if np.count_nonzero(ok) >= 2:
                    ax.plot(centers[ok], q[1, ok], color="#d7301f", lw=1.35)
                    ax.plot(centers[ok], q[0, ok], color="#d7301f", lw=0.95, ls="--")
                    ax.plot(centers[ok], q[2, ok], color="#d7301f", lw=0.95, ls="--")
                ax.axvspan(90.0, 100.0, color="0.92", lw=0, zorder=-5)
                ax.set_xlim(0, 100)
                ax.set_ylim(yedges[0], yedges[-1])
                ax.tick_params(which="both", direction="in", top=True, right=True)
                ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                if col == 0:
                    ax.set_ylabel(ylabel)
                    ax.text(
                        -0.36,
                        0.50,
                        group_title,
                        transform=ax.transAxes,
                        rotation=90,
                        ha="center",
                        va="center",
                        fontsize=8.2,
                    )
                else:
                    ax.tick_params(labelleft=False)
                if row == 0:
                    ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
                if row == axes.shape[0] - 1:
                    ax.set_xlabel("Percentile")
                else:
                    ax.tick_params(labelbottom=False)
    handles = [
        Line2D([0], [0], color="#d7301f", lw=1.35, label="Median"),
        Line2D([0], [0], color="#d7301f", lw=0.95, ls="--", label="16-84%"),
    ]
    axes[0, 0].legend(handles=handles, loc="upper left", fontsize=5.9, handlelength=1.6)
    if im_last is not None:
        cax = fig.add_axes([0.92, 0.16, 0.016, 0.70])
        cbar = fig.colorbar(im_last, cax=cax)
        cbar.set_label("Relative frequency", labelpad=2)
        cbar.ax.tick_params(labelsize=6.6, pad=1)
    fig.subplots_adjust(left=0.16, right=0.90, bottom=0.095, top=0.94, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_selected4_heatmap")


def plot_selected4_morphology_heatmap_single(stats: dict[str, np.ndarray], xmode: str) -> Path:
    setup_style()
    selected = [57, 80, 97, 121]
    xedges = np.asarray([0, 20, 35, 50, 65, 80, 90, 95, 100], dtype=float)
    metrics = (
        ("a50", r"$A_{50}$", np.linspace(0.36, 0.52, 34)),
        ("dipole", r"$D_{\rm esc}$", np.linspace(0.0, 0.085, 34)),
    )
    title = r"Ranked by $f_{\rm esc}$" if xmode == "fesc" else r"Ranked by $\dot{N}_{\rm esc}$"
    stem = "fig_massive_leaker_morphology_selected4_fesc_heatmap" if xmode == "fesc" else "fig_massive_leaker_morphology_selected4_nesc_heatmap"
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.1), sharex=True)
    im_last = None
    for row, (metric, ylabel, yedges) in enumerate(metrics):
        for col, snap in enumerate(selected):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            x = rank(np.asarray(stats[f"{prefix}_{xmode}_dtm"], dtype=float))
            y = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
            hist = conditional_metric_hist(x, y, xedges, yedges)
            im_last = ax.pcolormesh(xedges, yedges, hist, cmap="Blues", vmin=0.0, vmax=1.0, shading="auto", rasterized=True)
            centers, q = binned_quantiles_by_rank(x, y, xedges)
            ok = np.isfinite(q[1])
            if np.count_nonzero(ok) >= 2:
                ax.plot(centers[ok], q[1, ok], color="#d7301f", lw=1.35)
                ax.plot(centers[ok], q[0, ok], color="#d7301f", lw=0.95, ls="--")
                ax.plot(centers[ok], q[2, ok], color="#d7301f", lw=0.95, ls="--")
            ax.axvspan(90.0, 100.0, color="0.92", lw=0, zorder=-5)
            ax.set_xlim(0, 100)
            ax.set_ylim(yedges[0], yedges[-1])
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel("Percentile")
            else:
                ax.tick_params(labelbottom=False)
    handles = [
        Line2D([0], [0], color="#d7301f", lw=1.35, label="Median"),
        Line2D([0], [0], color="#d7301f", lw=0.95, ls="--", label="16-84%"),
    ]
    axes[0, 0].legend(handles=handles, loc="upper left", fontsize=5.9, handlelength=1.6)
    if im_last is not None:
        cax = fig.add_axes([0.92, 0.18, 0.016, 0.64])
        cbar = fig.colorbar(im_last, cax=cax)
        cbar.set_label("Relative frequency", labelpad=2)
        cbar.ax.tick_params(labelsize=6.6, pad=1)
    fig.suptitle(title, y=0.995, fontsize=9.4)
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.16, top=0.88, hspace=0.0, wspace=0.0)
    return save(fig, stem)


def plot_selected4_morphology_lines(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    selected = [57, 80, 97, 121]
    colors = ["#7b3294", "#008837", "#d95f02", "#762a1a"]
    rows = (
        ("a50", r"$A_{50}$", (0.36, 0.52)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.080)),
    )
    x_modes = (
        ("fesc", r"Within-snapshot percentile of $f_{\rm esc}$", "Efficient leakers"),
        ("nesc", r"Within-snapshot percentile of $\dot{N}_{\rm esc}$", "Luminous leakers"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 3.35), sharex=True)
    for col, (xmode, xlabel, title) in enumerate(x_modes):
        axes[0, col].set_title(title, fontsize=8.8)
        for row, (metric, ylabel, ylim) in enumerate(rows):
            ax = axes[row, col]
            for snap, color in zip(selected, colors):
                prefix = f"snap{snap:03d}"
                z = float(stats[f"{prefix}_z"])
                x = rank(np.asarray(stats[f"{prefix}_{xmode}_dtm"], dtype=float))
                y = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
                centers, med = binned(x, y)
                ok = np.isfinite(med)
                if np.count_nonzero(ok) >= 2:
                    ax.plot(centers[ok], med[ok], color=color, lw=1.55, label=rf"$z={z:.1f}$" if row == 0 and col == 0 else None)
            ax.axvspan(90.0, 100.0, color="0.91", lw=0, zorder=-5)
            ax.set_xlim(0, 100)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel(xlabel)
                ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
            else:
                ax.tick_params(labelbottom=False)
    axes[0, 0].legend(loc="upper left", fontsize=6.1, handlelength=1.5)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.15, top=0.90, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_selected4_lines")


def density_by_rank_metric(x: np.ndarray, y: np.ndarray, xedges: np.ndarray, yedges: np.ndarray) -> np.ndarray:
    count, _, _ = np.histogram2d(x, y, bins=(xedges, yedges))
    ix = np.searchsorted(xedges, x, side="right") - 1
    iy = np.searchsorted(yedges, y, side="right") - 1
    dens = np.full(x.size, np.nan, dtype=float)
    ok = (ix >= 0) & (ix < count.shape[0]) & (iy >= 0) & (iy < count.shape[1])
    dens[ok] = count[ix[ok], iy[ok]]
    if np.nanmax(dens) > 0:
        dens = dens / np.nanmax(dens)
    return dens


def plot_selected4_morphology_density_scatter(stats: dict[str, np.ndarray], xmode: str) -> Path:
    setup_style()
    selected = [57, 80, 97, 121]
    metrics = (
        ("a50", r"$A_{50}$", (0.36, 0.52), np.linspace(0.36, 0.52, 34)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.085), np.linspace(0.0, 0.085, 34)),
    )
    xedges = np.asarray([0, 20, 35, 50, 65, 80, 90, 95, 100], dtype=float)
    title = r"Ranked by $f_{\rm esc}$" if xmode == "fesc" else r"Ranked by $\dot{N}_{\rm esc}$"
    stem = "fig_massive_leaker_morphology_selected4_fesc_density_scatter" if xmode == "fesc" else "fig_massive_leaker_morphology_selected4_nesc_density_scatter"
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.1), sharex=True)
    last_sc = None
    rng = np.random.default_rng(20260718)
    for row, (metric, ylabel, ylim, yedges) in enumerate(metrics):
        for col, snap in enumerate(selected):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            x = rank(np.asarray(stats[f"{prefix}_{xmode}_dtm"], dtype=float))
            y = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            dens = density_by_rank_metric(x[ok], y[ok], np.linspace(0, 100, 36), yedges)
            order = np.argsort(np.nan_to_num(dens, nan=-1.0))
            jitter = rng.uniform(-0.65, 0.65, size=order.size)
            size = 4.5 if ok.sum() > 2000 else 10.0
            alpha = 0.34 if ok.sum() > 2000 else 0.62
            last_sc = ax.scatter(
                x[ok][order] + jitter,
                y[ok][order],
                c=dens[order],
                s=size,
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
            )
            centers, q = binned_quantiles_by_rank(x, y, xedges)
            qok = np.isfinite(q[1])
            if np.count_nonzero(qok) >= 2:
                ax.plot(centers[qok], q[1, qok], color="#d7301f", lw=1.45, zorder=5)
                ax.plot(centers[qok], q[0, qok], color="#d7301f", lw=0.95, ls="--", zorder=5)
                ax.plot(centers[qok], q[2, qok], color="#d7301f", lw=0.95, ls="--", zorder=5)
            ax.axvspan(90.0, 100.0, color="0.92", lw=0, zorder=-5)
            ax.set_xlim(0, 100)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel("Percentile")
            else:
                ax.tick_params(labelbottom=False)
    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="#d7301f", lw=1.45, label="Median"),
            Line2D([0], [0], color="#d7301f", lw=0.95, ls="--", label="16-84%"),
        ],
        loc="upper left",
        fontsize=5.9,
        handlelength=1.6,
    )
    if last_sc is not None:
        cax = fig.add_axes([0.92, 0.18, 0.016, 0.64])
        cbar = fig.colorbar(last_sc, cax=cax)
        cbar.set_label("Local density", labelpad=2)
        cbar.ax.tick_params(labelsize=6.6, pad=1)
    fig.suptitle(title, y=0.995, fontsize=9.4)
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.16, top=0.88, hspace=0.0, wspace=0.0)
    return save(fig, stem)


def physical_bin_edges(values: np.ndarray, nbin: int = 9) -> np.ndarray:
    finite = values[np.isfinite(values) & (values > 0)]
    lo, hi = np.nanpercentile(finite, [1.0, 99.5])
    return np.logspace(np.log10(lo), np.log10(hi), nbin + 1)


def binned_quantiles_physical(x: np.ndarray, y: np.ndarray, xedges: np.ndarray, min_count: int = 8) -> tuple[np.ndarray, np.ndarray]:
    centers = np.sqrt(xedges[:-1] * xedges[1:])
    quant = np.full((3, centers.size), np.nan, dtype=float)
    for i, (lo, hi) in enumerate(zip(xedges[:-1], xedges[1:])):
        mask = (x >= lo) & (x < hi) if i < centers.size - 1 else (x >= lo) & (x <= hi)
        mask &= np.isfinite(y)
        if np.count_nonzero(mask) >= min_count:
            quant[:, i] = np.nanpercentile(y[mask], [16, 50, 84])
    return centers, quant


def plot_selected4_morphology_physical_axes(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    selected = [57, 80, 97, 121]
    fig, axes = plt.subplots(4, 4, figsize=(7.0, 5.5))
    rows = (
        ("fesc", "a50", r"$A_{50}$", r"$f_{\rm esc}$"),
        ("fesc", "dipole", r"$D_{\rm esc}$", r"$f_{\rm esc}$"),
        ("nesc", "a50", r"$A_{50}$", r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$"),
        ("nesc", "dipole", r"$D_{\rm esc}$", r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$"),
    )
    ylims = {"a50": (0.36, 0.52), "dipole": (0.0, 0.085)}
    yedges = {"a50": np.linspace(0.36, 0.52, 34), "dipole": np.linspace(0.0, 0.085, 34)}
    last_sc = None
    for row, (xkey, metric, ylabel, xlabel) in enumerate(rows):
        for col, snap in enumerate(selected):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            x = np.asarray(stats[f"{prefix}_{xkey}_dtm"], dtype=float)
            y = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
            ok = np.isfinite(x) & (x > 0) & np.isfinite(y)
            if np.count_nonzero(ok) < 5:
                continue
            xedges = physical_bin_edges(x[ok], nbin=9)
            dens = density_by_rank_metric(np.log10(x[ok]), y[ok], np.linspace(np.log10(xedges[0]), np.log10(xedges[-1]), 38), yedges[metric])
            order = np.argsort(np.nan_to_num(dens, nan=-1.0))
            size = 4.5 if ok.sum() > 2000 else 10.0
            alpha = 0.34 if ok.sum() > 2000 else 0.62
            last_sc = ax.scatter(
                x[ok][order],
                y[ok][order],
                c=dens[order],
                s=size,
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
            )
            centers, q = binned_quantiles_physical(x, y, xedges)
            qok = np.isfinite(q[1])
            if np.count_nonzero(qok) >= 2:
                ax.plot(centers[qok], q[1, qok], color="#d7301f", lw=1.45)
                ax.plot(centers[qok], q[0, qok], color="#d7301f", lw=0.95, ls="--")
                ax.plot(centers[qok], q[2, qok], color="#d7301f", lw=0.95, ls="--")
            ax.set_xscale("log")
            ax.set_ylim(*ylims[metric])
            ax.set_xlim(xedges[0], xedges[-1])
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row in (1, 3):
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            if row == 0 and col == 0:
                ax.legend(
                    handles=[
                        Line2D([0], [0], color="#d7301f", lw=1.45, label="Median"),
                        Line2D([0], [0], color="#d7301f", lw=0.95, ls="--", label="16-84%"),
                    ],
                    loc="upper left",
                    fontsize=5.9,
                    handlelength=1.6,
                )
    if last_sc is not None:
        cax = fig.add_axes([0.92, 0.14, 0.016, 0.72])
        cbar = fig.colorbar(last_sc, cax=cax)
        cbar.set_label("Local density", labelpad=2)
        cbar.ax.tick_params(labelsize=6.6, pad=1)
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.10, top=0.94, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_selected4_physical_axes")


def plot_selected4_morphology_physical_single(stats: dict[str, np.ndarray], xkey: str) -> Path:
    setup_style()
    selected = [57, 80, 97, 121]
    metrics = (
        ("a50", r"$A_{50}$", (0.36, 0.52), np.linspace(0.36, 0.52, 34)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.085), np.linspace(0.0, 0.085, 34)),
    )
    is_nesc = xkey == "nesc"
    xlabel = r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$" if is_nesc else r"$f_{\rm esc}$"
    title = r"Escape morphology versus $\dot{N}_{\rm esc}$" if is_nesc else r"Escape morphology versus $f_{\rm esc}$"
    stem = "fig_massive_leaker_morphology_selected4_physical_nesc" if is_nesc else "fig_massive_leaker_morphology_selected4_physical_fesc"
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.1), sharex=False)
    last_sc = None
    for row, (metric, ylabel, ylim, yedge) in enumerate(metrics):
        for col, snap in enumerate(selected):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            x = np.asarray(stats[f"{prefix}_{xkey}_dtm"], dtype=float)
            y = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
            ok = np.isfinite(x) & (x > 0) & np.isfinite(y)
            if np.count_nonzero(ok) < 5:
                continue
            if is_nesc:
                xedges = physical_bin_edges(x[ok], nbin=9)
                dens_x = np.log10(x[ok])
                dens_edges = np.linspace(np.log10(xedges[0]), np.log10(xedges[-1]), 38)
            else:
                lo, hi = np.nanpercentile(x[ok], [1.0, 99.5])
                lo = max(0.0, lo)
                hi = min(0.18, hi)
                xedges = np.linspace(lo, hi, 10)
                dens_x = x[ok]
                dens_edges = np.linspace(xedges[0], xedges[-1], 38)
            dens = density_by_rank_metric(dens_x, y[ok], dens_edges, yedge)
            order = np.argsort(np.nan_to_num(dens, nan=-1.0))
            size = 4.5 if ok.sum() > 2000 else 10.0
            alpha = 0.34 if ok.sum() > 2000 else 0.62
            last_sc = ax.scatter(
                x[ok][order],
                y[ok][order],
                c=dens[order],
                s=size,
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
            )
            centers, q = binned_quantiles_physical(x, y, xedges)
            qok = np.isfinite(q[1])
            if np.count_nonzero(qok) >= 2:
                ax.plot(centers[qok], q[1, qok], color="#d7301f", lw=1.45)
                ax.plot(centers[qok], q[0, qok], color="#d7301f", lw=0.95, ls="--")
                ax.plot(centers[qok], q[2, qok], color="#d7301f", lw=0.95, ls="--")
            if is_nesc:
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(base=10))
                ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_xlim(xedges[0], xedges[-1])
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)
            if row == 0 and col == 0:
                ax.legend(
                    handles=[
                        Line2D([0], [0], color="#d7301f", lw=1.45, label="Median"),
                        Line2D([0], [0], color="#d7301f", lw=0.95, ls="--", label="16-84%"),
                    ],
                    loc="upper left",
                    fontsize=5.9,
                    handlelength=1.6,
                )
    if last_sc is not None:
        cax = fig.add_axes([0.92, 0.18, 0.016, 0.64])
        cbar = fig.colorbar(last_sc, cax=cax)
        cbar.set_label("Local density", labelpad=2)
        cbar.ax.tick_params(labelsize=6.6, pad=1)
    fig.suptitle(title, y=0.995, fontsize=9.4)
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.16, top=0.88, hspace=0.0, wspace=0.0)
    return save(fig, stem)


def plot_selected4_morphology_physical_color(stats: dict[str, np.ndarray], xkey: str) -> Path:
    """Physical x-axis scatter where point colour is a complementary physics variable."""
    setup_style()
    selected = [57, 80, 97, 121]
    metrics = (
        ("a50", r"$A_{50}$", (0.36, 0.52), np.linspace(0.36, 0.52, 34)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.085), np.linspace(0.0, 0.085, 34)),
    )
    is_nesc = xkey == "nesc"
    if is_nesc:
        xlabel = r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$"
        title = r"Escape morphology versus $\dot{N}_{\rm esc}$"
        color_key = "fesc_dtm"
        color_label = r"$f_{\rm esc}$"
        cmap = "magma"
        norm = Normalize(vmin=0.02, vmax=0.18)
        stem = "fig_massive_leaker_morphology_physical_nesc_colored_by_fesc"
    else:
        xlabel = r"$f_{\rm esc}$"
        title = r"Escape morphology versus $f_{\rm esc}$"
        color_key = "ndot_int"
        color_label = r"$\dot{N}_{\rm int}\ [{\rm s}^{-1}]$"
        cmap = "viridis"
        vals = []
        for snap in selected:
            prefix = f"snap{snap:03d}"
            vals.append(np.asarray(stats[f"{prefix}_{color_key}"], dtype=float))
        all_vals = np.concatenate(vals)
        vmin, vmax = np.nanpercentile(all_vals[all_vals > 0], [2, 98])
        norm = LogNorm(vmin=vmin, vmax=vmax)
        stem = "fig_massive_leaker_morphology_physical_fesc_colored_by_nint"

    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.1), sharex=False)
    last_sc = None
    for row, (metric, ylabel, ylim, _yedge) in enumerate(metrics):
        for col, snap in enumerate(selected):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            x = np.asarray(stats[f"{prefix}_{xkey}_dtm"], dtype=float)
            y = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
            c = np.asarray(stats[f"{prefix}_{color_key}"], dtype=float)
            ok = np.isfinite(x) & (x > 0) & np.isfinite(y) & np.isfinite(c) & (c > 0)
            if np.count_nonzero(ok) < 5:
                continue
            if is_nesc:
                xedges = physical_bin_edges(x[ok], nbin=9)
            else:
                lo, hi = np.nanpercentile(x[ok], [1.0, 99.5])
                xedges = np.linspace(max(0.0, lo), min(0.18, hi), 10)
            order = np.argsort(c[ok])
            size = 4.8 if ok.sum() > 2000 else 10.0
            alpha = 0.40 if ok.sum() > 2000 else 0.68
            last_sc = ax.scatter(
                x[ok][order],
                y[ok][order],
                c=c[ok][order],
                s=size,
                cmap=cmap,
                norm=norm,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
            )
            centers, q = binned_quantiles_physical(x, y, xedges)
            qok = np.isfinite(q[1])
            if np.count_nonzero(qok) >= 2:
                line_kw = {
                    "color": "black",
                    "path_effects": [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()],
                    "zorder": 8,
                }
                ax.plot(centers[qok], q[1, qok], lw=1.35, **line_kw)
                ax.plot(centers[qok], q[0, qok], lw=0.95, ls="--", **line_kw)
                ax.plot(centers[qok], q[2, qok], lw=0.95, ls="--", **line_kw)
            if is_nesc:
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(base=10))
                ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_xlim(xedges[0], xedges[-1])
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)
            if row == 0 and col == 0:
                ax.legend(
                    handles=[
                        Line2D([0], [0], color="black", lw=1.35, label="Median"),
                        Line2D([0], [0], color="black", lw=0.95, ls="--", label="16-84%"),
                    ],
                    loc="upper left",
                    fontsize=5.9,
                    handlelength=1.6,
                )
    if last_sc is not None:
        cax = fig.add_axes([0.18, 0.045, 0.64, 0.020])
        cbar = fig.colorbar(last_sc, cax=cax, orientation="horizontal")
        cbar.set_label(color_label, labelpad=1)
        cbar.ax.tick_params(labelsize=6.6, pad=1)
    fig.suptitle(title, y=0.995, fontsize=9.4)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.19, top=0.88, hspace=0.0, wspace=0.0)
    return save(fig, stem)


def plot_selection_plane_physical_color(stats: dict[str, np.ndarray]) -> Path:
    """Show where efficient and luminous leakers sit in morphology space."""
    setup_style()
    selected = [57, 80, 97, 121]
    rows = (
        ("a50", r"$A_{50}$", "viridis", Normalize(vmin=0.36, vmax=0.49)),
        ("dipole", r"$D_{\rm esc}$", "magma", Normalize(vmin=0.0, vmax=0.085)),
    )
    nesc_all = []
    for snap in selected:
        prefix = f"snap{snap:03d}"
        nesc_all.append(np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float))
    nesc_all_arr = np.concatenate(nesc_all)
    nesc_good = nesc_all_arr[np.isfinite(nesc_all_arr) & (nesc_all_arr > 0)]
    ylo, yhi = np.nanpercentile(nesc_good, [0.3, 99.7])
    ylo = 10 ** np.floor(np.log10(ylo))
    yhi = 10 ** np.ceil(np.log10(yhi))

    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.35), sharex=True, sharey=True)
    row_mappables = []
    rng = np.random.default_rng(20260718)
    for row, (metric, cbar_label, cmap, norm) in enumerate(rows):
        sm = ScalarMappable(norm=norm, cmap=cmap)
        row_mappables.append(sm)
        for col, snap in enumerate(selected):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
            nesc = np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float)
            color = np.asarray(stats[f"{prefix}_{metric}_dtm"], dtype=float)
            ok = np.isfinite(fesc) & np.isfinite(nesc) & (fesc > 0) & (nesc > 0) & np.isfinite(color)
            if np.count_nonzero(ok) < 5:
                continue
            x = fesc[ok]
            y = nesc[ok]
            c = color[ok]
            qf = np.nanpercentile(fesc[ok], 75.0)
            qn = np.nanpercentile(nesc[ok], 75.0)
            # A tiny deterministic jitter avoids vertical banding from catalog precision
            # while preserving the physical scale.
            jitter = rng.normal(0.0, 4.0e-4, size=x.size)
            order = np.argsort(c)
            size = 4.3 if x.size > 2500 else 10.0
            alpha = 0.38 if x.size > 2500 else 0.72
            ax.scatter(
                np.clip(x[order] + jitter[order], 0.0, 0.18),
                y[order],
                c=c[order],
                s=size,
                cmap=cmap,
                norm=norm,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            ax.axvline(qf, color="black", lw=0.85, ls="--", alpha=0.85, zorder=5)
            ax.axhline(qn, color="black", lw=0.85, ls="--", alpha=0.85, zorder=5)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_yscale("log")
            ax.set_xlim(0.0, 0.18)
            ax.set_ylim(ylo, yhi)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0.0, 0.06, 0.12, 0.18]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(3))
            ax.yaxis.set_major_locator(FixedLocator([1.0e53, 1.0e54, 1.0e55]))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if row == 0:
                ax.set_yticklabels(["", r"$10^{54}$", r"$10^{55}$"])
            else:
                ax.set_yticklabels([r"$10^{53}$", r"$10^{54}$", ""])
            if col == 0:
                ax.set_xticklabels(["0.00", "0.06", "0.12", ""])
            elif col == len(selected) - 1:
                ax.set_xticklabels(["", "0.06", "0.12", "0.18"])
            else:
                ax.set_xticklabels(["", "0.06", "0.12", ""])
            if col == 0:
                ax.set_ylabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel(r"$f_{\rm esc}$")
            else:
                ax.tick_params(labelbottom=False)

    fig.subplots_adjust(left=0.10, right=0.895, bottom=0.14, top=0.92, hspace=0.0, wspace=0.0)
    top_pos = axes[0, -1].get_position()
    bot_pos = axes[1, -1].get_position()
    cbar_x = top_pos.x1
    cbar_w = 0.010
    cax0 = fig.add_axes([cbar_x, top_pos.y0, cbar_w, top_pos.height])
    cb0 = fig.colorbar(row_mappables[0], cax=cax0)
    cb0.set_label(rows[0][1], labelpad=2)
    cb0.ax.tick_params(labelsize=6.6, pad=1)
    cax1 = fig.add_axes([cbar_x, bot_pos.y0, cbar_w, bot_pos.height])
    cb1 = fig.colorbar(row_mappables[1], cax=cax1)
    cb1.set_label(rows[1][1], labelpad=2)
    cb1.ax.tick_params(labelsize=6.6, pad=1)
    return save(fig, "fig_massive_leaker_morphology_selection_plane_physical_color")


def read_indexed_float(handle: h5py.File, key: str, idx: np.ndarray) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return np.empty(0, dtype=np.float64)
    if idx.size >= FULL_COLUMN_INDEX_THRESHOLD:
        values = np.asarray(handle[key][:], dtype=np.float64)
        return values[idx]
    order = np.argsort(idx)
    sorted_idx = idx[order]
    vals = np.asarray(handle[key][sorted_idx], dtype=np.float64)
    out = np.empty_like(vals)
    out[order] = vals
    return out


def read_gas_opacity_for_map_gids(snap: int, gids: np.ndarray, stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    path = base.catalog_path(snap, "dtm")
    with h5py.File(path, "r", rdcc_nbytes=512 * 1024 * 1024) as handle:
        scalar_idx = base.scalar_indices_for_gids(np.asarray(handle["gid"][:], dtype=np.int64), gids)
        ok = scalar_idx >= 0
        scalar_idx_valid = scalar_idx[ok]
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        mgas = np.full(gids.size, np.nan, dtype=np.float64)
        rvir = np.full(gids.size, np.nan, dtype=np.float64)
        f_hi = np.full(gids.size, np.nan, dtype=np.float64)
        f_abs = np.full(gids.size, np.nan, dtype=np.float64)
        if scalar_idx_valid.size:
            mgas[ok] = read_indexed_float(handle, "M_gas", scalar_idx_valid) * mass_unit
            rvir[ok] = read_indexed_float(handle, "R_200", scalar_idx_valid) / h / (1.0 + z)
            hi_key = "f_HI_corr" if "f_HI_corr" in handle else "f_HI"
            abs_key = "f_abs_corr" if "f_abs_corr" in handle else "f_abs"
            f_hi[ok] = read_indexed_float(handle, hi_key, scalar_idx_valid)
            f_abs[ok] = read_indexed_float(handle, abs_key, scalar_idx_valid)

    area = np.pi * rvir**2
    sigma_gas = np.divide(mgas, area, out=np.full_like(mgas, np.nan), where=area > 0)
    volume = (4.0 / 3.0) * np.pi * (rvir * KPC_CM) ** 3
    ngas = np.divide(mgas * MSUN_G, volume * M_PROTON_G, out=np.full_like(mgas, np.nan), where=volume > 0)
    prefix = f"snap{snap:03d}"
    f_dtm = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
    f_df = np.asarray(stats[f"{prefix}_fesc_dustfree"], dtype=float)
    dust_ratio = np.divide(f_dtm, f_df, out=np.full_like(f_dtm, np.nan), where=f_df > 0)
    return {
        "log_sigma_gas": np.log10(np.clip(sigma_gas, 1.0e-99, None)),
        "log_ngas": np.log10(np.clip(ngas, 1.0e-99, None)),
        "f_hi": np.clip(f_hi, 0.0, 1.0),
        "f_abs": np.clip(f_abs, 0.0, 1.0),
        "log_dust_ratio": np.log10(np.clip(dust_ratio, 1.0e-6, 10.0)),
    }


def plot_gas_opacity_selection_plane(stats: dict[str, np.ndarray]) -> Path:
    """Same leaker plane coloured by gas and absorption diagnostics."""
    setup_style()
    selected = [57, 80, 97, 121]
    rows = (
        ("log_sigma_gas", r"$\log_{10}\Sigma_{\rm gas}\ [M_\odot\,{\rm pkpc}^{-2}]$", "viridis"),
        ("log_ngas", r"$\log_{10}\langle n_{\rm gas}\rangle_V\ [{\rm cm}^{-3}]$", "cividis"),
        ("f_hi", r"$f_{\rm HI,abs}$", "magma"),
        ("log_dust_ratio", r"$\log_{10}(f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree})$", "coolwarm"),
    )
    nesc_all = []
    gas_cache: dict[int, dict[str, np.ndarray]] = {}
    row_values: dict[str, list[np.ndarray]] = {key: [] for key, _, _ in rows}
    for snap in selected:
        prefix = f"snap{snap:03d}"
        nesc_all.append(np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float))
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        gas_cache[snap] = read_gas_opacity_for_map_gids(snap, gids, stats)
        for key, _, _ in rows:
            row_values[key].append(gas_cache[snap][key])

    nesc_good = np.concatenate(nesc_all)
    nesc_good = nesc_good[np.isfinite(nesc_good) & (nesc_good > 0)]
    ylo, yhi = np.nanpercentile(nesc_good, [0.3, 99.7])
    ylo = 10 ** np.floor(np.log10(ylo))
    yhi = 10 ** np.ceil(np.log10(yhi))

    norms: dict[str, Normalize] = {}
    for key, _, _ in rows:
        vals = np.concatenate(row_values[key])
        vals = vals[np.isfinite(vals)]
        if key == "f_hi":
            lo, hi = np.nanpercentile(vals, [2, 98])
            norms[key] = Normalize(vmin=max(0.0, lo), vmax=min(1.0, hi))
        elif key == "log_dust_ratio":
            lo, hi = np.nanpercentile(vals, [2, 98])
            lim = max(abs(lo), abs(hi), 0.03)
            norms[key] = Normalize(vmin=-lim, vmax=lim)
        else:
            lo, hi = np.nanpercentile(vals, [2, 98])
            norms[key] = Normalize(vmin=lo, vmax=hi)

    fig, axes = plt.subplots(4, 4, figsize=(6.9, 5.45), sharex=True, sharey=True)
    rng = np.random.default_rng(20260718)
    row_mappables = []
    for row, (key, cbar_label, cmap) in enumerate(rows):
        row_mappables.append(ScalarMappable(norm=norms[key], cmap=cmap))
        for col, snap in enumerate(selected):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
            nesc = np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float)
            color = gas_cache[snap][key]
            ok = np.isfinite(fesc) & np.isfinite(nesc) & (fesc > 0) & (nesc > 0) & np.isfinite(color)
            if np.count_nonzero(ok) < 5:
                continue
            qf = np.nanpercentile(fesc[ok], 75.0)
            qn = np.nanpercentile(nesc[ok], 75.0)
            jitter = rng.normal(0.0, 4.0e-4, size=np.count_nonzero(ok))
            order = np.argsort(color[ok])
            ax.scatter(
                np.clip(fesc[ok][order] + jitter[order], 0.0, 0.18),
                nesc[ok][order],
                c=color[ok][order],
                s=3.7 if np.count_nonzero(ok) > 2500 else 8.5,
                cmap=cmap,
                norm=norms[key],
                alpha=0.34 if np.count_nonzero(ok) > 2500 else 0.68,
                linewidths=0,
                rasterized=True,
            )
            ax.axvline(qf, color="black", lw=0.75, ls="--", alpha=0.82)
            ax.axhline(qn, color="black", lw=0.75, ls="--", alpha=0.82)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_yscale("log")
            ax.set_xlim(0.0, 0.18)
            ax.set_ylim(ylo, yhi)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0.0, 0.06, 0.12, 0.18]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(3))
            ax.yaxis.set_major_locator(FixedLocator([1.0e53, 1.0e54, 1.0e55]))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if row == 0:
                ax.set_yticklabels(["", r"$10^{54}$", r"$10^{55}$"])
            elif row == axes.shape[0] - 1:
                ax.set_yticklabels([r"$10^{53}$", r"$10^{54}$", ""])
            else:
                ax.set_yticklabels(["", r"$10^{54}$", ""])
            if col == 0:
                ax.set_ylabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
            else:
                ax.tick_params(labelleft=False)
            if row == axes.shape[0] - 1:
                ax.set_xlabel(r"$f_{\rm esc}$")
                if col == 0:
                    ax.set_xticklabels(["0.00", "0.06", "0.12", ""])
                elif col == len(selected) - 1:
                    ax.set_xticklabels(["", "0.06", "0.12", "0.18"])
                else:
                    ax.set_xticklabels(["", "0.06", "0.12", ""])
            else:
                ax.tick_params(labelbottom=False)

    fig.subplots_adjust(left=0.10, right=0.890, bottom=0.095, top=0.935, hspace=0.0, wspace=0.0)
    for row, (_key, cbar_label, _cmap) in enumerate(rows):
        pos = axes[row, -1].get_position()
        cax = fig.add_axes([pos.x1, pos.y0, 0.010, pos.height])
        cbar = fig.colorbar(row_mappables[row], cax=cax)
        cbar.set_label(cbar_label, labelpad=2)
        cbar.ax.tick_params(labelsize=6.3, pad=1)
    return save(fig, "fig_massive_leaker_gas_opacity_selection_plane")


def read_source_geometry_for_map_gids(snap: int, gids: np.ndarray) -> dict[str, np.ndarray]:
    path = GEOMETRY_CACHE_DIR / f"escape_source_geometry_snap{snap:03d}_v1.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        src_gid = np.asarray(data["gid"], dtype=np.int64)
        order = np.argsort(src_gid)
        sorted_gid = src_gid[order]
        loc = np.searchsorted(sorted_gid, gids)
        ok = loc < sorted_gid.size
        ok[ok] &= sorted_gid[loc[ok]] == gids[ok]
        src_rows = order[loc[ok]]
        out: dict[str, np.ndarray] = {}
        for key in ("neff_src", "top10_src", "d_src", "r_src_r200", "cos_esc_src"):
            vals = np.full(gids.size, np.nan, dtype=np.float64)
            if key in data:
                vals[ok] = np.asarray(data[key], dtype=np.float64)[src_rows]
            out[key] = vals
    return out


def plot_source_geometry_selection_plane(stats: dict[str, np.ndarray]) -> Path:
    """Leaker plane coloured by source concentration and source-escape geometry."""
    setup_style()
    selected = [57, 80, 97, 121]
    rows = (
        ("log_neff_src", r"$\log_{10}N_{\rm src}^{\rm eff}$", "viridis"),
        ("top10_src", "Top 10% source fraction", "magma"),
        ("r_src_r200", r"$r_{\rm src}/R_{200}$", "cividis"),
        ("cos_esc_src", r"$\cos\alpha_{\rm esc,src}$", "coolwarm"),
    )
    nesc_all = []
    src_cache: dict[int, dict[str, np.ndarray]] = {}
    row_values: dict[str, list[np.ndarray]] = {key: [] for key, _, _ in rows}
    for snap in selected:
        prefix = f"snap{snap:03d}"
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        raw = read_source_geometry_for_map_gids(snap, gids)
        if not raw:
            continue
        src_cache[snap] = {
            "log_neff_src": np.log10(np.clip(raw["neff_src"], 1.0e-99, None)),
            "top10_src": raw["top10_src"],
            "r_src_r200": raw["r_src_r200"],
            "cos_esc_src": raw["cos_esc_src"],
        }
        nesc_all.append(np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float))
        for key, _, _ in rows:
            row_values[key].append(src_cache[snap][key])

    nesc_good = np.concatenate(nesc_all)
    nesc_good = nesc_good[np.isfinite(nesc_good) & (nesc_good > 0)]
    ylo, yhi = np.nanpercentile(nesc_good, [0.3, 99.7])
    ylo = 10 ** np.floor(np.log10(ylo))
    yhi = 10 ** np.ceil(np.log10(yhi))

    norms: dict[str, Normalize] = {}
    for key, _, _ in rows:
        vals = np.concatenate(row_values[key])
        vals = vals[np.isfinite(vals)]
        if key == "cos_esc_src":
            lim = max(abs(np.nanpercentile(vals, 2)), abs(np.nanpercentile(vals, 98)), 0.5)
            norms[key] = Normalize(vmin=-lim, vmax=lim)
        elif key == "r_src_r200":
            lo, hi = np.nanpercentile(vals, [2, 98])
            norms[key] = Normalize(vmin=max(0.0, lo), vmax=min(1.0, hi))
        else:
            lo, hi = np.nanpercentile(vals, [2, 98])
            norms[key] = Normalize(vmin=lo, vmax=hi)

    fig, axes = plt.subplots(4, 4, figsize=(6.9, 5.45), sharex=True, sharey=True)
    rng = np.random.default_rng(20260718)
    row_mappables = []
    for row, (key, cbar_label, cmap) in enumerate(rows):
        row_mappables.append(ScalarMappable(norm=norms[key], cmap=cmap))
        for col, snap in enumerate(selected):
            if snap not in src_cache:
                continue
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
            nesc = np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float)
            color = src_cache[snap][key]
            ok = np.isfinite(fesc) & np.isfinite(nesc) & (fesc > 0) & (nesc > 0) & np.isfinite(color)
            if np.count_nonzero(ok) < 5:
                continue
            qf = np.nanpercentile(fesc[ok], 75.0)
            qn = np.nanpercentile(nesc[ok], 75.0)
            jitter = rng.normal(0.0, 4.0e-4, size=np.count_nonzero(ok))
            order = np.argsort(color[ok])
            ax.scatter(
                np.clip(fesc[ok][order] + jitter[order], 0.0, 0.18),
                nesc[ok][order],
                c=color[ok][order],
                s=3.7 if np.count_nonzero(ok) > 2500 else 8.5,
                cmap=cmap,
                norm=norms[key],
                alpha=0.34 if np.count_nonzero(ok) > 2500 else 0.68,
                linewidths=0,
                rasterized=True,
            )
            ax.axvline(qf, color="black", lw=0.75, ls="--", alpha=0.82)
            ax.axhline(qn, color="black", lw=0.75, ls="--", alpha=0.82)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_yscale("log")
            ax.set_xlim(0.0, 0.18)
            ax.set_ylim(ylo, yhi)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0.0, 0.06, 0.12, 0.18]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(3))
            ax.yaxis.set_major_locator(FixedLocator([1.0e53, 1.0e54, 1.0e55]))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if row == 0:
                ax.set_yticklabels(["", r"$10^{54}$", r"$10^{55}$"])
            elif row == axes.shape[0] - 1:
                ax.set_yticklabels([r"$10^{53}$", r"$10^{54}$", ""])
            else:
                ax.set_yticklabels(["", r"$10^{54}$", ""])
            if col == 0:
                ax.set_ylabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
            else:
                ax.tick_params(labelleft=False)
            if row == axes.shape[0] - 1:
                ax.set_xlabel(r"$f_{\rm esc}$")
                if col == 0:
                    ax.set_xticklabels(["0.00", "0.06", "0.12", ""])
                elif col == len(selected) - 1:
                    ax.set_xticklabels(["", "0.06", "0.12", "0.18"])
                else:
                    ax.set_xticklabels(["", "0.06", "0.12", ""])
            else:
                ax.tick_params(labelbottom=False)

    fig.subplots_adjust(left=0.10, right=0.890, bottom=0.095, top=0.935, hspace=0.0, wspace=0.0)
    for row, (_key, cbar_label, _cmap) in enumerate(rows):
        pos = axes[row, -1].get_position()
        cax = fig.add_axes([pos.x1, pos.y0, 0.010, pos.height])
        cbar = fig.colorbar(row_mappables[row], cax=cax)
        cbar.set_label(cbar_label, labelpad=2)
        cbar.ax.tick_params(labelsize=6.3, pad=1)
    return save(fig, "fig_massive_leaker_source_geometry_selection_plane")


def matched_high_low_indices(
    log_mhalo: np.ndarray,
    log_ndot: np.ndarray,
    fesc: np.ndarray,
    valid: np.ndarray,
    bin_width: float = 0.15,
    min_per_bin: int = 3,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    rng = np.random.default_rng(20260718)
    hi_thr = float(np.nanpercentile(fesc[valid], 75.0))
    lo_thr = float(np.nanpercentile(fesc[valid], 25.0))
    hi = valid & (fesc >= hi_thr)
    lo = valid & (fesc <= lo_thr)
    m_edges = np.arange(
        np.floor(np.nanmin(log_mhalo[valid]) / bin_width) * bin_width,
        np.ceil(np.nanmax(log_mhalo[valid]) / bin_width) * bin_width + bin_width * 1.01,
        bin_width,
    )
    n_edges = np.arange(
        np.floor(np.nanmin(log_ndot[valid]) / bin_width) * bin_width,
        np.ceil(np.nanmax(log_ndot[valid]) / bin_width) * bin_width + bin_width * 1.01,
        bin_width,
    )
    im = np.searchsorted(m_edges, log_mhalo, side="right") - 1
    in_ = np.searchsorted(n_edges, log_ndot, side="right") - 1
    pick_hi: list[int] = []
    pick_lo: list[int] = []
    for i in range(len(m_edges) - 1):
        for j in range(len(n_edges) - 1):
            a = np.flatnonzero(hi & (im == i) & (in_ == j))
            b = np.flatnonzero(lo & (im == i) & (in_ == j))
            n = min(a.size, b.size)
            if n >= min_per_bin:
                pick_hi.extend(rng.choice(a, n, replace=False).tolist())
                pick_lo.extend(rng.choice(b, n, replace=False).tolist())
    return np.asarray(pick_hi, dtype=np.int64), np.asarray(pick_lo, dtype=np.int64), hi_thr, lo_thr


def plot_source_geometry_matched_controls(stats: dict[str, np.ndarray]) -> Path:
    """Matched high/low leaker source-geometry diagnostic at fixed Mhalo and Nint."""
    setup_style()
    selected = [57, 80, 97, 121]
    rows = (
        ("log_neff_src", r"$\log_{10}N_{\rm src}^{\rm eff}$", (1.05, 2.45)),
        ("top10_src", "Top 10% source fraction", (0.78, 1.01)),
        ("r_src_r200", r"$r_{\rm src}/R_{200}$", (0.0, 0.085)),
        ("cos_esc_src", r"$\cos\alpha_{\rm esc,src}$", (-0.45, 0.65)),
    )
    colors = {"low": "#2b6cb0", "high": "#c2410c"}
    fig, axes = plt.subplots(4, 4, figsize=(6.8, 5.2), sharex=True)
    rng = np.random.default_rng(20260718)
    summary_lines = [
        "# snap z matched_pairs high_fesc_threshold low_fesc_threshold metric high_p16 high_p50 high_p84 low_p16 low_p50 low_p84"
    ]
    for col, snap in enumerate(selected):
        path = GEOMETRY_CACHE_DIR / f"escape_source_geometry_snap{snap:03d}_v1.npz"
        with np.load(path, allow_pickle=False) as data:
            z = float(data["z"])
            fesc = np.asarray(data["fesc"], dtype=float)
            log_mhalo = np.asarray(data["log_mhalo"], dtype=float)
            log_ndot = np.asarray(data["log_ndot"], dtype=float)
            raw = {
                "log_neff_src": np.log10(np.clip(np.asarray(data["neff_src"], dtype=float), 1.0e-99, None)),
                "top10_src": np.asarray(data["top10_src"], dtype=float),
                "r_src_r200": np.asarray(data["r_src_r200"], dtype=float),
                "cos_esc_src": np.asarray(data["cos_esc_src"], dtype=float),
            }
        valid = np.isfinite(fesc) & np.isfinite(log_mhalo) & np.isfinite(log_ndot)
        for arr in raw.values():
            valid &= np.isfinite(arr)
        hi_idx, lo_idx, hi_thr, lo_thr = matched_high_low_indices(log_mhalo, log_ndot, fesc, valid)
        for row, (key, ylabel, ylim) in enumerate(rows):
            ax = axes[row, col]
            if hi_idx.size:
                for xpos, idx, color in ((0.85, lo_idx, colors["low"]), (1.15, hi_idx, colors["high"])):
                    vals = raw[key][idx]
                    q16, q50, q84 = np.nanpercentile(vals, [16, 50, 84])
                    ax.vlines(xpos, q16, q84, color=color, lw=1.25)
                    ax.plot(xpos, q50, marker="o", ms=3.5, color=color)
                    if vals.size <= 220:
                        jitter = rng.normal(0.0, 0.018, size=vals.size)
                        ax.scatter(np.full(vals.size, xpos) + jitter, vals, s=4.5, color=color, alpha=0.22, linewidths=0, rasterized=True)
                    summary_lines.append(
                        f"{snap:03d} {z:.6f} {hi_idx.size} {hi_thr:.8e} {lo_thr:.8e} {key} "
                        f"{np.nanpercentile(raw[key][hi_idx],16):.8e} {np.nanmedian(raw[key][hi_idx]):.8e} {np.nanpercentile(raw[key][hi_idx],84):.8e} "
                        f"{np.nanpercentile(raw[key][lo_idx],16):.8e} {np.nanmedian(raw[key][lo_idx]):.8e} {np.nanpercentile(raw[key][lo_idx],84):.8e}"
                    )
            ax.set_xlim(0.55, 1.45)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0.85, 1.15]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                title = rf"$z={z:.1f}$"
                if hi_idx.size:
                    title += "\n" + rf"$N_{{\rm pair}}={hi_idx.size}$"
                else:
                    title += "\n" + r"no matched bins"
                ax.set_title(title, fontsize=8.2)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xticklabels(["low", "high"], rotation=0)
            else:
                ax.tick_params(labelbottom=False)
    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], marker="o", color=colors["low"], lw=1.2, label="low $f_{\\rm esc}$"),
            Line2D([0], [0], marker="o", color=colors["high"], lw=1.2, label="high $f_{\\rm esc}$"),
        ],
        loc="upper left",
        fontsize=5.8,
        handlelength=1.4,
    )
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.09, top=0.91, hspace=0.0, wspace=0.0)
    out_summary = OUT_DIR / "fig_massive_leaker_source_geometry_matched_controls_summary.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(summary_lines) + "\n")
    shutil.copy2(out_summary, TEXT_FIG_DIR / out_summary.name)
    return save(fig, "fig_massive_leaker_source_geometry_matched_controls")


def source_age_cache_path(snap: int, sample_label: str = "full") -> Path:
    if sample_label == "full":
        return SOURCE_AGE_CACHE_DIR / f"massive_leaker_source_age_snap{snap:03d}_v1.npz"
    return SOURCE_AGE_CACHE_DIR / f"massive_leaker_source_age_snap{snap:03d}_{sample_label}_v1.npz"


def read_source_age_for_map_gids(
    snap: int,
    gids: np.ndarray,
    force: bool = False,
    sample_label: str = "full",
) -> dict[str, np.ndarray]:
    """Read or build source-age metrics for massive-map halo gids.

    Catalog `age_star` is stored in Gyr; this function returns Myr.  The
    metrics are weighted by the per-star intrinsic ionizing luminosity, because
    the timing relevant for LyC escape is the timing of the ionizing sources,
    not the mass-weighted age of the whole stellar population.
    """
    cache = source_age_cache_path(snap, sample_label=sample_label)
    if cache.exists() and not force:
        with np.load(cache, allow_pickle=False) as data:
            age_gid = np.asarray(data["gid"], dtype=np.int64)
            order = np.argsort(age_gid)
            sorted_gid = age_gid[order]
            loc = np.searchsorted(sorted_gid, gids)
            ok = loc < sorted_gid.size
            ok[ok] &= sorted_gid[loc[ok]] == gids[ok]
            rows = order[loc[ok]]
            out: dict[str, np.ndarray] = {}
            for key in data.files:
                if key in {"gid", "snap", "z"}:
                    continue
                vals = np.full(gids.size, np.nan, dtype=np.float64)
                vals[ok] = np.asarray(data[key], dtype=np.float64)[rows]
                out[key] = vals
            return out

    path = base.catalog_path(snap, "dtm")
    with h5py.File(path, "r") as f:
        if "stars" not in f or "age_star" not in f["stars"] or "Ndot_int" not in f["stars"]:
            return {}
        star_gid = np.asarray(f["stars/gid"][:], dtype=np.int64)
        offset = np.asarray(f["stars/offset"][:], dtype=np.int64)
        order = np.argsort(star_gid)
        sorted_gid = star_gid[order]
        loc = np.searchsorted(sorted_gid, gids)
        ok = loc < sorted_gid.size
        ok[ok] &= sorted_gid[loc[ok]] == gids[ok]
        rows = order[loc[ok]]

        payload = {
            "gid": gids.copy(),
            "age_ndot_myr": np.full(gids.size, np.nan, dtype=np.float64),
            "age_dom_myr": np.full(gids.size, np.nan, dtype=np.float64),
            "age_p16_myr": np.full(gids.size, np.nan, dtype=np.float64),
            "age_p84_myr": np.full(gids.size, np.nan, dtype=np.float64),
            "f_ndot_age_lt3": np.full(gids.size, np.nan, dtype=np.float64),
            "f_ndot_age_lt5": np.full(gids.size, np.nan, dtype=np.float64),
            "f_ndot_age_lt10": np.full(gids.size, np.nan, dtype=np.float64),
            "n_star_src": np.full(gids.size, np.nan, dtype=np.float64),
        }
        age_ds = f["stars/age_star"]
        ndot_ds = f["stars/Ndot_int"]
        target_positions = np.flatnonzero(ok)
        starts_for_sort = offset[rows]
        sort_order = np.argsort(starts_for_sort)
        for target_pos, row in zip(target_positions[sort_order], rows[sort_order]):
            start = int(offset[row])
            stop = int(offset[row + 1])
            if stop <= start:
                continue
            age = np.asarray(age_ds[start:stop], dtype=np.float64) * 1000.0
            ndot = np.asarray(ndot_ds[start:stop], dtype=np.float64)
            good = np.isfinite(age) & np.isfinite(ndot) & (age >= 0.0) & (ndot > 0.0)
            if not np.any(good):
                continue
            age = age[good]
            ndot = ndot[good]
            total = float(np.sum(ndot))
            if total <= 0.0:
                continue
            sorter = np.argsort(age)
            age_sorted = age[sorter]
            w_sorted = ndot[sorter]
            cdf = np.cumsum(w_sorted) / total
            payload["age_ndot_myr"][target_pos] = float(np.sum(age * ndot) / total)
            payload["age_dom_myr"][target_pos] = float(age[np.argmax(ndot)])
            payload["age_p16_myr"][target_pos] = float(np.interp(0.16, cdf, age_sorted))
            payload["age_p84_myr"][target_pos] = float(np.interp(0.84, cdf, age_sorted))
            payload["f_ndot_age_lt3"][target_pos] = float(np.sum(ndot[age < 3.0]) / total)
            payload["f_ndot_age_lt5"][target_pos] = float(np.sum(ndot[age < 5.0]) / total)
            payload["f_ndot_age_lt10"][target_pos] = float(np.sum(ndot[age < 10.0]) / total)
            payload["n_star_src"][target_pos] = float(age.size)

        SOURCE_AGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache,
            snap=np.asarray(snap, dtype=np.int32),
            z=np.asarray(float(f.attrs["Redshift"]), dtype=np.float64),
            **payload,
        )
        print(f"[cache] {cache}", flush=True)
        return {key: value for key, value in payload.items() if key != "gid"}


def plot_source_age_matched_controls(stats: dict[str, np.ndarray]) -> Path:
    """Matched high/low leaker timing diagnostic at fixed Mhalo and Nint."""
    setup_style()
    # First-pass timing diagnostic uses snapshots with fast, complete catalog
    # star-age access.  snap116 is valid but slow with the current random-slice
    # reader, so it is deferred to an optimized cache build rather than mixing a
    # partial long-running I/O task into the figure.
    selected = [80, 92, 97]
    rows = (
        ("age_ndot_myr", r"$\langle t_\star\rangle_{\dot N}\ [{\rm Myr}]$", (3.0, 6.7), "linear"),
        ("f_ndot_age_lt3", r"$f_{\dot N}(t_\star<3\,{\rm Myr})$", (0.48, 0.76), "linear"),
        ("f_ndot_age_3to10", r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$", (0.20, 0.42), "linear"),
        ("f_ndot_age_lt10", r"$f_{\dot N}(t_\star<10\,{\rm Myr})$", (0.86, 0.98), "linear"),
    )
    colors = {"low": "#2b6cb0", "high": "#c2410c"}
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(7.25, 5.65), sharex=True)
    summary_lines = [
        "# snap z matched_pairs high_fesc_threshold low_fesc_threshold metric high_p16 high_p50 high_p84 low_p16 low_p50 low_p84"
    ]

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
        log_mhalo = np.asarray(stats[f"{prefix}_log_mhalo"], dtype=float)
        log_ndot = np.log10(np.clip(np.asarray(stats[f"{prefix}_ndot_int"], dtype=float), 1.0e-99, None))
        ages = read_source_age_for_map_gids(snap, gids)
        metric_arrays = {
            "age_ndot_myr": ages.get("age_ndot_myr", np.full(gids.size, np.nan)),
            "f_ndot_age_lt3": ages.get("f_ndot_age_lt3", np.full(gids.size, np.nan)),
            "f_ndot_age_3to10": ages.get("f_ndot_age_lt10", np.full(gids.size, np.nan))
            - ages.get("f_ndot_age_lt3", np.full(gids.size, np.nan)),
            "f_ndot_age_lt10": ages.get("f_ndot_age_lt10", np.full(gids.size, np.nan)),
        }
        valid = np.isfinite(fesc) & np.isfinite(log_mhalo) & np.isfinite(log_ndot)
        for arr in metric_arrays.values():
            valid &= np.isfinite(arr)
        if not np.any(valid):
            hi_idx = lo_idx = np.empty(0, dtype=np.int64)
        else:
            hi_idx, lo_idx, hi_thr, lo_thr = matched_high_low_indices(log_mhalo, log_ndot, fesc, valid)

        for row, (key, ylabel, ylim, scale) in enumerate(rows):
            ax = axes[row, col]
            vals = metric_arrays[key]
            if hi_idx.size:
                for xpos, idx, color in ((0.85, lo_idx, colors["low"]), (1.15, hi_idx, colors["high"])):
                    data_vals = vals[idx]
                    q16, q50, q84 = np.nanpercentile(data_vals, [16, 50, 84])
                    ax.vlines(xpos, q16, q84, color=color, lw=1.25)
                    ax.plot(xpos, q50, marker="o", ms=3.3, color=color)
                summary_lines.append(
                    f"{snap:03d} {z:.6f} {hi_idx.size} {hi_thr:.8e} {lo_thr:.8e} {key} "
                    f"{np.nanpercentile(vals[hi_idx],16):.8e} {np.nanmedian(vals[hi_idx]):.8e} {np.nanpercentile(vals[hi_idx],84):.8e} "
                    f"{np.nanpercentile(vals[lo_idx],16):.8e} {np.nanmedian(vals[lo_idx]):.8e} {np.nanpercentile(vals[lo_idx],84):.8e}"
                )
            ax.set_xlim(0.55, 1.45)
            ax.set_ylim(*ylim)
            if scale == "log":
                ax.set_yscale("log")
                ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0.85, 1.15]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                title = rf"$z={z:.1f}$"
                title += "\n" + (rf"$N_{{\rm pair}}={hi_idx.size}$" if hi_idx.size else "no matched bins")
                ax.set_title(title, fontsize=8.0)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xticklabels(["low", "high"])
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], marker="o", color=colors["low"], lw=1.2, label="low $f_{\\rm esc}$"),
            Line2D([0], [0], marker="o", color=colors["high"], lw=1.2, label="high $f_{\\rm esc}$"),
        ],
        loc="upper left",
        fontsize=5.8,
        handlelength=1.4,
    )
    fig.subplots_adjust(left=0.145, right=0.99, bottom=0.095, top=0.905, hspace=0.0, wspace=0.0)
    out_summary = OUT_DIR / "fig_massive_leaker_source_age_matched_controls_summary.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(summary_lines) + "\n")
    shutil.copy2(out_summary, TEXT_FIG_DIR / out_summary.name)
    return save(fig, "fig_massive_leaker_source_age_matched_controls")


def split_field_path_from_base(base_path: Path, ptype: str, field: str, snap: int) -> Path:
    return base_path / ptype / f"{field}_{snap:03d}.hdf5"


def read_snapshot_meta_from_base(snap: int, base_path: Path = FLAGSHIP_NEW_OUTPUT) -> dict[str, float]:
    with h5py.File(base_path / f"snap_{snap:03d}.hdf5", "r", rdcc_nbytes=32 * 1024 * 1024) as handle:
        header = handle["Header"].attrs
        params = handle["Parameters"].attrs
        box_code = float(header["BoxSize"])
        a = float(header["Time"])
        h = float(params["HubbleParam"])
        int_scale = float(header.get("IntToCoordFactor", box_code / (2**32)))
    return {
        "box_code": box_code,
        "a": a,
        "h": h,
        "coord_factor": int_scale * a / h,
        "box_phys_pkpc": box_code * a / h,
        "mass_unit_msun": 1.0e10 / h,
    }


def read_split_field_from_base(
    base_path: Path,
    snap: int,
    ptype: str,
    field: str,
    start: int,
    count: int,
) -> np.ndarray:
    if count <= 0:
        return np.empty(0)
    slc = slice(int(start), int(start + count))
    split = split_field_path_from_base(base_path, ptype, field, snap)
    if split.exists():
        with h5py.File(split, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
            return np.asarray(handle[field][slc])
    with h5py.File(base_path / f"snap_{snap:03d}.hdf5", "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        return np.asarray(handle[f"{ptype}/{field}"][slc])


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(good):
        return np.nan
    v = values[good]
    w = weights[good]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def minimal_image(delta: np.ndarray, box_phys_pkpc: float) -> np.ndarray:
    return delta - box_phys_pkpc * np.round(delta / box_phys_pkpc)


def gas_kinematics_cache_path(snap: int, sample_label: str = "matched") -> Path:
    return KINEMATICS_CACHE_DIR / f"massive_leaker_gas_kinematics_snap{snap:03d}_{sample_label}_v1.npz"


def read_gas_kinematics_for_gids(
    snap: int,
    gids: np.ndarray,
    esc_vec: np.ndarray,
    force: bool = False,
    sample_label: str = "matched",
) -> dict[str, np.ndarray]:
    """Read or build gas kinematic summaries for requested gids.

    The velocity aperture is gas within R200.  Velocities are measured after
    subtracting the mass-weighted bulk gas velocity in the same aperture.
    """
    cache = gas_kinematics_cache_path(snap, sample_label)
    if cache.exists() and not force:
        with np.load(cache, allow_pickle=False) as data:
            kin_gid = np.asarray(data["gid"], dtype=np.int64)
            order = np.argsort(kin_gid)
            sorted_gid = kin_gid[order]
            loc = np.searchsorted(sorted_gid, gids)
            ok = loc < sorted_gid.size
            ok[ok] &= sorted_gid[loc[ok]] == gids[ok]
            rows = order[loc[ok]]
            out: dict[str, np.ndarray] = {}
            for key in data.files:
                if key in {"gid", "snap", "z"}:
                    continue
                vals = np.full(gids.size, np.nan, dtype=np.float64)
                vals[ok] = np.asarray(data[key], dtype=np.float64)[rows]
                out[key] = vals
            return out

    base_path = FLAGSHIP_NEW_OUTPUT
    required = [
        base_path / f"fof_subhalo_tab_{snap:03d}.hdf5",
        base_path / f"snap_{snap:03d}.hdf5",
        split_field_path_from_base(base_path, "PartType0", "IntCoordinates", snap),
        split_field_path_from_base(base_path, "PartType0", "Masses", snap),
        split_field_path_from_base(base_path, "PartType0", "Velocities", snap),
    ]
    if not all(path.exists() for path in required):
        return {}

    meta = read_snapshot_meta_from_base(snap, base_path)
    gids = np.asarray(gids, dtype=np.int64)
    esc_vec = np.asarray(esc_vec, dtype=np.float64)
    out = {
        "gid": gids.copy(),
        "f_out": np.full(gids.size, np.nan, dtype=np.float64),
        "f_fast100": np.full(gids.size, np.nan, dtype=np.float64),
        "vr_p90": np.full(gids.size, np.nan, dtype=np.float64),
        "vr_esc_cone": np.full(gids.size, np.nan, dtype=np.float64),
        "cos_esc_out": np.full(gids.size, np.nan, dtype=np.float64),
        "n_gas_r200": np.full(gids.size, np.nan, dtype=np.float64),
    }

    with h5py.File(base_path / f"fof_subhalo_tab_{snap:03d}.hdf5", "r", rdcc_nbytes=64 * 1024 * 1024) as fof:
        group = fof["Group"]
        for pos, gid in enumerate(gids):
            gid_int = int(gid)
            if gid_int < 0 or gid_int >= int(group["GroupLenType"].shape[0]):
                continue
            gas_offset = int(group["GroupOffsetType"][gid_int, 0])
            gas_len = int(group["GroupLenType"][gid_int, 0])
            if gas_len <= 0:
                continue
            center = (np.asarray(group["GroupPos"][gid_int], dtype=np.float64) % meta["box_code"]) * meta["a"] / meta["h"]
            rvir = float(group["Group_R_Crit200"][gid_int]) * meta["a"] / meta["h"]
            if not np.isfinite(rvir) or rvir <= 0.0:
                continue
            coords = read_split_field_from_base(base_path, snap, "PartType0", "IntCoordinates", gas_offset, gas_len).astype(
                np.float64
            ) * meta["coord_factor"]
            mass = (
                read_split_field_from_base(base_path, snap, "PartType0", "Masses", gas_offset, gas_len).astype(np.float64)
                * meta["mass_unit_msun"]
            )
            vel = read_split_field_from_base(base_path, snap, "PartType0", "Velocities", gas_offset, gas_len).astype(np.float64)
            delta = minimal_image(coords - center[None, :], meta["box_phys_pkpc"])
            radius = np.linalg.norm(delta, axis=1)
            keep = np.isfinite(radius) & (radius > 0.0) & (radius <= rvir) & np.isfinite(mass) & (mass > 0.0)
            if np.count_nonzero(keep) < 8:
                continue
            delta = delta[keep]
            radius = radius[keep]
            mass = mass[keep]
            vel = vel[keep]
            bulk = np.average(vel, weights=mass, axis=0)
            vrel = vel - bulk[None, :]
            rhat = delta / radius[:, None]
            vr = np.sum(vrel * rhat, axis=1)
            total_mass = float(np.sum(mass))
            if total_mass <= 0.0:
                continue
            out["f_out"][pos] = float(np.sum(mass[vr > 0.0]) / total_mass)
            out["f_fast100"][pos] = float(np.sum(mass[vr > 100.0]) / total_mass)
            out["vr_p90"][pos] = weighted_quantile(vr, mass, 0.90)
            out["n_gas_r200"][pos] = float(mass.size)
            esc = esc_vec[pos]
            esc_norm = float(np.linalg.norm(esc))
            if esc_norm > 0.0 and np.all(np.isfinite(esc)):
                ehat = esc / esc_norm
                cosang = rhat @ ehat
                cone = cosang > np.cos(np.deg2rad(30.0))
                if np.any(cone):
                    out["vr_esc_cone"][pos] = float(np.average(vr[cone], weights=mass[cone]))
                mom_vec = np.sum((mass * np.clip(vr, 0.0, None))[:, None] * rhat, axis=0)
                mom_norm = float(np.linalg.norm(mom_vec))
                if mom_norm > 0.0:
                    out["cos_esc_out"][pos] = float(np.dot(ehat, mom_vec / mom_norm))

    KINEMATICS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(base_path / f"snap_{snap:03d}.hdf5", "r") as snap_file:
        z = float(1.0 / snap_file["Header"].attrs["Time"] - 1.0)
    np.savez_compressed(cache, snap=np.asarray(snap, dtype=np.int32), z=np.asarray(z, dtype=np.float64), **out)
    print(f"[cache] {cache}", flush=True)
    return {key: value for key, value in out.items() if key != "gid"}


def plot_gas_kinematics_matched_controls(stats: dict[str, np.ndarray]) -> Path:
    """Matched high/low leaker gas-kinematic diagnostic at fixed Mhalo and Nint."""
    setup_style()
    selected = [92, 97]
    rows = (
        ("f_out", r"$f_{\rm out}(v_r>0)$", (0.34, 0.66)),
        ("f_fast100", r"$f_{\rm out}(v_r>100\,{\rm km\,s}^{-1})$", (-0.01, 0.30)),
        ("vr_p90", r"$v_{r,90}\ [{\rm km\,s}^{-1}]$", (0.0, 310.0)),
        ("vr_esc_cone", r"$\langle v_r\rangle_{\rm esc\,cone}\ [{\rm km\,s}^{-1}]$", (-120.0, 180.0)),
        ("cos_esc_out", r"$\cos\alpha_{\rm esc,out}$", (-0.6, 0.8)),
    )
    colors = {"low": "#2b6cb0", "high": "#c2410c"}
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(7.25, 5.85), sharex=True)
    summary_lines = [
        "# snap z matched_pairs high_fesc_threshold low_fesc_threshold metric high_p16 high_p50 high_p84 low_p16 low_p50 low_p84"
    ]
    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
        log_mhalo = np.asarray(stats[f"{prefix}_log_mhalo"], dtype=float)
        log_ndot = np.log10(np.clip(np.asarray(stats[f"{prefix}_ndot_int"], dtype=float), 1.0e-99, None))
        src_path = GEOMETRY_CACHE_DIR / f"escape_source_geometry_snap{snap:03d}_v1.npz"
        with np.load(src_path, allow_pickle=False) as src_data:
            src_gid = np.asarray(src_data["gid"], dtype=np.int64)
            order = np.argsort(src_gid)
            sorted_gid = src_gid[order]
            loc = np.searchsorted(sorted_gid, gids)
            ok = (loc < sorted_gid.size)
            ok[ok] &= sorted_gid[loc[ok]] == gids[ok]
            esc_vec = np.full((gids.size, 3), np.nan, dtype=np.float64)
            esc_vec[ok] = np.asarray(src_data["esc_dipole_vec"], dtype=np.float64)[order[loc[ok]]]
        prevalid = np.isfinite(fesc) & np.isfinite(log_mhalo) & np.isfinite(log_ndot) & np.all(np.isfinite(esc_vec), axis=1)
        hi_idx0, lo_idx0, hi_thr, lo_thr = matched_high_low_indices(log_mhalo, log_ndot, fesc, prevalid)
        req_idx = np.unique(np.concatenate((hi_idx0, lo_idx0)))
        kin_req = read_gas_kinematics_for_gids(snap, gids[req_idx], esc_vec[req_idx])
        metric_arrays = {key: np.full(gids.size, np.nan, dtype=np.float64) for key, _, _ in rows}
        if kin_req:
            for key in metric_arrays:
                metric_arrays[key][req_idx] = kin_req[key]
        valid = prevalid.copy()
        for arr in metric_arrays.values():
            valid &= np.isfinite(arr)
        if np.any(valid):
            hi_idx, lo_idx, hi_thr, lo_thr = matched_high_low_indices(log_mhalo, log_ndot, fesc, valid)
        else:
            hi_idx = lo_idx = np.empty(0, dtype=np.int64)

        for row, (key, ylabel, ylim) in enumerate(rows):
            ax = axes[row, col]
            vals = metric_arrays[key]
            if hi_idx.size:
                for xpos, idx, color in ((0.85, lo_idx, colors["low"]), (1.15, hi_idx, colors["high"])):
                    data_vals = vals[idx]
                    q16, q50, q84 = np.nanpercentile(data_vals, [16, 50, 84])
                    ax.vlines(xpos, q16, q84, color=color, lw=1.25)
                    ax.plot(xpos, q50, marker="o", ms=3.3, color=color)
                summary_lines.append(
                    f"{snap:03d} {z:.6f} {hi_idx.size} {hi_thr:.8e} {lo_thr:.8e} {key} "
                    f"{np.nanpercentile(vals[hi_idx],16):.8e} {np.nanmedian(vals[hi_idx]):.8e} {np.nanpercentile(vals[hi_idx],84):.8e} "
                    f"{np.nanpercentile(vals[lo_idx],16):.8e} {np.nanmedian(vals[lo_idx]):.8e} {np.nanpercentile(vals[lo_idx],84):.8e}"
                )
            ax.axhline(0.0, color="0.55", lw=0.55, ls=":", zorder=-2)
            ax.set_xlim(0.55, 1.45)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0.85, 1.15]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                title = rf"$z={z:.1f}$"
                title += "\n" + (rf"$N_{{\rm pair}}={hi_idx.size}$" if hi_idx.size else "no matched bins")
                ax.set_title(title, fontsize=8.0)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xticklabels(["low", "high"])
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], marker="o", color=colors["low"], lw=1.2, label="low $f_{\\rm esc}$"),
            Line2D([0], [0], marker="o", color=colors["high"], lw=1.2, label="high $f_{\\rm esc}$"),
        ],
        loc="upper left",
        fontsize=5.8,
        handlelength=1.4,
    )
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.08, top=0.91, hspace=0.0, wspace=0.0)
    out_summary = OUT_DIR / "fig_massive_leaker_gas_kinematics_matched_controls_summary.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(summary_lines) + "\n")
    shutil.copy2(out_summary, TEXT_FIG_DIR / out_summary.name)
    return save(fig, "fig_massive_leaker_gas_kinematics_matched_controls")


def median_color_grid(
    x: np.ndarray,
    y: np.ndarray,
    color: np.ndarray,
    xedges: np.ndarray,
    yedges: np.ndarray,
    min_count: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    count, _, _ = np.histogram2d(x, y, bins=(xedges, yedges))
    grid = np.full((len(xedges) - 1, len(yedges) - 1), np.nan, dtype=np.float64)
    ix = np.searchsorted(xedges, x, side="right") - 1
    iy = np.searchsorted(yedges, y, side="right") - 1
    ok = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(color)
        & (ix >= 0)
        & (ix < grid.shape[0])
        & (iy >= 0)
        & (iy < grid.shape[1])
    )
    for i in range(grid.shape[0]):
        mask_i = ok & (ix == i)
        if not np.any(mask_i):
            continue
        for j in np.unique(iy[mask_i]):
            mask = mask_i & (iy == j)
            if np.count_nonzero(mask) >= min_count:
                grid[i, int(j)] = np.nanmedian(color[mask])
    return count.T, grid.T


def ridge_percentiles(
    x: np.ndarray,
    y: np.ndarray,
    xedges: np.ndarray,
    min_count: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (xedges[:-1] + xedges[1:])
    p16 = np.full(centers.size, np.nan)
    p50 = np.full(centers.size, np.nan)
    p84 = np.full(centers.size, np.nan)
    ix = np.searchsorted(xedges, x, side="right") - 1
    ok = np.isfinite(x) & np.isfinite(y)
    for i in range(centers.size):
        mask = ok & (ix == i)
        if np.count_nonzero(mask) >= min_count:
            p16[i], p50[i], p84[i] = np.nanpercentile(y[mask], [16, 50, 84])
    return centers, p16, p50, p84


def plot_timing_channel_phase_space(stats: dict[str, np.ndarray]) -> Path:
    """Aaron-style phase-space view of source timing and channel geometry."""
    setup_style()
    selected = [80, 92, 97]
    rows = (
        (
            "age_neff",
            r"$\langle t_\star\rangle_{\dot N}\ [{\rm Myr}]$",
            r"$\log_{10}N_{\rm src}^{\rm eff}$",
            np.linspace(2.6, 6.8, 44),
            np.linspace(1.05, 2.45, 42),
        ),
        (
            "age_offset",
            r"$\langle t_\star\rangle_{\dot N}\ [{\rm Myr}]$",
            r"$r_{\rm src}/R_{200}$",
            np.linspace(2.6, 6.8, 44),
            np.linspace(0.0, 0.085, 42),
        ),
        (
            "delay_a50",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$A_{50}$",
            np.linspace(0.18, 0.44, 44),
            np.linspace(0.36, 0.50, 42),
        ),
        (
            "delay_hi",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$f_{\rm HI,abs}$",
            np.linspace(0.18, 0.44, 44),
            np.linspace(0.0, 0.18, 42),
        ),
    )
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(7.0, 6.05), sharex=False, sharey=False)
    f_norm = Normalize(vmin=0.11, vmax=0.18)
    cmap = "inferno"

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=np.float64)
        a50 = np.asarray(stats[f"{prefix}_a50_dtm"], dtype=np.float64)
        ages = read_source_age_for_map_gids(snap, gids)
        src = read_source_geometry_for_map_gids(snap, gids)
        gas = read_gas_opacity_for_map_gids(snap, gids, stats)

        age = ages["age_ndot_myr"]
        f_delay = ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"]
        data = {
            "age_neff": (age, np.log10(np.clip(src["neff_src"], 1.0e-99, None))),
            "age_offset": (age, src["r_src_r200"]),
            "delay_a50": (f_delay, a50),
            "delay_hi": (f_delay, gas["f_hi"]),
        }

        for row, (key, xlabel, ylabel, xedges, yedges) in enumerate(rows):
            ax = axes[row, col]
            x, y = data[key]
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(fesc)
            count, grid = median_color_grid(x[valid], y[valid], fesc[valid], xedges, yedges, min_count=8)
            xc = 0.5 * (xedges[:-1] + xedges[1:])
            yc = 0.5 * (yedges[:-1] + yedges[1:])
            X, Y = np.meshgrid(xc, yc)
            im = ax.pcolormesh(X, Y, grid, shading="auto", cmap=cmap, norm=f_norm, rasterized=True)
            if np.nanmax(count) > 0:
                levels = [8, 20, 50, 120, 300, 700]
                levels = [lev for lev in levels if lev < np.nanmax(count)]
                if levels:
                    ax.contour(X, Y, count, levels=levels, colors="0.18", linewidths=0.45, alpha=0.55)
            centers, p16, p50, p84 = ridge_percentiles(x[valid], y[valid], xedges, min_count=18)
            ok = np.isfinite(p50)
            if np.count_nonzero(ok) >= 2:
                ax.plot(centers[ok], p50[ok], color="white", lw=2.25, alpha=0.95, zorder=5)
                ax.plot(centers[ok], p50[ok], color="black", lw=1.15, alpha=0.95, zorder=6)
                ax.plot(centers[ok], p16[ok], color="black", lw=0.85, ls="--", alpha=0.9, zorder=6)
                ax.plot(centers[ok], p84[ok], color="black", lw=0.85, ls="--", alpha=0.9, zorder=6)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_xlim(xedges[0], xedges[-1])
            ax.set_ylim(yedges[0], yedges[-1])
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1 or rows[row + 1][1] != xlabel:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.15, label="Median"),
            Line2D([0], [0], color="black", lw=0.85, ls="--", label="16-84%"),
        ],
        loc="upper right",
        fontsize=5.8,
        handlelength=1.5,
    )
    fig.subplots_adjust(left=0.115, right=0.905, bottom=0.085, top=0.93, hspace=0.0, wspace=0.0)
    pos0 = axes[0, -1].get_position()
    pos1 = axes[-1, -1].get_position()
    cax = fig.add_axes([pos0.x1, pos1.y0, 0.012, pos0.y1 - pos1.y0])
    cbar = fig.colorbar(ScalarMappable(norm=f_norm, cmap=cmap), cax=cax)
    cbar.set_label(r"$f_{\rm esc}$", labelpad=2)
    cbar.set_ticks([0.12, 0.14, 0.16, 0.18])
    cbar.ax.tick_params(labelsize=6.5, pad=1)
    return save(fig, "fig_massive_leaker_timing_channel_phase_space")


def plot_kinematics_phase_space(stats: dict[str, np.ndarray]) -> Path:
    """Aaron-style kinematic phase-space for the matched-control gas sample."""
    setup_style()
    selected = [92, 97]
    rows = (
        (
            "f_fast100",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$f_{\rm out}(v_r>100\,{\rm km\,s}^{-1})$",
            np.linspace(0.18, 0.44, 38),
            np.linspace(0.04, 0.28, 34),
        ),
        (
            "vr_p90",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$v_{r,90}\ [{\rm km\,s}^{-1}]$",
            np.linspace(0.18, 0.44, 38),
            np.linspace(60.0, 360.0, 34),
        ),
        (
            "vr_esc_cone",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$\langle v_r\rangle_{\rm esc\,cone}\ [{\rm km\,s}^{-1}]$",
            np.linspace(0.18, 0.44, 38),
            np.linspace(-460.0, 80.0, 34),
        ),
        (
            "cos_esc_out",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$\cos\alpha_{\rm esc,out}$",
            np.linspace(0.18, 0.44, 38),
            np.linspace(-1.0, 1.0, 34),
        ),
    )
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(5.35, 5.85), sharex=True)
    f_norm = Normalize(vmin=0.11, vmax=0.18)
    cmap = "inferno"
    rng = np.random.default_rng(20260718)

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=np.float64)
        ages = read_source_age_for_map_gids(snap, gids)
        f_delay = ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"]

        src_path = GEOMETRY_CACHE_DIR / f"escape_source_geometry_snap{snap:03d}_v1.npz"
        with np.load(src_path, allow_pickle=False) as src_data:
            src_gid = np.asarray(src_data["gid"], dtype=np.int64)
            order = np.argsort(src_gid)
            sorted_gid = src_gid[order]
            loc = np.searchsorted(sorted_gid, gids)
            ok = loc < sorted_gid.size
            ok[ok] &= sorted_gid[loc[ok]] == gids[ok]
            esc_vec = np.full((gids.size, 3), np.nan, dtype=np.float64)
            esc_vec[ok] = np.asarray(src_data["esc_dipole_vec"], dtype=np.float64)[order[loc[ok]]]
        finite_base = np.isfinite(fesc) & np.isfinite(f_delay) & np.all(np.isfinite(esc_vec), axis=1)
        idx_all = np.flatnonzero(finite_base)
        if idx_all.size > 2800:
            q25, q75 = np.nanpercentile(fesc[idx_all], [25, 75])
            low_pool = idx_all[fesc[idx_all] <= q25]
            high_pool = idx_all[fesc[idx_all] >= q75]
            mid_pool = idx_all[(fesc[idx_all] > q25) & (fesc[idx_all] < q75)]
            parts = [
                rng.choice(low_pool, min(700, low_pool.size), replace=False),
                rng.choice(high_pool, min(900, high_pool.size), replace=False),
                rng.choice(mid_pool, min(1200, mid_pool.size), replace=False),
            ]
            sample_idx = np.unique(np.concatenate(parts))
        else:
            sample_idx = idx_all
        kin = read_gas_kinematics_for_gids(
            snap,
            gids[sample_idx],
            esc_vec[sample_idx],
            sample_label=f"phase_sample{sample_idx.size}",
        )

        for row, (key, xlabel, ylabel, xedges, yedges) in enumerate(rows):
            ax = axes[row, col]
            y = kin.get(key, np.full(sample_idx.size, np.nan))
            fesc_s = fesc[sample_idx]
            fdelay_s = f_delay[sample_idx]
            valid = np.isfinite(fdelay_s) & np.isfinite(y) & np.isfinite(fesc_s)
            count, grid = median_color_grid(fdelay_s[valid], y[valid], fesc_s[valid], xedges, yedges, min_count=4)
            xc = 0.5 * (xedges[:-1] + xedges[1:])
            yc = 0.5 * (yedges[:-1] + yedges[1:])
            X, Y = np.meshgrid(xc, yc)
            ax.pcolormesh(X, Y, grid, shading="auto", cmap=cmap, norm=f_norm, rasterized=True)
            if np.nanmax(count) > 0:
                levels = [5, 10, 20, 45, 90]
                levels = [lev for lev in levels if lev < np.nanmax(count)]
                if levels:
                    ax.contour(X, Y, count, levels=levels, colors="0.15", linewidths=0.50, alpha=0.58)
            centers, p16, p50, p84 = ridge_percentiles(fdelay_s[valid], y[valid], xedges, min_count=8)
            ok_r = np.isfinite(p50)
            if np.count_nonzero(ok_r) >= 2:
                ax.plot(centers[ok_r], p50[ok_r], color="white", lw=2.2, alpha=0.95, zorder=5)
                ax.plot(centers[ok_r], p50[ok_r], color="black", lw=1.12, alpha=0.95, zorder=6)
                ax.plot(centers[ok_r], p16[ok_r], color="black", lw=0.82, ls="--", alpha=0.9, zorder=6)
                ax.plot(centers[ok_r], p84[ok_r], color="black", lw=0.82, ls="--", alpha=0.9, zorder=6)
            if row in (2, 3):
                ax.axhline(0.0, color="0.55", lw=0.6, ls=":", zorder=4)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_xlim(xedges[0], xedges[-1])
            ax.set_ylim(yedges[0], yedges[-1])
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.12, label="Median"),
            Line2D([0], [0], color="black", lw=0.82, ls="--", label="16-84%"),
        ],
        loc="upper right",
        fontsize=5.8,
        handlelength=1.5,
    )
    fig.subplots_adjust(left=0.155, right=0.895, bottom=0.095, top=0.93, hspace=0.0, wspace=0.0)
    pos0 = axes[0, -1].get_position()
    pos1 = axes[-1, -1].get_position()
    cax = fig.add_axes([pos0.x1, pos1.y0, 0.014, pos0.y1 - pos1.y0])
    cbar = fig.colorbar(ScalarMappable(norm=f_norm, cmap=cmap), cax=cax)
    cbar.set_label(r"$f_{\rm esc}$", labelpad=2)
    cbar.set_ticks([0.12, 0.14, 0.16, 0.18])
    cbar.ax.tick_params(labelsize=6.5, pad=1)
    return save(fig, "fig_massive_leaker_kinematics_phase_space")


def matched_bin_arrow_table(
    log_mhalo: np.ndarray,
    log_ndot: np.ndarray,
    fesc: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    bin_width: float = 0.15,
    min_per_bin: int = 4,
) -> dict[str, np.ndarray]:
    valid = np.isfinite(log_mhalo) & np.isfinite(log_ndot) & np.isfinite(fesc) & np.isfinite(x) & np.isfinite(y)
    if not np.any(valid):
        return {key: np.empty(0, dtype=np.float64) for key in ("x0", "y0", "x1", "y1", "fhi", "flo", "n")}
    hi_thr = float(np.nanpercentile(fesc[valid], 75.0))
    lo_thr = float(np.nanpercentile(fesc[valid], 25.0))
    hi = valid & (fesc >= hi_thr)
    lo = valid & (fesc <= lo_thr)
    m_edges = np.arange(
        np.floor(np.nanmin(log_mhalo[valid]) / bin_width) * bin_width,
        np.ceil(np.nanmax(log_mhalo[valid]) / bin_width) * bin_width + bin_width * 1.01,
        bin_width,
    )
    n_edges = np.arange(
        np.floor(np.nanmin(log_ndot[valid]) / bin_width) * bin_width,
        np.ceil(np.nanmax(log_ndot[valid]) / bin_width) * bin_width + bin_width * 1.01,
        bin_width,
    )
    im = np.searchsorted(m_edges, log_mhalo, side="right") - 1
    inn = np.searchsorted(n_edges, log_ndot, side="right") - 1
    rows: dict[str, list[float]] = {key: [] for key in ("x0", "y0", "x1", "y1", "fhi", "flo", "n")}
    for i in range(len(m_edges) - 1):
        for j in range(len(n_edges) - 1):
            lo_mask = lo & (im == i) & (inn == j)
            hi_mask = hi & (im == i) & (inn == j)
            n_pair = min(np.count_nonzero(lo_mask), np.count_nonzero(hi_mask))
            if n_pair < min_per_bin:
                continue
            rows["x0"].append(float(np.nanmedian(x[lo_mask])))
            rows["y0"].append(float(np.nanmedian(y[lo_mask])))
            rows["x1"].append(float(np.nanmedian(x[hi_mask])))
            rows["y1"].append(float(np.nanmedian(y[hi_mask])))
            rows["flo"].append(float(np.nanmedian(fesc[lo_mask])))
            rows["fhi"].append(float(np.nanmedian(fesc[hi_mask])))
            rows["n"].append(float(n_pair))
    return {key: np.asarray(value, dtype=np.float64) for key, value in rows.items()}


def draw_density_background(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    bins: int = 42,
) -> None:
    valid = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 10:
        return
    count, xedges, yedges = np.histogram2d(x[valid], y[valid], bins=(bins, bins), range=(xlim, ylim))
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    X, Y = np.meshgrid(xc, yc)
    masked = np.ma.masked_where(count.T <= 0, count.T)
    ax.pcolormesh(X, Y, masked, shading="auto", cmap="Greys", norm=LogNorm(vmin=1, vmax=max(2, np.nanmax(count))), alpha=0.20, rasterized=True)
    levels = [5, 15, 40, 100, 250]
    levels = [lev for lev in levels if lev < np.nanmax(count)]
    if levels:
        ax.contour(X, Y, count.T, levels=levels, colors="0.35", linewidths=0.40, alpha=0.45)


def plot_matched_mechanism_arrows(stats: dict[str, np.ndarray]) -> Path:
    """Matched-bin arrows from low to high fesc at fixed Mhalo and Nint."""
    setup_style()
    selected = [80, 92, 97]
    rows = (
        (
            "log_neff",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$\log_{10}N_{\rm src}^{\rm eff}$",
            (0.20, 0.42),
            (1.25, 2.25),
        ),
        (
            "offset",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$r_{\rm src}/R_{200}$",
            (0.20, 0.42),
            (0.0, 0.065),
        ),
        (
            "a50",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$A_{50}$",
            (0.20, 0.42),
            (0.42, 0.49),
        ),
        (
            "fhi",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$f_{\rm HI,abs}$",
            (0.20, 0.42),
            (0.0, 0.10),
        ),
    )
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(7.0, 6.0), sharex=True)
    cmap = "inferno"
    norm = Normalize(vmin=0.14, vmax=0.18)
    summary_lines = [
        "# snap z panel n_arrows median_dx median_dy median_fesc_low median_fesc_high"
    ]

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=np.float64)
        log_mhalo = np.asarray(stats[f"{prefix}_log_mhalo"], dtype=np.float64)
        log_ndot = np.log10(np.clip(np.asarray(stats[f"{prefix}_ndot_int"], dtype=np.float64), 1.0e-99, None))
        a50 = np.asarray(stats[f"{prefix}_a50_dtm"], dtype=np.float64)
        ages = read_source_age_for_map_gids(snap, gids)
        src = read_source_geometry_for_map_gids(snap, gids)
        gas = read_gas_opacity_for_map_gids(snap, gids, stats)
        x = ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"]
        y_data = {
            "log_neff": np.log10(np.clip(src["neff_src"], 1.0e-99, None)),
            "offset": src["r_src_r200"],
            "a50": a50,
            "fhi": gas["f_hi"],
        }
        for row, (key, xlabel, ylabel, xlim, ylim) in enumerate(rows):
            ax = axes[row, col]
            y = y_data[key]
            draw_density_background(ax, x, y, xlim, ylim, bins=40)
            arrows = matched_bin_arrow_table(log_mhalo, log_ndot, fesc, x, y, min_per_bin=4)
            if arrows["x0"].size:
                # Draw low->high arrows.  White underlay keeps directions readable
                # over the grayscale density field.
                order = np.argsort(arrows["fhi"])
                for idx in order:
                    dx = arrows["x1"][idx] - arrows["x0"][idx]
                    dy = arrows["y1"][idx] - arrows["y0"][idx]
                    if not np.isfinite(dx + dy):
                        continue
                    ax.annotate(
                        "",
                        xy=(arrows["x1"][idx], arrows["y1"][idx]),
                        xytext=(arrows["x0"][idx], arrows["y0"][idx]),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.65, mutation_scale=7.0, shrinkA=0, shrinkB=0),
                        zorder=5,
                    )
                    ax.annotate(
                        "",
                        xy=(arrows["x1"][idx], arrows["y1"][idx]),
                        xytext=(arrows["x0"][idx], arrows["y0"][idx]),
                        arrowprops=dict(
                            arrowstyle="-|>",
                            color=plt.get_cmap(cmap)(norm(arrows["fhi"][idx])),
                            lw=0.95,
                            mutation_scale=6.0,
                            shrinkA=0,
                            shrinkB=0,
                        ),
                        zorder=6,
                    )
                summary_lines.append(
                    f"{snap:03d} {z:.6f} {key} {arrows['x0'].size} "
                    f"{np.nanmedian(arrows['x1'] - arrows['x0']):.8e} {np.nanmedian(arrows['y1'] - arrows['y0']):.8e} "
                    f"{np.nanmedian(arrows['flo']):.8e} {np.nanmedian(arrows['fhi']):.8e}"
                )
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].text(0.04, 0.90, "low $f_{\\rm esc}$ $\\rightarrow$ high $f_{\\rm esc}$", transform=axes[0, 0].transAxes, fontsize=6.3)
    fig.subplots_adjust(left=0.115, right=0.905, bottom=0.085, top=0.93, hspace=0.0, wspace=0.0)
    pos0 = axes[0, -1].get_position()
    pos1 = axes[-1, -1].get_position()
    cax = fig.add_axes([pos0.x1, pos1.y0, 0.012, pos0.y1 - pos1.y0])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cbar.set_label(r"high-group $f_{\rm esc}$", labelpad=2)
    cbar.set_ticks([0.14, 0.15, 0.16, 0.17, 0.18])
    cbar.ax.tick_params(labelsize=6.5, pad=1)

    out_summary = OUT_DIR / "fig_massive_leaker_matched_mechanism_arrows_summary.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(summary_lines) + "\n")
    shutil.copy2(out_summary, TEXT_FIG_DIR / out_summary.name)
    return save(fig, "fig_massive_leaker_matched_mechanism_arrows")


def local_quartile_selection_grid(
    log_mhalo: np.ndarray,
    log_ndot: np.ndarray,
    fesc: np.ndarray,
    *,
    bin_width: float = 0.15,
    min_count: int = 16,
) -> dict[str, np.ndarray]:
    valid = np.isfinite(log_mhalo) & np.isfinite(log_ndot) & np.isfinite(fesc)
    m_edges = np.arange(
        np.floor(np.nanmin(log_mhalo[valid]) / bin_width) * bin_width,
        np.ceil(np.nanmax(log_mhalo[valid]) / bin_width) * bin_width + bin_width * 1.01,
        bin_width,
    )
    n_edges = np.arange(
        np.floor(np.nanmin(log_ndot[valid]) / bin_width) * bin_width,
        np.ceil(np.nanmax(log_ndot[valid]) / bin_width) * bin_width + bin_width * 1.01,
        bin_width,
    )
    count = np.zeros((len(m_edges) - 1, len(n_edges) - 1), dtype=np.float64)
    q25 = np.full_like(count, np.nan)
    q50 = np.full_like(count, np.nan)
    q75 = np.full_like(count, np.nan)
    matched = np.zeros_like(count)
    ix = np.searchsorted(m_edges, log_mhalo, side="right") - 1
    iy = np.searchsorted(n_edges, log_ndot, side="right") - 1
    for i in range(count.shape[0]):
        for j in range(count.shape[1]):
            mask = valid & (ix == i) & (iy == j)
            n = np.count_nonzero(mask)
            count[i, j] = n
            if n >= min_count:
                q25[i, j], q50[i, j], q75[i, j] = np.nanpercentile(fesc[mask], [25, 50, 75])
                matched[i, j] = 1.0
    return {"m_edges": m_edges, "n_edges": n_edges, "count": count, "q25": q25, "q50": q50, "q75": q75, "matched": matched}


def plot_matched_selection_definition(stats: dict[str, np.ndarray]) -> Path:
    """Show how high/low escape samples are defined in matched bins."""
    setup_style()
    selected = [80, 92, 97]
    rows = (
        ("count", r"$N_{\rm halo}$", LogNorm(vmin=4, vmax=800), "Greys"),
        ("q25", r"local $f_{\rm esc,25}$", Normalize(vmin=0.10, vmax=0.17), "inferno"),
        ("q75", r"local $f_{\rm esc,75}$", Normalize(vmin=0.12, vmax=0.18), "inferno"),
        ("span", r"$f_{\rm esc,75}-f_{\rm esc,25}$", Normalize(vmin=0.0, vmax=0.055), "magma"),
    )
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(7.0, 5.95), sharex=True, sharey=True)
    mappable_by_row = []
    summary_lines = ["# snap z n_valid_bins n_halos_in_valid_bins median_q25 median_q50 median_q75 median_span"]

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        grid = local_quartile_selection_grid(
            np.asarray(stats[f"{prefix}_log_mhalo"], dtype=np.float64),
            np.log10(np.clip(np.asarray(stats[f"{prefix}_ndot_int"], dtype=np.float64), 1.0e-99, None)),
            np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=np.float64),
            min_count=16,
        )
        m_edges = grid["m_edges"]
        n_edges = grid["n_edges"]
        X, Y = np.meshgrid(m_edges, n_edges)
        panels = {
            "count": np.ma.masked_where(grid["count"].T <= 0, grid["count"].T),
            "q25": np.ma.masked_invalid(grid["q25"].T),
            "q75": np.ma.masked_invalid(grid["q75"].T),
            "span": np.ma.masked_invalid((grid["q75"] - grid["q25"]).T),
        }
        valid_bins = np.isfinite(grid["q25"])
        summary_lines.append(
            f"{snap:03d} {z:.6f} {np.count_nonzero(valid_bins)} {np.nansum(grid['count'][valid_bins]):.0f} "
            f"{np.nanmedian(grid['q25']):.8e} {np.nanmedian(grid['q50']):.8e} {np.nanmedian(grid['q75']):.8e} "
            f"{np.nanmedian(grid['q75'] - grid['q25']):.8e}"
        )
        for row, (key, label, norm, cmap) in enumerate(rows):
            ax = axes[row, col]
            im = ax.pcolormesh(X, Y, panels[key], shading="auto", cmap=cmap, norm=norm, rasterized=True)
            if col == 0:
                mappable_by_row.append(im)
            # Outline bins eligible for the high/low split.
            ax.contour(
                0.5 * (m_edges[:-1] + m_edges[1:]),
                0.5 * (n_edges[:-1] + n_edges[1:]),
                grid["matched"].T,
                levels=[0.5],
                colors="tab:cyan",
                linewidths=0.65,
                alpha=0.9,
            )
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(r"$\log_{10}\dot{N}_{\rm int}\ [{\rm s}^{-1}]$")
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xlabel(r"$\log_{10}M_{\rm halo}\ [M_\odot]$")
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].text(0.03, 0.89, "cyan: bins used for local quartiles", transform=axes[0, 0].transAxes, fontsize=6.2)
    fig.subplots_adjust(left=0.115, right=0.875, bottom=0.085, top=0.93, hspace=0.0, wspace=0.0)
    for row, (_key, label, _norm, _cmap) in enumerate(rows):
        pos = axes[row, -1].get_position()
        cax = fig.add_axes([pos.x1, pos.y0, 0.012, pos.height])
        cbar = fig.colorbar(mappable_by_row[row], cax=cax)
        cbar.set_label(label, labelpad=2)
        cbar.ax.tick_params(labelsize=6.4, pad=1)

    out_summary = OUT_DIR / "fig_massive_leaker_matched_selection_definition_summary.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(summary_lines) + "\n")
    shutil.copy2(out_summary, TEXT_FIG_DIR / out_summary.name)
    return save(fig, "fig_massive_leaker_matched_selection_definition")


def plot_mechanism_phase_space_direct(
    stats: dict[str, np.ndarray],
    selected: list[int] | None = None,
    stem: str = "fig_massive_leaker_mechanism_phase_space",
) -> Path:
    """Direct mechanism phase-space: colour is fesc, contours are number density."""
    setup_style()
    selected = [80, 92, 97] if selected is None else selected
    rows = (
        (
            "delay_neff",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$\log_{10}N_{\rm src}^{\rm eff}$",
            np.linspace(0.18, 0.44, 46),
            np.linspace(1.25, 2.25, 44),
        ),
        (
            "delay_offset",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$r_{\rm src}/R_{200}$",
            np.linspace(0.18, 0.44, 46),
            np.linspace(0.0, 0.070, 44),
        ),
        (
            "a50_hi",
            r"$A_{50}$",
            r"$f_{\rm HI,abs}$",
            np.linspace(0.40, 0.50, 46),
            np.linspace(0.0, 0.105, 44),
        ),
    )
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(7.0, 4.85), sharex=False, sharey=False)
    cmap = "inferno"
    norm = Normalize(vmin=0.10, vmax=0.18)

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=np.float64)
        a50 = np.asarray(stats[f"{prefix}_a50_dtm"], dtype=np.float64)
        plot_idx = np.arange(gids.size, dtype=np.int64)
        sample_label = "full"
        gids_plot = gids[plot_idx]
        fesc = fesc[plot_idx]
        a50 = a50[plot_idx]
        ages = read_source_age_for_map_gids(snap, gids_plot, sample_label=sample_label)
        src = read_source_geometry_for_map_gids(snap, gids_plot)
        gas = read_gas_opacity_for_map_gids(snap, gids_plot, stats)
        f_delay = ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"]
        data = {
            "delay_neff": (f_delay, np.log10(np.clip(src["neff_src"], 1.0e-99, None))),
            "delay_offset": (f_delay, src["r_src_r200"]),
            "a50_hi": (a50, gas["f_hi"]),
        }
        for row, (key, xlabel, ylabel, xedges, yedges) in enumerate(rows):
            ax = axes[row, col]
            x, y = data[key]
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(fesc)
            count, grid = median_color_grid(x[valid], y[valid], fesc[valid], xedges, yedges, min_count=8)
            xc = 0.5 * (xedges[:-1] + xedges[1:])
            yc = 0.5 * (yedges[:-1] + yedges[1:])
            X, Y = np.meshgrid(xc, yc)
            im = ax.pcolormesh(X, Y, grid, shading="auto", cmap=cmap, norm=norm, rasterized=True)
            if np.nanmax(count) > 0:
                levels = [8, 20, 50, 120, 300, 700]
                levels = [lev for lev in levels if lev < np.nanmax(count)]
                if levels:
                    ax.contour(X, Y, count, levels=levels, colors="0.25", linewidths=0.48, alpha=0.58)
            centers, p16, p50, p84 = ridge_percentiles(x[valid], y[valid], xedges, min_count=16)
            ok = np.isfinite(p50)
            if np.count_nonzero(ok) >= 2:
                ax.plot(centers[ok], p50[ok], color="white", lw=2.2, alpha=0.95, zorder=5)
                ax.plot(centers[ok], p50[ok], color="black", lw=1.12, alpha=0.95, zorder=6)
                ax.plot(centers[ok], p16[ok], color="black", lw=0.78, ls="--", alpha=0.88, zorder=6)
                ax.plot(centers[ok], p84[ok], color="black", lw=0.78, ls="--", alpha=0.88, zorder=6)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_xlim(xedges[0], xedges[-1])
            ax.set_ylim(yedges[0], yedges[-1])
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            ax.set_xlabel(xlabel)
            if row < len(rows) - 1 and rows[row + 1][1] == xlabel:
                ax.tick_params(labelbottom=False)
                ax.set_xlabel("")

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.12, label="Median"),
            Line2D([0], [0], color="black", lw=0.78, ls="--", label="16-84%"),
        ],
        loc="upper right",
        fontsize=5.8,
        handlelength=1.5,
    )
    fig.subplots_adjust(left=0.115, right=0.905, bottom=0.105, top=0.925, hspace=0.0, wspace=0.0)
    pos0 = axes[0, -1].get_position()
    pos1 = axes[-1, -1].get_position()
    cax = fig.add_axes([pos0.x1, pos1.y0, 0.012, pos0.y1 - pos1.y0])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cbar.set_label(r"$f_{\rm esc}$", labelpad=2)
    cbar.set_ticks([0.10, 0.12, 0.14, 0.16, 0.18])
    cbar.ax.tick_params(labelsize=6.5, pad=1)
    return save(fig, stem)


def plot_timing_opacity_escape_chain(stats: dict[str, np.ndarray]) -> Path:
    """Test whether source timing connects to low HI absorption and broad openings."""
    setup_style()
    selected = [92, 97, 116]
    rows = (
        (
            "timing_hi_fesc",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$f_{\rm HI,abs}$",
            r"$f_{\rm esc}$",
            "inferno",
            Normalize(vmin=0.10, vmax=0.18),
            np.linspace(0.18, 0.44, 46),
            np.linspace(0.0, 0.105, 44),
        ),
        (
            "timing_hi_a50",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$f_{\rm HI,abs}$",
            r"$A_{50}$",
            "viridis",
            Normalize(vmin=0.42, vmax=0.49),
            np.linspace(0.18, 0.44, 46),
            np.linspace(0.0, 0.105, 44),
        ),
        (
            "timing_a50_fesc",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$A_{50}$",
            r"$f_{\rm esc}$",
            "inferno",
            Normalize(vmin=0.10, vmax=0.18),
            np.linspace(0.18, 0.44, 46),
            np.linspace(0.40, 0.50, 44),
        ),
        (
            "timing_neff_fesc",
            r"$f_{\dot N}(3<t_\star<10\,{\rm Myr})$",
            r"$\log_{10}N_{\rm src}^{\rm eff}$",
            r"$f_{\rm esc}$",
            "inferno",
            Normalize(vmin=0.10, vmax=0.18),
            np.linspace(0.18, 0.44, 46),
            np.linspace(1.25, 2.25, 44),
        ),
    )
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(7.0, 6.15), sharex=True)
    row_mappables = []

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=np.float64)
        a50 = np.asarray(stats[f"{prefix}_a50_dtm"], dtype=np.float64)
        ages = read_source_age_for_map_gids(snap, gids)
        src = read_source_geometry_for_map_gids(snap, gids)
        gas = read_gas_opacity_for_map_gids(snap, gids, stats)
        f_delay = ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"]
        values = {
            "timing_hi_fesc": (f_delay, gas["f_hi"], fesc),
            "timing_hi_a50": (f_delay, gas["f_hi"], a50),
            "timing_a50_fesc": (f_delay, a50, fesc),
            "timing_neff_fesc": (f_delay, np.log10(np.clip(src["neff_src"], 1.0e-99, None)), fesc),
        }
        for row, (key, xlabel, ylabel, cbar_label, cmap, norm, xedges, yedges) in enumerate(rows):
            ax = axes[row, col]
            x, y, color_value = values[key]
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(color_value)
            count, grid = median_color_grid(x[valid], y[valid], color_value[valid], xedges, yedges, min_count=8)
            xc = 0.5 * (xedges[:-1] + xedges[1:])
            yc = 0.5 * (yedges[:-1] + yedges[1:])
            X, Y = np.meshgrid(xc, yc)
            im = ax.pcolormesh(X, Y, grid, shading="auto", cmap=cmap, norm=norm, rasterized=True)
            if col == 0:
                row_mappables.append(im)
            if np.nanmax(count) > 0:
                levels = [8, 20, 50, 120, 300, 700]
                levels = [lev for lev in levels if lev < np.nanmax(count)]
                if levels:
                    ax.contour(X, Y, count, levels=levels, colors="0.25", linewidths=0.48, alpha=0.58)
            centers, p16, p50, p84 = ridge_percentiles(x[valid], y[valid], xedges, min_count=16)
            ok = np.isfinite(p50)
            if np.count_nonzero(ok) >= 2:
                ax.plot(centers[ok], p50[ok], color="white", lw=2.2, alpha=0.95, zorder=5)
                ax.plot(centers[ok], p50[ok], color="black", lw=1.12, alpha=0.95, zorder=6)
                ax.plot(centers[ok], p16[ok], color="black", lw=0.78, ls="--", alpha=0.88, zorder=6)
                ax.plot(centers[ok], p84[ok], color="black", lw=0.78, ls="--", alpha=0.88, zorder=6)
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
            ax.set_xlim(xedges[0], xedges[-1])
            ax.set_ylim(yedges[0], yedges[-1])
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.12, label="Median"),
            Line2D([0], [0], color="black", lw=0.78, ls="--", label="16-84%"),
        ],
        loc="upper right",
        fontsize=5.8,
        handlelength=1.5,
    )
    fig.subplots_adjust(left=0.115, right=0.875, bottom=0.085, top=0.925, hspace=0.0, wspace=0.0)
    for row, (_key, _xlabel, _ylabel, cbar_label, _cmap, _norm, _xedges, _yedges) in enumerate(rows):
        pos = axes[row, -1].get_position()
        cax = fig.add_axes([pos.x1, pos.y0, 0.012, pos.height])
        cbar = fig.colorbar(row_mappables[row], cax=cax)
        cbar.set_label(cbar_label, labelpad=2)
        cbar.ax.tick_params(labelsize=6.4, pad=1)
    return save(fig, "fig_massive_leaker_timing_opacity_escape_chain")


def plot_mechanism_matched_chain(stats: dict[str, np.ndarray]) -> Path:
    """Matched chain from source geometry to opacity and escape morphology."""
    setup_style()
    selected = [57, 80, 97, 121]
    rows = (
        ("log_neff_src", r"$\log_{10}N_{\rm src}^{\rm eff}$", (1.05, 2.45)),
        ("top10_src", r"$f_{\rm src,top10}$", (0.78, 1.01)),
        ("r_src_r200", r"$r_{\rm src}/R_{200}$", (0.0, 0.085)),
        ("f_hi", r"$f_{\rm HI,abs}$", (0.0, 0.18)),
        ("log_dust_ratio", r"$\Delta_{\rm dust}$", (-0.24, 0.03)),
        ("a50", r"$A_{50}$", (0.36, 0.50)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.09)),
    )
    colors = {"low": "#2b6cb0", "high": "#c2410c"}
    fig, axes = plt.subplots(len(rows), len(selected), figsize=(6.85, 7.2), sharex=True)
    summary_lines = [
        "# snap z matched_pairs high_fesc_threshold low_fesc_threshold metric high_p16 high_p50 high_p84 low_p16 low_p50 low_p84"
    ]

    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
        log_mhalo = np.asarray(stats[f"{prefix}_log_mhalo"], dtype=float)
        ndot_int = np.asarray(stats[f"{prefix}_ndot_int"], dtype=float)
        log_ndot = np.log10(np.clip(ndot_int, 1.0e-99, None))
        src = read_source_geometry_for_map_gids(snap, gids)
        gas = read_gas_opacity_for_map_gids(snap, gids, stats)
        metric_arrays = {
            "log_neff_src": np.log10(np.clip(src["neff_src"], 1.0e-99, None)),
            "top10_src": src["top10_src"],
            "r_src_r200": src["r_src_r200"],
            "f_hi": gas["f_hi"],
            "log_dust_ratio": gas["log_dust_ratio"],
            "a50": np.asarray(stats[f"{prefix}_a50_dtm"], dtype=float),
            "dipole": np.asarray(stats[f"{prefix}_dipole_dtm"], dtype=float),
        }
        valid = np.isfinite(fesc) & np.isfinite(log_mhalo) & np.isfinite(log_ndot)
        for arr in metric_arrays.values():
            valid &= np.isfinite(arr)
        hi_idx, lo_idx, hi_thr, lo_thr = matched_high_low_indices(log_mhalo, log_ndot, fesc, valid)
        for row, (key, ylabel, ylim) in enumerate(rows):
            ax = axes[row, col]
            vals = metric_arrays[key]
            if hi_idx.size:
                for xpos, idx, color in ((0.85, lo_idx, colors["low"]), (1.15, hi_idx, colors["high"])):
                    data_vals = vals[idx]
                    q16, q50, q84 = np.nanpercentile(data_vals, [16, 50, 84])
                    ax.vlines(xpos, q16, q84, color=color, lw=1.25)
                    ax.plot(xpos, q50, marker="o", ms=3.4, color=color)
                summary_lines.append(
                    f"{snap:03d} {z:.6f} {hi_idx.size} {hi_thr:.8e} {lo_thr:.8e} {key} "
                    f"{np.nanpercentile(vals[hi_idx],16):.8e} {np.nanmedian(vals[hi_idx]):.8e} {np.nanpercentile(vals[hi_idx],84):.8e} "
                    f"{np.nanpercentile(vals[lo_idx],16):.8e} {np.nanmedian(vals[lo_idx]):.8e} {np.nanpercentile(vals[lo_idx],84):.8e}"
                )
            ax.set_xlim(0.55, 1.45)
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(FixedLocator([0.85, 1.15]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            if row == 0:
                title = rf"$z={z:.1f}$"
                title += "\n" + (rf"$N_{{\rm pair}}={hi_idx.size}$" if hi_idx.size else "no matched bins")
                ax.set_title(title, fontsize=8.0)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row == len(rows) - 1:
                ax.set_xticklabels(["low", "high"])
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], marker="o", color=colors["low"], lw=1.2, label="low $f_{\\rm esc}$"),
            Line2D([0], [0], marker="o", color=colors["high"], lw=1.2, label="high $f_{\\rm esc}$"),
        ],
        loc="upper left",
        fontsize=5.8,
        handlelength=1.4,
    )
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.065, top=0.925, hspace=0.0, wspace=0.0)
    out_summary = OUT_DIR / "fig_massive_leaker_mechanism_matched_chain_summary.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(summary_lines) + "\n")
    shutil.copy2(out_summary, TEXT_FIG_DIR / out_summary.name)
    return save(fig, "fig_massive_leaker_mechanism_matched_chain")


def read_mu_for_gids(snap: int, gids: np.ndarray, model: str = "dtm") -> np.ndarray:
    path = base.catalog_path(snap, model)
    with h5py.File(path, "r") as f:
        if "mu" not in f or "massive_gid" not in f:
            return np.empty((0, 0), dtype=float)
        map_gid = np.asarray(f["massive_gid"][:], dtype=np.int64)
        order = np.argsort(map_gid)
        sorted_gid = map_gid[order]
        loc = np.searchsorted(sorted_gid, gids)
        ok = (loc < sorted_gid.size) & (sorted_gid[loc] == gids)
        rows = order[loc[ok]]
        if rows.size == 0:
            return np.empty((0, int(f["mu"].shape[1])), dtype=float)
        return base.F_ESC_CLOUD * np.asarray(f["mu"][rows], dtype=float)


def read_map_for_gids(snap: int, gids: np.ndarray, model: str = "dtm") -> np.ndarray:
    path = base.catalog_path(snap, model)
    with h5py.File(path, "r") as f:
        if "map" not in f or "massive_gid" not in f:
            return np.empty((0, base.N_PIX_MAP), dtype=float)
        map_gid = np.asarray(f["massive_gid"][:], dtype=np.int64)
        order = np.argsort(map_gid)
        sorted_gid = map_gid[order]
        loc = np.searchsorted(sorted_gid, gids)
        ok = (loc < sorted_gid.size) & (sorted_gid[loc] == gids)
        rows = order[loc[ok]]
        if rows.size == 0:
            return np.empty((0, int(f["map"].shape[1])), dtype=float)
        return base.F_ESC_CLOUD * np.asarray(f["map"][rows], dtype=float)


def fold_mu_rows(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mu.size == 0:
        return np.linspace(0.01, 0.99, 50), np.empty((0, 50), dtype=float)
    if mu.shape[1] != 100:
        x = np.linspace(0.0, 1.0, mu.shape[1])
        mean = np.nanmean(mu, axis=1)
        prof = np.divide(mu, mean[:, None], out=np.full_like(mu, np.nan, dtype=float), where=mean[:, None] > 0)
        return x, prof
    south = mu[:, :50]
    north = mu[:, 99:49:-1]
    folded = 0.5 * (south + north)
    folded = folded[:, ::-1]
    mean = np.nanmean(folded, axis=1)
    prof = np.divide(folded, mean[:, None], out=np.full_like(folded, np.nan, dtype=float), where=mean[:, None] > 0)
    return np.linspace(0.01, 0.99, 50), prof


def dipole_aligned_profiles(maps: np.ndarray, nbins: int = 32) -> tuple[np.ndarray, np.ndarray]:
    if maps.size == 0:
        return np.linspace(-1.0, 1.0, nbins), np.empty((0, nbins), dtype=float)
    edges = np.linspace(-1.0, 1.0, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    profiles = np.full((maps.shape[0], nbins), np.nan, dtype=float)
    pix = base.PIXEL_VECTORS
    for i, row in enumerate(np.clip(maps, 0.0, None)):
        total = np.nansum(row)
        if total <= 0:
            continue
        direction = (row / total) @ pix
        norm = np.linalg.norm(direction)
        if norm <= 0:
            continue
        cosang = pix @ (direction / norm)
        mean = np.nanmean(row)
        if mean <= 0:
            continue
        digit = np.searchsorted(edges, cosang, side="right") - 1
        for j in range(nbins):
            mask = digit == j
            if np.any(mask):
                profiles[i, j] = np.nanmean(row[mask]) / mean
    return centers, profiles


def quadrant_masks(fesc: np.ndarray, nesc: np.ndarray) -> tuple[float, float, dict[str, np.ndarray]]:
    qf = float(np.nanpercentile(fesc[np.isfinite(fesc)], 75.0))
    qn = float(np.nanpercentile(nesc[np.isfinite(nesc)], 75.0))
    finite = np.isfinite(fesc) & np.isfinite(nesc) & (fesc > 0) & (nesc > 0)
    return qf, qn, {
        "broad efficient": finite & (fesc >= qf) & (nesc < qn),
        "dominant bright": finite & (fesc < qf) & (nesc >= qn),
        "bright efficient": finite & (fesc >= qf) & (nesc >= qn),
        "ordinary": finite & (fesc < qf) & (nesc < qn),
    }


def plot_selection_plane_with_mu_profiles(stats: dict[str, np.ndarray]) -> Path:
    """Connect selection-plane quadrants to folded angular profiles."""
    setup_style()
    selected = [57, 80, 97, 121]
    colors = {
        "broad efficient": "#1b9e77",
        "dominant bright": "#d95f02",
        "bright efficient": "#7f1d1d",
        "ordinary": "0.45",
    }
    labels = {
        "broad efficient": r"high $f_{\rm esc}$ only",
        "dominant bright": r"high $\dot{N}_{\rm esc}$ only",
        "bright efficient": "both high",
        "ordinary": "neither high",
    }
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.45), sharex=False)
    rng = np.random.default_rng(20260718)
    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gid = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
        nesc = np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float)
        a50 = np.asarray(stats[f"{prefix}_a50_dtm"], dtype=float)
        qf, qn, masks = quadrant_masks(fesc, nesc)

        ax = axes[0, col]
        finite = np.isfinite(fesc) & np.isfinite(nesc) & (fesc > 0) & (nesc > 0) & np.isfinite(a50)
        order = np.argsort(a50[finite])
        jitter = rng.normal(0.0, 4.0e-4, size=np.count_nonzero(finite))
        ax.scatter(
            np.clip(fesc[finite][order] + jitter[order], 0.0, 0.18),
            nesc[finite][order],
            c=a50[finite][order],
            s=4.0 if np.count_nonzero(finite) > 2500 else 9.0,
            cmap="viridis",
            norm=Normalize(vmin=0.36, vmax=0.49),
            alpha=0.34 if np.count_nonzero(finite) > 2500 else 0.68,
            linewidths=0,
            rasterized=True,
        )
        ax.axvline(qf, color="black", lw=0.8, ls="--")
        ax.axhline(qn, color="black", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_xlim(0.0, 0.18)
        ax.set_ylim(1.0e53, 1.0e55)
        ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(FixedLocator([0.0, 0.06, 0.12, 0.18]))
        ax.xaxis.set_minor_locator(AutoMinorLocator(3))
        ax.yaxis.set_major_locator(FixedLocator([1.0e53, 1.0e54, 1.0e55]))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
        if col == 0:
            ax.set_ylabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)

        axp = axes[1, col]
        for name, mask in masks.items():
            mu = read_mu_for_gids(snap, gid[mask], "dtm")
            xmu, prof = fold_mu_rows(mu)
            if prof.shape[0] == 0:
                continue
            med = np.nanmedian(prof, axis=0)
            q16, q84 = np.nanpercentile(prof, [16, 84], axis=0)
            axp.plot(xmu, med, color=colors[name], lw=1.45, label=labels[name] if col == 0 else None)
            axp.fill_between(xmu, q16, q84, color=colors[name], alpha=0.12, lw=0)
        axp.axhline(1.0, color="0.35", lw=0.7, ls=":")
        axp.set_xlim(0.0, 1.0)
        axp.set_ylim(0.35, 1.95)
        axp.tick_params(which="both", direction="in", top=True, right=True)
        axp.xaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
        axp.xaxis.set_minor_locator(AutoMinorLocator(2))
        if col == 0:
            axp.set_xticklabels(["0.0", "0.5", ""])
        elif col == len(selected) - 1:
            axp.set_xticklabels(["", "0.5", "1.0"])
        else:
            axp.set_xticklabels(["", "0.5", ""])
        axp.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        axp.yaxis.set_minor_locator(AutoMinorLocator(2))
        axp.set_xlabel(r"$|\cos\theta|$")
        if col == 0:
            axp.set_ylabel(r"$f_{\rm esc}(\mu)/\langle f_{\rm esc}\rangle$")
            axp.legend(
                handles=[Line2D([0], [0], color=colors[name], lw=1.45, label=labels[name]) for name in colors],
                loc="upper left",
                fontsize=5.7,
                handlelength=1.5,
            )
        else:
            axp.tick_params(labelleft=False)

    cax = fig.add_axes([0.92, 0.585, 0.016, 0.31])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin=0.36, vmax=0.49), cmap="viridis"), cax=cax)
    cb.set_label(r"$A_{50}$", labelpad=2)
    cb.ax.tick_params(labelsize=6.6, pad=1)
    fig.subplots_adjust(left=0.105, right=0.90, bottom=0.13, top=0.92, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_selection_plane_mu_profiles")


def plot_selection_plane_with_dipole_profiles(stats: dict[str, np.ndarray]) -> Path:
    """Selection quadrants connected to profiles aligned by each halo's escape dipole."""
    setup_style()
    selected = [57, 80, 97, 121]
    colors = {
        "broad efficient": "#1b9e77",
        "dominant bright": "#d95f02",
        "bright efficient": "#7f1d1d",
        "ordinary": "0.45",
    }
    labels = {
        "broad efficient": r"high $f_{\rm esc}$ only",
        "dominant bright": r"high $\dot{N}_{\rm esc}$ only",
        "bright efficient": "both high",
        "ordinary": "neither high",
    }
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.45), sharex=False)
    rng = np.random.default_rng(20260718)
    for col, snap in enumerate(selected):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        gid = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=float)
        nesc = np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=float)
        dip = np.asarray(stats[f"{prefix}_dipole_dtm"], dtype=float)
        qf, qn, masks = quadrant_masks(fesc, nesc)

        ax = axes[0, col]
        finite = np.isfinite(fesc) & np.isfinite(nesc) & (fesc > 0) & (nesc > 0) & np.isfinite(dip)
        order = np.argsort(dip[finite])
        jitter = rng.normal(0.0, 4.0e-4, size=np.count_nonzero(finite))
        ax.scatter(
            np.clip(fesc[finite][order] + jitter[order], 0.0, 0.18),
            nesc[finite][order],
            c=dip[finite][order],
            s=4.0 if np.count_nonzero(finite) > 2500 else 9.0,
            cmap="magma",
            norm=Normalize(vmin=0.0, vmax=0.085),
            alpha=0.34 if np.count_nonzero(finite) > 2500 else 0.68,
            linewidths=0,
            rasterized=True,
        )
        ax.axvline(qf, color="black", lw=0.8, ls="--")
        ax.axhline(qn, color="black", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_xlim(0.0, 0.18)
        ax.set_ylim(1.0e53, 1.0e55)
        ax.set_title(rf"$z={z:.1f}$", fontsize=8.8)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(FixedLocator([0.0, 0.06, 0.12, 0.18]))
        ax.xaxis.set_minor_locator(AutoMinorLocator(3))
        ax.yaxis.set_major_locator(FixedLocator([1.0e53, 1.0e54, 1.0e55]))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
        if col == 0:
            ax.set_ylabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)

        axp = axes[1, col]
        for name, mask in masks.items():
            maps = read_map_for_gids(snap, gid[mask], "dtm")
            xprof, prof = dipole_aligned_profiles(maps)
            if prof.shape[0] == 0:
                continue
            med = np.nanmedian(prof, axis=0)
            q16, q84 = np.nanpercentile(prof, [16, 84], axis=0)
            axp.plot(xprof, med, color=colors[name], lw=1.45, label=labels[name] if col == 0 else None)
            axp.fill_between(xprof, q16, q84, color=colors[name], alpha=0.11, lw=0)
        axp.axhline(1.0, color="0.35", lw=0.7, ls=":")
        axp.axvline(0.0, color="0.75", lw=0.55, ls=":")
        axp.set_xlim(-1.0, 1.0)
        axp.set_ylim(0.1, 4.2)
        axp.tick_params(which="both", direction="in", top=True, right=True)
        axp.xaxis.set_major_locator(FixedLocator([-1.0, 0.0, 1.0]))
        axp.xaxis.set_minor_locator(AutoMinorLocator(2))
        if col == 0:
            axp.set_xticklabels([r"$-1$", "0", ""])
        elif col == len(selected) - 1:
            axp.set_xticklabels(["", "0", "1"])
        else:
            axp.set_xticklabels(["", "0", ""])
        axp.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        axp.yaxis.set_minor_locator(AutoMinorLocator(2))
        axp.set_xlabel(r"$\cos\psi_{\rm esc}$")
        if col == 0:
            axp.set_ylabel(r"$f_{\rm esc}(\psi)/\langle f_{\rm esc}\rangle$")
            axp.legend(
                handles=[Line2D([0], [0], color=colors[name], lw=1.45, label=labels[name]) for name in colors],
                loc="upper left",
                fontsize=5.7,
                handlelength=1.5,
            )
        else:
            axp.tick_params(labelleft=False)

    cax = fig.add_axes([0.92, 0.585, 0.016, 0.31])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin=0.0, vmax=0.085), cmap="magma"), cax=cax)
    cb.set_label(r"$D_{\rm esc}$", labelpad=2)
    cb.ax.tick_params(labelsize=6.6, pad=1)
    fig.subplots_adjust(left=0.105, right=0.90, bottom=0.13, top=0.92, hspace=0.0, wspace=0.0)
    return save(fig, "fig_massive_leaker_morphology_selection_plane_dipole_profiles")


def main() -> None:
    stats = base.build_cache(force=False)
    plot_selection_comparison(stats)
    plot_phase_plane(stats)
    plot_gallery(stats)
    plot_dust_shift(stats)
    plot_clean_selection_comparison(stats)
    plot_geometry_budget_quadrants(stats)
    plot_clean_gallery(stats)
    plot_clean_dust_shift(stats)
    plot_selected4_morphology_heatmap(stats)
    plot_selected4_morphology_heatmap_single(stats, "fesc")
    plot_selected4_morphology_heatmap_single(stats, "nesc")
    plot_selected4_morphology_lines(stats)
    plot_selected4_morphology_density_scatter(stats, "fesc")
    plot_selected4_morphology_density_scatter(stats, "nesc")
    plot_selected4_morphology_physical_axes(stats)
    plot_selected4_morphology_physical_single(stats, "fesc")
    plot_selected4_morphology_physical_single(stats, "nesc")
    plot_selected4_morphology_physical_color(stats, "fesc")
    plot_selected4_morphology_physical_color(stats, "nesc")
    plot_selection_plane_physical_color(stats)
    plot_selection_plane_with_mu_profiles(stats)
    plot_selection_plane_with_dipole_profiles(stats)


if __name__ == "__main__":
    main()
