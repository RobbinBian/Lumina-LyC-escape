#!/usr/bin/env python3
"""Compact summary of escaped-vs-intrinsic host-population re-selection.

This replaces several diagnostic PDF/CDF/residual views with a direct question:
does LyC transmission move the photon budget to different host properties than
the intrinsic ionizing production budget?
"""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator, MultipleLocator, NullFormatter

import plot_sphinx_style_diagnostics as sphinx
from matplotlib.cm import ScalarMappable

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm
from plot_sphinx_style_followup_diagnostics import _budget_quantiles


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

PROPERTY_KEYS = ("mhalo", "mstar", "sfr", "sigma_star_vir", "ngas_mean", "zstar_lyc")

PROPERTY_LABELS = {
    "mhalo": r"$M_{\rm halo}$",
    "mstar": r"$M_\star$",
    "sfr": r"${\rm SFR}$",
    "sigma_star_vir": r"$\Sigma_\star$",
    "ngas_mean": r"$\langle n_{\rm gas}\rangle_V$",
    "zstar_lyc": r"$\langle Z_\star\rangle_{\dot N_{\rm int}}$",
}

PROPERTY_UNITS = {
    "mhalo": r"$[{\rm M}_\odot]$",
    "mstar": r"$[{\rm M}_\odot]$",
    "sfr": r"$[{\rm M}_\odot\,{\rm yr}^{-1}]$",
    "sigma_star_vir": r"$[{\rm M}_\odot\,{\rm pkpc}^{-2}]$",
    "ngas_mean": r"$[{\rm cm}^{-3}]$",
    "zstar_lyc": r"$[Z_\odot]$",
}

ESC_COLOR = "#1f77b4"
INT_COLOR = "0.18"
DELTA_COLOR = "#8c3b7a"


def prop_by_key(key: str) -> sphinx.PropertySpec:
    for prop in sphinx.PROPERTIES:
        if prop.key == key:
            return prop
    raise KeyError(key)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.6,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.8,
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


def log_minor_locator() -> LogLocator:
    return LogLocator(base=10.0, subs=np.arange(2, 10), numticks=1000)


def sorted_snaps(stats: dict[str, np.ndarray]) -> list[int]:
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int) if f"snap{int(s):03d}_z" in stats]
    return sorted(snaps, key=lambda snap: float(stats[f"snap{snap:03d}_z"]))


def compute_quantiles(
    stats: dict[str, np.ndarray],
    prop: sphinx.PropertySpec,
    snaps: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    q_int = np.full((len(snaps), 3), np.nan)
    q_esc = np.full_like(q_int, np.nan)
    for i, snap in enumerate(snaps):
        q_int[i] = _budget_quantiles(
            prop.edges,
            np.asarray(stats[f"snap{snap:03d}_{prop.key}_int_hist"], dtype=float),
        )
        q_esc[i] = _budget_quantiles(
            prop.edges,
            np.asarray(stats[f"snap{snap:03d}_{prop.key}_esc_hist"], dtype=float),
        )
    return q_int, q_esc


def style_redshift_axis(ax: plt.Axes, *, labelbottom: bool) -> None:
    ax.set_xlim(4.55, 15.35)
    ax.xaxis.set_major_locator(FixedLocator([5, 7, 9, 11, 13, 15]))
    ax.xaxis.set_minor_locator(MultipleLocator(1.0))
    ax.tick_params(which="major", direction="in", top=True, right=True, length=5.2, width=0.8)
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=2.8, width=0.65)
    if not labelbottom:
        ax.tick_params(labelbottom=False)


DELTA_COLORS = {
    "mhalo": "#0057ff",
    "mstar": "#d1495b",
    "sfr": "#e8a33d",
    "sigma_star_vir": "#2a9d8f",
    "ngas_mean": "#7f5af0",
    "zstar_lyc": "0.35",
}


# No 10^11.5 Msun reference line here: that scale belongs to the f_esc-M200
# turnover of Section 4.1 and does not mark a feature of these curves. The
# surplus peaks at 10^11.15-10^11.45 and turns into the deficit at
# 10^11.56-10^11.86 (migrating with redshift), so a fixed line at 11.5 would
# imply a boundary 0.4 dex from where it actually is.
GAIN_COLOR = "#0057ff"
LOSS_COLOR = "#d1495b"


def budget_shares(stats, snap: int, key: str, prop) -> tuple[np.ndarray, np.ndarray]:
    """Intrinsic and escaped budget share per dex over the property bins."""
    width = np.diff(prop.edges)
    int_hist = np.asarray(stats[f"snap{snap:03d}_{key}_int_hist"], dtype=float)
    esc_hist = np.asarray(stats[f"snap{snap:03d}_{key}_esc_hist"], dtype=float)
    return int_hist / int_hist.sum() / width, esc_hist / esc_hist.sum() / width


def plot_budget_reselection_summary(force: bool = False) -> Path:
    """Where on the mass axis transmission moves the photon budget.

    This replaces two earlier framings that both under-reported the effect. A
    six-row stack of absolute budget medians showed escaped and intrinsic
    curves that overplot almost exactly, and its compressed successor plotted
    only the median offset -- which is a lossy summary, because the offset is
    fully determined by how f_esc varies with the property (esc_hist/int_hist
    per bin *is* the budget-weighted f_esc there), something Figures fig06c and
    the property atlases already show.

    Plotting the differential distributions instead recovers structure the
    median hides: the median offset peaks at z~6.3 and shrinks to ~0.02 dex by
    z~4.75, yet the actual redistribution grows monotonically to its strongest
    (+17% per dex at log M ~ 11.45). The median cancels because the deficit
    migrates from the low-mass end at high z to log M > 12 at low z -- i.e.
    the AGN-upturn/dust-decline mass scale of Section 4.1.
    """
    setup_style()
    stats = sphinx.load_stats(force=force)
    prop = prop_by_key("mhalo")
    # Plot against M_halo on a log axis (10^n ticks), the convention used by
    # fig06a and the property atlases, rather than a linear axis of log10 M.
    centers = 10.0 ** (0.5 * (prop.edges[1:] + prop.edges[:-1]))
    cmap, norm = redshift_cmap_norm()
    all_snaps = sorted_snaps(stats)

    fig, axes = plt.subplots(
        2, 1, figsize=(3.55, 4.35), sharex=True,
        gridspec_kw={"height_ratios": (1.0, 0.82), "hspace": 0.0},
    )

    # One panel, every snapshot, escaped solid vs intrinsic dashed, coloured by
    # redshift -- the same grammar as the cumulative-share panel of fig07. An
    # earlier draft split two hand-picked epochs into separate panels, which
    # both cost vertical space and hid the fact that this is a continuous
    # sequence.
    ax = axes[0]
    peak = 0.0
    for snap in all_snaps:
        z = float(stats[f"snap{snap:03d}_z"])
        int_s, esc_s = budget_shares(stats, snap, "mhalo", prop)
        color = cmap(norm(z))
        ax.plot(centers, int_s, color=color, lw=0.8, ls="--", alpha=0.85)
        ax.plot(centers, esc_s, color=color, lw=1.5)
        peak = max(peak, float(np.nanmax(esc_s)), float(np.nanmax(int_s)))
    ax.plot([], [], color="0.25", lw=1.5, label="escaped")
    ax.plot([], [], color="0.25", lw=0.8, ls="--", label="intrinsic")
    ax.set_ylabel(r"budget share  [dex$^{-1}$]")
    ax.set_ylim(0.0, 1.12 * peak)
    ax.legend(loc="upper left", fontsize=6.8, handlelength=1.7, labelspacing=0.28)
    ax.tick_params(which="both", direction="in", top=True, right=True)

    ax_d = axes[1]
    for snap in all_snaps:
        z = float(stats[f"snap{snap:03d}_z"])
        int_s, esc_s = budget_shares(stats, snap, "mhalo", prop)
        ax_d.plot(centers, 100.0 * (esc_s - int_s), lw=1.2, color=cmap(norm(z)))
    ax_d.axhline(0.0, color="0.55", lw=0.7)
    ax_d.set_ylabel("escaped $-$ intrinsic\n" r"[per cent dex$^{-1}$]", fontsize=7.5)
    ax_d.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax_d.set_xscale("log")
    ax_d.set_xlim(1.0e8, 10.0 ** 12.7)
    ax_d.xaxis.set_minor_locator(log_minor_locator())
    ax_d.xaxis.set_minor_formatter(NullFormatter())
    ax_d.tick_params(which="both", direction="in", top=True, right=True)

    fig.subplots_adjust(left=0.185, right=0.975, bottom=0.085, top=0.935)
    pos = axes[0].get_position()
    cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.014])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                        orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig09_budget_reselection_summary.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, TEXT_FIG_DIR / out.name)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}", flush=True)
    print(f"[sync]  {TEXT_FIG_DIR / out.name}", flush=True)
    return out


def plot_budget_reselection_property_stack(force: bool = False) -> Path:
    """Six-row version: absolute medians (left, log) plus the offset (right).

    Superseded as the paper figure by plot_budget_reselection_summary; kept
    because it is the only view of the absolute budget-weighted medians for
    the non-mass properties, should an appendix ever want them.
    """
    setup_style()
    stats = sphinx.load_stats(force=force)
    snaps = sorted_snaps(stats)
    zs = np.array([float(stats[f"snap{snap:03d}_z"]) for snap in snaps])

    n_rows = len(PROPERTY_KEYS)
    # Match fig06a_redshift_halo_stellar_stack.pdf's column width (single-
    # column figure, not a full-textwidth figure*).
    fig, axes = plt.subplots(n_rows, 1, figsize=(3.55, 8.6), sharex=True)

    for row, key in enumerate(PROPERTY_KEYS):
        prop = prop_by_key(key)
        q_int, q_esc = compute_quantiles(stats, prop, snaps)
        delta = q_esc - q_int

        ax_left = axes[row]
        ax_right = ax_left.twinx()

        # Escaped vs. intrinsic budget-weighted median, left axis (log, own
        # physical scale per property).
        ax_left.fill_between(
            zs,
            10.0 ** q_esc[:, 0],
            10.0 ** q_esc[:, 2],
            color=ESC_COLOR,
            alpha=0.22,
            lw=0,
        )
        ax_left.plot(zs, 10.0 ** q_esc[:, 1], color=ESC_COLOR, lw=1.65)
        ax_left.plot(zs, 10.0 ** q_int[:, 1], color=INT_COLOR, lw=1.45, ls="--")
        ax_left.plot(zs, 10.0 ** q_int[:, 0], color=INT_COLOR, lw=0.88, ls=":")
        ax_left.plot(zs, 10.0 ** q_int[:, 2], color=INT_COLOR, lw=0.88, ls=":")
        ax_left.set_yscale("log")
        ax_left.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax_left.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        ax_left.yaxis.set_minor_locator(log_minor_locator())
        ax_left.yaxis.set_minor_formatter(NullFormatter())
        ax_left.set_ylabel(f"{PROPERTY_LABELS[key]} {PROPERTY_UNITS[key]}", fontsize=7.4, labelpad=3.0)
        # Every row spans a different physical quantity/unit (Msun, cm^-3,
        # Zsun, ...) with an independent y-range. Keep labels on all rows.
        ax_left.tick_params(axis="y", labelsize=6.6)
        style_redshift_axis(ax_left, labelbottom=(row == n_rows - 1))
        if row == n_rows - 1:
            ax_left.set_xlabel("Redshift")

        # Escaped-minus-intrinsic offset, right axis -- same dex scale for
        # every row, overlaid on the same panel instead of a separate row.
        # No band here: (esc_16-int_16, esc_84-int_84) is not a valid 16-84%
        # interval for the difference statistic (independent quantiles of two
        # distributions don't subtract into a quantile of the difference --
        # confirmed these cross/invert at several z, putting the true median
        # outside the naive "band"). The median offset itself is clean.
        ax_right.axhline(0.0, color="0.45", lw=0.7, zorder=1)
        ax_right.plot(zs, delta[:, 1], color=DELTA_COLOR, lw=1.4, zorder=2)
        ax_right.set_ylim(-0.24, 0.24)
        ax_right.yaxis.set_major_locator(FixedLocator([-0.2, 0.0, 0.2]))
        ax_right.yaxis.set_minor_locator(MultipleLocator(0.1))
        ax_right.tick_params(axis="y", labelsize=6.6, colors=DELTA_COLOR)
        ax_right.spines["right"].set_color(DELTA_COLOR)
        for spine in ("top", "bottom", "left"):
            ax_right.spines[spine].set_visible(False)
        ax_left.set_zorder(ax_right.get_zorder() + 1)
        ax_left.patch.set_visible(False)

    # No right-axis text label: the legend entry for the purple line already
    # spells out log X50^esc - log X50^int.

    # Legend inset into the top panel (M_halo), upper-right corner: that
    # panel's curves run from high (left, low z) to low (right, high z), so
    # the upper-right is open space.
    axes[0].legend(
        handles=[
            Line2D([0], [0], color=ESC_COLOR, lw=1.65, label="Escaped median"),
            Line2D([0], [0], color=INT_COLOR, lw=1.45, ls="--", label="Intrinsic median"),
            Line2D([0], [0], color=INT_COLOR, lw=0.88, ls=":", label="16-84%"),
            Line2D([0], [0], color=DELTA_COLOR, lw=1.4, label=r"$\log X_{50}^{\rm esc}-\log X_{50}^{\rm int}$"),
        ],
        loc="upper right",
        fontsize=6.0,
        handlelength=1.5,
        labelspacing=0.28,
        framealpha=0.85,
        facecolor="white",
        edgecolor="none",
        borderpad=0.4,
    )

    fig.subplots_adjust(left=0.175, right=0.865, bottom=0.052, top=0.985, hspace=0.0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig09_budget_reselection_stack.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, TEXT_FIG_DIR / out.name)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}", flush=True)
    print(f"[sync]  {TEXT_FIG_DIR / out.name}", flush=True)
    return out


def plot_budget_reselection_delta_panels(force: bool = False) -> Path:
    """Dimensionless version: only escaped-minus-intrinsic host re-selection."""
    setup_style()
    stats = sphinx.load_stats(force=force)
    snaps = sorted_snaps(stats)
    zs = np.array([float(stats[f"snap{snap:03d}_z"]) for snap in snaps])

    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.35), sharex=True, sharey=True)
    axes = np.asarray(axes).ravel()

    for ax, key in zip(axes, PROPERTY_KEYS):
        prop = prop_by_key(key)
        q_int, q_esc = compute_quantiles(stats, prop, snaps)
        delta = q_esc - q_int

        ax.axhline(0.0, color="0.35", lw=0.75)
        ax.fill_between(zs, delta[:, 0], delta[:, 2], color=DELTA_COLOR, alpha=0.18, lw=0)
        ax.plot(zs, delta[:, 1], color=DELTA_COLOR, lw=1.65)
        ax.text(
            0.50,
            0.92,
            PROPERTY_LABELS[key],
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.6},
        )
        ax.set_ylim(-0.24, 0.24)
        ax.yaxis.set_major_locator(FixedLocator([-0.2, -0.1, 0.0, 0.1, 0.2]))
        ax.yaxis.set_minor_locator(MultipleLocator(0.05))
        style_redshift_axis(ax, labelbottom=True)

    for ax in axes[3:]:
        ax.set_xlabel("Redshift")
    for ax in axes[::3]:
        ax.set_ylabel(r"$\Delta\log X_{50}$ [dex]")
    for ax in axes:
        ax.label_outer()

    axes[0].legend(
        handles=[
            Line2D([0], [0], color=DELTA_COLOR, lw=1.65, label=r"median"),
            Line2D([0], [0], color=DELTA_COLOR, lw=5.0, alpha=0.18, label=r"16-84%"),
            Line2D([0], [0], color="0.35", lw=0.75, label="no re-selection"),
        ],
        loc="upper left",
        fontsize=6.8,
        handlelength=1.55,
        labelspacing=0.18,
    )

    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.120, top=0.985, hspace=0.0, wspace=0.0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig09_budget_reselection_delta_panels.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, TEXT_FIG_DIR / out.name)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}", flush=True)
    print(f"[sync]  {TEXT_FIG_DIR / out.name}", flush=True)
    return out


def plot_budget_reselection_normalized_summary(force: bool = False) -> Path:
    """Two-row summary with dimensionless evolution and re-selection."""
    setup_style()
    stats = sphinx.load_stats(force=force)
    snaps = sorted_snaps(stats)
    zs = np.array([float(stats[f"snap{snap:03d}_z"]) for snap in snaps])

    fig, axes = plt.subplots(2, 3, figsize=(6.95, 3.65), sharex=True)
    axes = np.asarray(axes).ravel()

    for ax, key in zip(axes, PROPERTY_KEYS):
        prop = prop_by_key(key)
        q_int, q_esc = compute_quantiles(stats, prop, snaps)

        # Use the highest-redshift intrinsic median as a common normalization.
        baseline = q_int[-1, 1]
        int_rel = q_int - baseline
        esc_rel = q_esc - baseline
        delta = q_esc - q_int

        ax.axhline(0.0, color="0.40", lw=0.65)
        ax.fill_between(
            zs,
            esc_rel[:, 0],
            esc_rel[:, 2],
            color=ESC_COLOR,
            alpha=0.16,
            lw=0,
        )
        ax.plot(zs, esc_rel[:, 1], color=ESC_COLOR, lw=1.55)
        ax.plot(zs, int_rel[:, 1], color=INT_COLOR, lw=1.35, ls="--")
        ax.plot(zs, delta[:, 1], color=DELTA_COLOR, lw=1.35)
        ax.fill_between(zs, delta[:, 0], delta[:, 2], color=DELTA_COLOR, alpha=0.12, lw=0)

        ax.text(
            0.50,
            0.93,
            PROPERTY_LABELS[key],
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.6},
        )
        ax.set_ylim(-0.55, 2.55)
        ax.yaxis.set_major_locator(FixedLocator([0.0, 1.0, 2.0]))
        ax.yaxis.set_minor_locator(MultipleLocator(0.5))
        style_redshift_axis(ax, labelbottom=True)

    for ax in axes[3:]:
        ax.set_xlabel("Redshift")
    for ax in axes[::3]:
        ax.set_ylabel(r"$\Delta\log X_{50}$ [dex]")
    for ax in axes:
        ax.label_outer()

    axes[0].legend(
        handles=[
            Line2D([0], [0], color=ESC_COLOR, lw=1.55, label=r"Escaped: $\log X_{50}-\log X_{50}^{\rm int}(z_{\rm high})$"),
            Line2D([0], [0], color=INT_COLOR, lw=1.35, ls="--", label=r"Intrinsic: same normalization"),
            Line2D([0], [0], color=DELTA_COLOR, lw=1.35, label=r"Escaped $-$ intrinsic"),
        ],
        loc="upper left",
        fontsize=6.45,
        handlelength=1.45,
        labelspacing=0.16,
    )

    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.115, top=0.985, hspace=0.0, wspace=0.0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig09_budget_reselection_normalized_summary.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, TEXT_FIG_DIR / out.name)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}", flush=True)
    print(f"[sync]  {TEXT_FIG_DIR / out.name}", flush=True)
    return out


def plot_budget_reselection_horizontal_summary(force: bool = False) -> Path:
    """Horizontal layout: each property keeps its own physical axis."""
    setup_style()
    stats = sphinx.load_stats(force=force)
    snaps = sorted_snaps(stats)
    zs = np.array([float(stats[f"snap{snap:03d}_z"]) for snap in snaps])

    nrows = len(PROPERTY_KEYS)
    fig, axes = plt.subplots(
        nrows,
        2,
        figsize=(6.95, 7.6),
        sharex="col",
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )

    for row, key in enumerate(PROPERTY_KEYS):
        prop = prop_by_key(key)
        q_int, q_esc = compute_quantiles(stats, prop, snaps)
        delta = q_esc - q_int

        ax_left = axes[row, 0]
        ax_right = axes[row, 1]

        ax_left.fill_between(
            zs,
            10.0 ** q_esc[:, 0],
            10.0 ** q_esc[:, 2],
            color=ESC_COLOR,
            alpha=0.22,
            lw=0,
        )
        ax_left.plot(zs, 10.0 ** q_esc[:, 1], color=ESC_COLOR, lw=1.55)
        ax_left.plot(zs, 10.0 ** q_int[:, 1], color=INT_COLOR, lw=1.35, ls="--")
        ax_left.plot(zs, 10.0 ** q_int[:, 0], color=INT_COLOR, lw=0.82, ls=":")
        ax_left.plot(zs, 10.0 ** q_int[:, 2], color=INT_COLOR, lw=0.82, ls=":")
        ax_left.set_yscale("log")
        ax_left.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax_left.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        ax_left.yaxis.set_minor_locator(log_minor_locator())
        ax_left.yaxis.set_minor_formatter(NullFormatter())
        ax_left.set_ylabel(f"{PROPERTY_LABELS[key]}\n{PROPERTY_UNITS[key]}", labelpad=4)
        style_redshift_axis(ax_left, labelbottom=row == nrows - 1)

        ax_right.axhline(0.0, color="0.35", lw=0.75)
        ax_right.fill_between(zs, delta[:, 0], delta[:, 2], color=DELTA_COLOR, alpha=0.18, lw=0)
        ax_right.plot(zs, delta[:, 1], color=DELTA_COLOR, lw=1.45)
        ax_right.set_ylim(-0.24, 0.24)
        ax_right.yaxis.set_major_locator(FixedLocator([-0.2, 0.0, 0.2]))
        ax_right.yaxis.set_minor_locator(MultipleLocator(0.1))
        if row == 0:
            ax_right.set_ylabel(r"$\Delta\log X_{50}$ [dex]")
        else:
            ax_right.tick_params(labelleft=False)
        style_redshift_axis(ax_right, labelbottom=row == nrows - 1)

    axes[0, 0].set_title(r"Budget host median $X_{50}$", pad=3.0)
    axes[0, 1].set_title(r"Escaped $-$ intrinsic", pad=3.0)
    axes[-1, 0].set_xlabel("Redshift")
    axes[-1, 1].set_xlabel("Redshift")

    fig.legend(
        handles=[
            Line2D([0], [0], color=ESC_COLOR, lw=1.55, label="Escaped median"),
            Line2D([0], [0], color=INT_COLOR, lw=1.35, ls="--", label="Intrinsic median"),
            Line2D([0], [0], color=INT_COLOR, lw=0.82, ls=":", label="16-84%"),
            Line2D([0], [0], color=DELTA_COLOR, lw=1.45, label=r"$\log X_{50}^{\rm esc}-\log X_{50}^{\rm int}$"),
        ],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.54, 0.995),
        fontsize=6.7,
        handlelength=1.55,
        columnspacing=1.0,
        labelspacing=0.18,
    )

    fig.subplots_adjust(left=0.160, right=0.985, bottom=0.070, top=0.945, hspace=0.0, wspace=0.12)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig09_budget_reselection_horizontal_summary.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, TEXT_FIG_DIR / out.name)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}", flush=True)
    print(f"[sync]  {TEXT_FIG_DIR / out.name}", flush=True)
    return out


def main() -> None:
    plot_budget_reselection_summary(force=False)
    plot_budget_reselection_property_stack(force=False)
    plot_budget_reselection_delta_panels(force=False)
    plot_budget_reselection_normalized_summary(force=False)
    plot_budget_reselection_horizontal_summary(force=False)


if __name__ == "__main__":
    main()
