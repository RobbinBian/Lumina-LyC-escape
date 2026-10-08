#!/usr/bin/env python3
"""Sensitivity of the global LyC budget to stars outside R200.

The fiducial correction assigns unit resolved transmission to star particles
associated with a selected FoF group but lying outside R200, while retaining
the unresolved-ISM factor. This plot compares their intrinsic and escaped
budget shares with the change obtained between the two limiting resolved
transmissions, f_out = 1 and f_out = 0.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FixedLocator, MultipleLocator
from matplotlib.mathtext import MathTextParser
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox


ROOT = Path(__file__).resolve().parents[2]
CACHE = (
    ROOT
    / "figures"
    / "_intermediate_cache"
    / "modern_astrophysics_series"
    / "global_emissivity_overview_no086_parttype4mstar_v7_dustfree.npz"
)
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
STEM = "figA_outside_source_sensitivity"

FRAME_LW = 1.45
LINE_LW = 2.25


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.labelsize": 13.07,
            "xtick.labelsize": 11.44,
            "ytick.labelsize": 11.44,
            "legend.fontsize": 8.4,
            "axes.linewidth": FRAME_LW,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.frameon": True,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def align_percent_ylabels(fig, upper, lower) -> None:
    """Align the percent signs in the two rotated ylabels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    formula = lower.yaxis.label
    prop = formula.get_fontproperties()
    parsed = MathTextParser("path").parse(formula.get_text(), dpi=72, prop=prop)
    percent = next(glyph for glyph in parsed.glyphs if glyph[2] == ord("%"))
    ink = TextPath((0, 0), formula.get_text(), prop=prop).get_extents()
    box = formula.get_window_extent(renderer)
    # Preserve the formula's left ink edge; mathtext may offset its text baseline.
    formula_baseline = box.x0 * 72 / fig.dpi + ink.y1
    for ax, baseline_x in ((upper, formula_baseline - percent[4]),
                           (lower, formula_baseline)):
        label = ax.yaxis.label
        box = label.get_window_extent(renderer)
        ax.yaxis.set_label_coords(
            baseline_x / (72 * fig.get_figwidth()),
            (box.y0 + box.y1) / (2 * fig.bbox.height), transform=fig.transFigure)
        label.set_rotation_mode("anchor")
        label.set_horizontalalignment("center")
        label.set_verticalalignment("baseline")


def load_budget() -> tuple[np.ndarray, ...]:
    required = {
        "z",
        "total_int",
        "total_esc",
        "outside_int",
        "outside_only_int",
        "fesc_cloud_factor",
    }
    with np.load(CACHE, allow_pickle=False) as data:
        missing = sorted(required.difference(data.files))
        if missing:
            raise KeyError(f"{CACHE.name} is missing: {', '.join(missing)}")
        z = np.asarray(data["z"], dtype=np.float64)
        total_int = np.asarray(data["total_int"], dtype=np.float64)
        total_esc = np.asarray(data["total_esc"], dtype=np.float64)
        outside_int = np.asarray(data["outside_int"], dtype=np.float64)
        outside_only_int = np.asarray(data["outside_only_int"], dtype=np.float64)
        fesc_ism = float(data["fesc_cloud_factor"])

    outside_total = outside_int + outside_only_int
    valid = (
        np.isfinite(z)
        & np.isfinite(total_int)
        & (total_int > 0.0)
        & np.isfinite(total_esc)
        & (total_esc > 0.0)
        & np.isfinite(outside_total)
        & (outside_total >= 0.0)
    )
    if np.count_nonzero(valid) != z.size:
        raise ValueError("Non-finite or non-positive global-budget entries")
    if not np.isclose(fesc_ism, 0.18):
        raise ValueError(f"Expected f_esc^ISM=0.18, found {fesc_ism}")

    order = np.argsort(z)
    return (
        z[order],
        total_int[order],
        total_esc[order],
        outside_total[order],
        fesc_ism,
    )


def main() -> None:
    setup_style()
    z, total_int, total_esc, outside_int, fesc_ism = load_budget()

    from plot_global_emissivity_overview import cosmic_time_gyr, read_plot_cosmology
    omega_m, omega_l, h = read_plot_cosmology(121)

    def x_from_z(z_values):
        return -cosmic_time_gyr(z_values, omega_m=omega_m, omega_l=omega_l, h=h)

    x_plot = x_from_z(z)
    outside_esc = fesc_ism * outside_int
    intrinsic_share = outside_int / total_int
    escaped_share = outside_esc / total_esc
    delta_global_fesc = outside_esc / total_int

    fesc_out_one = total_esc / total_int
    fesc_out_zero = fesc_out_one - delta_global_fesc
    if np.any(fesc_out_zero < 0.0):
        raise ValueError("The zero-transmission extreme produced negative f_esc")
    np.testing.assert_allclose(delta_global_fesc, fesc_ism * intrinsic_share)

    fig, (ax_share, ax_delta) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(3.42, 4.65),
        gridspec_kw={"height_ratios": (1.12, 1.0), "hspace": 0.0},
    )
    fig.subplots_adjust(left=0.225, right=0.975, bottom=0.12, top=0.855)

    ax_share.plot(
        x_plot,
        100.0 * intrinsic_share,
        color="0.15",
        lw=LINE_LW,
        marker="o",
        ms=4.2,
        label=r"$\dot N_{\rm int}^{\rm out}\,/\,\dot N_{\rm int}^{\rm all}$",
    )
    ax_share.plot(
        x_plot,
        100.0 * escaped_share,
        color="#0072B2",
        lw=LINE_LW,
        marker="s",
        ms=4.0,
        label=r"$\dot N_{\rm esc}^{\rm out}\,/\,\dot N_{\rm esc}^{\rm all}$",
    )
    ax_delta.plot(
        x_plot,
        100.0 * delta_global_fesc,
        color="#D55E00",
        lw=LINE_LW,
        ls="--",
        marker="^",
        ms=4.5,
    )

    ax_share.set_ylim(8.5, 18.0)
    ax_share.set_ylabel("Outer-Source Share [%]")
    ax_share.yaxis.set_major_locator(MultipleLocator(2.0))
    ax_share.yaxis.set_minor_locator(AutoMinorLocator(2))
    legend = ax_share.legend(
        loc="lower right",
        handlelength=2.5,
        facecolor="white",
        edgecolor="none",
        framealpha=0.75,
    )
    legend.set_zorder(10)

    ax_delta.set_ylim(1.5, 3.15)
    ax_delta.set_xlabel("Redshift")
    ax_delta.set_ylabel(
        r"$\frac{\dot N_{\rm esc}^{\rm all}(f_{\rm esc}^{\rm out}=1)"
        r"-\dot N_{\rm esc}^{\rm all}(f_{\rm esc}^{\rm out}=0)}"
        r"{\dot N_{\rm int}^{\rm all}}$ [%]",
    )
    # Keep the long formula clear of the upper ylabel at the shared seam.
    ax_delta.yaxis.label.set_y(0.45)
    ax_delta.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_delta.yaxis.set_minor_locator(AutoMinorLocator(2))

    for ax in (ax_share, ax_delta):
        ax.set_xlim(x_from_z(4.35), x_from_z(15.45))
        z_major = np.array([5, 6, 7, 8, 10, 12, 15])
        z_minor = np.arange(4.5, 15.5, 0.5)
        z_minor = z_minor[~np.isin(z_minor, z_major)]
        ax.set_xticks(x_from_z(z_major), labels=[str(v) for v in z_major])
        ax.xaxis.set_minor_locator(FixedLocator(x_from_z(z_minor)))
        ax.yaxis.grid(True, which="major", color="0.84", lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(which="major", length=5.0, width=1.10)
        ax.tick_params(which="minor", length=2.7, width=0.78)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LW)

    time_axis = ax_share.secondary_xaxis("top", functions=(lambda x: -x, lambda t: -t))
    time_axis.set_xlabel("Time  [Gyr]", labelpad=3.0)
    time_major = np.arange(0.2, 1.61, 0.2)
    time_major = time_major[(time_major >= -x_from_z(15.45)) &
                            (time_major <= -x_from_z(4.35))]
    time_axis.set_xticks(time_major, labels=[f"{t:.1f}" for t in time_major])
    time_axis.xaxis.set_minor_locator(MultipleLocator(0.1))
    time_axis.tick_params(which="both", direction="in", pad=2.0)
    time_axis.set_zorder(20)
    fig.align_ylabels((ax_share, ax_delta))
    align_percent_ylabels(fig, ax_share, ax_delta)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    top = max(tight.y1, time_axis.xaxis.label.get_window_extent(renderer).y1 / fig.dpi)
    bottom = min(tight.y0, ax_delta.yaxis.label.get_window_extent(renderer).y0 / fig.dpi)
    export_bbox = Bbox.from_extents(0, bottom - 0.025, fig.get_figwidth(), top + 0.025)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        output = OUT_DIR / f"{STEM}.{ext}"
        fig.savefig(output, bbox_inches=export_bbox, pad_inches=0)
        print(f"[saved] {output}")
    plt.close(fig)

    paper_figure = TEXT_FIG_DIR / f"{STEM}.pdf"
    shutil.copy2(OUT_DIR / f"{STEM}.pdf", paper_figure)
    shutil.copy2(OUT_DIR / f"{STEM}.png", TEXT_FIG_DIR / f"{STEM}.png")
    print(f"[sync] {paper_figure}")

    print("z intrinsic_out_share escaped_out_share delta_global_fesc fesc_out1 fesc_out0")
    for row in zip(
        z,
        intrinsic_share,
        escaped_share,
        delta_global_fesc,
        fesc_out_one,
        fesc_out_zero,
    ):
        print(" ".join(f"{value:.8f}" for value in row))


if __name__ == "__main__":
    main()
