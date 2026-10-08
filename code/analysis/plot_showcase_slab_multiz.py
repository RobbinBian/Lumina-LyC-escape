#!/usr/bin/env python3
"""Render the multi-redshift showcase figure (paper Fig. 1).

Four rows (gas density, escaped emissivity, neutral fraction, UV
radiation energy density) across six redshifts of the same 20 cMpc slab. The
first three use make_showcase_slab.py caches; radiation uses the matching
on-the-fly Cartesian grids. Legacy escape maps remain optional.

Usage: python plot_showcase_slab_multiz.py [--snaps 86 97 102 106 111 121]

Screenshot-style paper figure with full-box references:
    python plot_showcase_slab_multiz.py --snaps 57 86 97 106 111 121 \
        --normalization-reference box --uion-scale centered \
        --out-stem fig00_showcase_slab_multiz_resid
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.transforms import Bbox
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, TwoSlopeNorm
from matplotlib.ticker import LogLocator, MaxNLocator
from scipy.ndimage import gaussian_filter
from showcase_radiation import SMOOTH_CMPC, load_absolute_uion, load_relative_uion
from showcase_box_means import load_box_means

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "showcase_slab"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
HUBBLE = 0.6766
DEFAULT_SNAPS = (86, 97, 102, 106, 111, 121)
TEXT_STROKE = [pe.Stroke(linewidth=2.8, foreground="0.18"), pe.Normal()]
QHII_CACHE = (
    ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
    / "qhii_volume_weighted_ren320.npz"
)


def global_neutral_fraction(z: float) -> float:
    """Volume-weighted 1 - Q_HII of the whole box at this redshift.

    Read from Lumina's own RT field (the ren_320 grids), not from the slab, so
    the number a panel carries is the global reionization state its column was
    chosen for rather than a property of this one 20 cMpc slice.
    """
    with np.load(QHII_CACHE) as c:
        zg = np.asarray(c["redshift"], float)
        qg = np.asarray(c["q_hii_volume"], float)
    return float(1.0 - np.interp(z, zg, qg))


def annotate_panel(ax, text: str, scale: float = 1.0, size: float = 12.2) -> None:
    """Bottom-right readout, for the evolution the color scale cannot carry."""
    ax.text(
        0.972,
        0.028,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="white",
        fontsize=size * scale,
        fontfamily="DejaVu Sans",
        path_effects=TEXT_STROKE,
    )


def setup_style(scale: float = 1.0) -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 13.4 * scale,
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
        }
    )


def block_reduce(a: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return a
    n = a.shape[0] // f * f
    return a[:n, :n].reshape(n // f, f, n // f, f).sum(axis=(1, 3))


def smoothed_residual(
    residual_sum: np.ndarray,
    counts: np.ndarray,
    sigma: float,
    min_halos: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the residual in percentage points and the Gaussian count proxy."""
    if sigma <= 0 or min_halos < 0:
        raise ValueError("sigma must be positive and min_halos non-negative")
    rs = gaussian_filter(np.asarray(residual_sum, dtype=float), sigma)
    cs = gaussian_filter(np.asarray(counts, dtype=float), sigma)
    # Undo the Gaussian's unit-area normalization. This is a weighted count,
    # not the integer count inside a sharp circular aperture.
    n_kernel = cs * 2.0 * np.pi * sigma**2
    keep = (cs > 0.0) & (n_kernel >= min_halos)
    residual = np.full_like(rs, np.nan)
    np.divide(100.0 * rs, cs, out=residual, where=keep)
    return residual, n_kernel


def percentile_limits(
    arrays: list[np.ndarray],
    *,
    positive: bool = False,
    pct: tuple[float, float] = (1.0, 99.0),
) -> tuple[float, float]:
    values = []
    for arr in arrays:
        v = np.asarray(arr, dtype=np.float64)
        v = v[np.isfinite(v)]
        if positive:
            v = v[v > 0.0]
        if v.size:
            values.append(v)
    if not values:
        return (1.0, 2.0)
    lo, hi = np.nanpercentile(np.concatenate(values), pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = np.nextafter(lo, np.inf)
    return float(lo), float(hi)


def color_limits(arrays, fixed=None, *, log=False, pct=(1.0, 99.0)):
    """Use one explicit range across snapshots, or preserve pooled defaults."""
    if fixed is None:
        return percentile_limits(arrays, positive=True, pct=pct)
    limits = np.asarray(fixed, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise ValueError("Color limits must be two finite increasing values")
    if log and limits[0] <= 0:
        raise ValueError("Logarithmic color limits must be positive")
    return tuple(float(value) for value in limits)


def comoving_gas_density(masses, boxsize, depth, hubble):
    """Convert cached pixel masses (1e10 Msun/h) to Msun/cMpc^3."""
    masses = np.asarray(masses, dtype=float)
    if masses.ndim != 2 or masses.shape[0] != masses.shape[1] or masses.size == 0:
        raise ValueError("Expected a non-empty square mass map")
    if not np.isfinite(masses).all() or np.any(masses < 0):
        raise ValueError("Gas masses must be finite and nonnegative")
    if any(not np.isfinite(value) or value <= 0 for value in (boxsize, depth, hubble)):
        raise ValueError("Gas geometry must be finite and positive")
    pixel_cmpc = boxsize / 1000 / hubble / masses.shape[0]
    depth_cmpc = depth / 1000 / hubble
    return masses * (1e10 / hubble) / (pixel_cmpc**2 * depth_cmpc)


def relative_emissivity(field, reference_mean=None):
    """Normalize by an external mean, or the slab mean including empty pixels."""
    field = np.asarray(field, dtype=float)
    if field.size == 0 or not np.all(np.isfinite(field)) or np.any(field < 0):
        raise ValueError("Emissivity must be finite, non-negative, and non-empty")
    mean = float(field.mean())
    if mean <= 0:
        raise ValueError("Relative emissivity requires a positive slab mean")
    reference = mean if reference_mean is None else float(reference_mean)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("The reference emissivity must be finite and positive")
    return field / reference, mean


def reference_colormap(name, norm, reference=1.0):
    """Place the neutral color at a reference value without warping the axis."""
    position = float(norm(reference))
    if not 0.0 < position < 1.0:
        raise ValueError("The reference must lie inside the color limits")
    samples = np.linspace(0.0, 1.0, 257)
    positions = np.interp(samples, [0.0, 0.5, 1.0], [0.0, position, 1.0])
    return LinearSegmentedColormap.from_list(
        f"{name}_reference", list(zip(positions, plt.get_cmap(name)(samples))), N=4096
    )


def style_colorbar(cb, norm, label: str, scale: float = 1.0) -> None:
    cb.set_label(label, fontsize=13.4 * scale)
    if isinstance(norm, LogNorm):
        cb.locator = LogLocator(base=10.0, numticks=7)
        cb.minorlocator = LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1)
    else:
        cb.locator = MaxNLocator(nbins=4)
    cb.update_ticks()
    cb.ax.tick_params(
        which="major", labelsize=11.8 * scale, length=3.2, width=0.8, pad=2.5
    )
    cb.ax.tick_params(which="minor", length=1.8, width=0.6)
    place_colorbar_label(cb)


def fit_inside(ax, text, box: float, margin_frac: float = 0.02) -> None:
    """Slide a label back inside the panel if its glyphs stick out.

    Text extent depends on the font, the weight and the scale factor, so the
    only reliable check is to draw it and measure. Guards the scale bar label
    at any --font-scale.
    """
    fig = ax.figure
    fig.canvas.draw()
    bb = text.get_window_extent(renderer=fig.canvas.get_renderer())
    bb = bb.transformed(ax.transData.inverted())
    margin = margin_frac * box
    x = text.get_position()[0]
    if bb.x1 > box - margin:
        x -= bb.x1 - (box - margin)
    if bb.x0 < margin:
        x += margin - bb.x0
    text.set_x(x)


def inset_colorbar_ticklabels(ax) -> None:
    """Keep labels inside touching colorbars, including on logarithmic axes."""
    lo, hi = ax.get_ylim()
    renderer = ax.figure.canvas.get_renderer()
    for tick in ax.yaxis.get_major_ticks():
        value = tick.get_loc()
        inside = lo <= value <= hi
        for label in (tick.label1, tick.label2):
            if not inside:
                label.set_visible(False)
                continue
            label.set_verticalalignment("center")
            bounds = label.get_window_extent(renderer)
            if bounds.y0 < ax.bbox.y0:
                label.set_verticalalignment("bottom")
            elif bounds.y1 > ax.bbox.y1:
                label.set_verticalalignment("top")


def place_colorbar_label(cb, pad_axes: float = 0.9) -> None:
    """Put the label just clear of whatever the tick labels actually occupy.

    The offset used to be the hardcoded 5.35 axes widths, tuned when the ticks
    were one character wide. A row whose ticks run to "-20" then overran it and
    the label was drawn straight through them, which is what happened to the
    escape-fraction row of the production figure. Measure instead.
    """
    fig = cb.ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = cb.ax.transAxes.inverted()
    right = 1.0
    for tick in cb.ax.get_yticklabels():
        if not tick.get_text():
            continue
        bb = tick.get_window_extent(renderer=renderer)
        right = max(right, float(inv.transform((bb.x1, bb.y1))[0]))
    cb.ax.yaxis.set_label_coords(right + pad_axes, 0.5)


def main() -> None:
    p = argparse.ArgumentParser()
    # Keep z=6.63 as the reference before the late transition and resolve
    # z=5.99--5.23 with both intermediate outputs, z=5.73 and z=5.50.
    p.add_argument("--snaps", type=int, nargs="+", default=list(DEFAULT_SNAPS))
    p.add_argument("--variant", default="dtm")
    p.add_argument("--npix-out", type=int, default=2048)
    p.add_argument("--bottom-row", choices=("uion", "escape"), default="uion",
                   help="radiation energy density (default), or a legacy escape map")
    p.add_argument("--gas-scale", choices=("log", "linear"), default="log",
                   help="gas-row color normalization; percentile limits are unchanged")
    p.add_argument("--gas-palette", choices=("magma", "BrBG_r"), default="magma",
                   help="gas palette; BrBG_r marks unity only in relative modes")
    p.add_argument("--emissivity-mode", choices=("absolute", "relative"), default="absolute",
                   help="show emissivity per volume or relative to the selected mean")
    p.add_argument("--emissivity-palette", choices=("inferno", "YlOrRd"), default="inferno",
                   help="sequential palette for the escaped-emissivity row")
    p.add_argument("--gas-limits", type=float, nargs=2, metavar=("MIN", "MAX"),
                   help="fixed gas color limits shared by every snapshot")
    p.add_argument("--emissivity-limits", type=float, nargs=2, metavar=("MIN", "MAX"),
                   help="fixed positive emissivity color limits shared by every snapshot")
    p.add_argument("--normalization-reference", choices=("none", "box", "slab"), default="none",
                   help="none gives absolute fields; box/slab reproduce relative previews")
    p.add_argument("--uion-smooth-cmpc", type=float, default=SMOOTH_CMPC,
                   help="Gaussian sigma in cMpc for the relative radiation field")
    p.add_argument("--uion-scale", choices=("linear", "centered"), default="linear",
                   help="relative radiation scale: linear or separately linear below/above unity")
    p.add_argument(
        "--fesc-mode",
        choices=["deviation", "absolute"],
        default="deviation",
        help="bottom row: fractional deviation from each slab's own mean "
        "(default, isolates structure) or the raw escape fraction",
    )
    p.add_argument(
        "--fesc-smooth-cmpc",
        type=float,
        default=2.0,
        help="smoothing scale of the bottom-row escape-fraction field, in cMpc",
    )
    p.add_argument(
        "--fesc-split-cmpc",
        type=float,
        default=None,
        help="if set, split every bottom-row panel along its anti-diagonal: "
        "the upper-left half keeps --fesc-smooth-cmpc and the lower-right "
        "half uses this kernel instead, so the two scales sit side by side "
        "on the same slab (the diagonal is drawn and both scales labelled)",
    )
    p.add_argument(
        "--fesc-row-source",
        choices=["photon", "resid"],
        default="photon",
        help="photon: the photon-weighted ratio smooth(Nesc)/smooth(Nint), "
        "whose kernel-scale blobs are single bright halos and which carries no "
        "structure above its sampling null. resid: the number-weighted mean of "
        "the per-halo residual against f_esc(M), built by "
        "_diag/build_resid_maps.py, which does (see that script's null tests)",
    )
    p.add_argument(
        "--resid-min-halos",
        type=float,
        default=50.0,
        help="minimum Gaussian-weighted halo count for the residual row; "
        "0 removes the count cutoff but still masks pixels without any support",
    )
    p.add_argument(
        "--drop-fesc-row",
        action="store_true",
        help="render only the first three rows and omit the selected bottom row",
    )
    p.add_argument(
        "--font-scale",
        type=float,
        default=1.0,
        help="scale every annotation (panel labels, scale bar, colorbar label "
        "and ticks) relative to the sizes the paper figure has used so far",
    )
    p.add_argument(
        "--pad-bottom-in",
        type=float,
        default=0.04,
        help="extra white margin below the bottom row, in inches, on top of the "
        "0.035 in that every edge gets from bbox_inches='tight'",
    )
    p.add_argument(
        "--out-stem",
        default=None,
        help="output basename; defaults to fig00_showcase_slab_multiz, or that "
        "name with a _3row suffix when --drop-fesc-row is set",
    )
    args = p.parse_args()
    for limits, logarithmic in ((args.gas_limits, args.gas_scale == "log"),
                                (args.emissivity_limits, True)):
        if limits is not None:
            try:
                color_limits([], limits, log=logarithmic)
            except ValueError as exc:
                p.error(str(exc))
    if args.normalization_reference == "none" and args.emissivity_mode != "absolute":
        p.error("--normalization-reference none requires --emissivity-mode absolute")
    if args.resid_min_halos < 0:
        p.error("--resid-min-halos must be non-negative")
    if not np.isfinite(args.uion_smooth_cmpc) or args.uion_smooth_cmpc < 0:
        p.error("--uion-smooth-cmpc must be finite and non-negative")
    if args.bottom_row == "uion" and args.fesc_split_cmpc is not None:
        p.error("--fesc-split-cmpc requires --bottom-row escape")
    need_escape = not args.drop_fesc_row and args.bottom_row == "escape"

    cols = []
    for snap in args.snaps:
        print(f"[read] snap{snap:03d}", flush=True)
        with np.load(CACHE_DIR / f"showcase_slab_snap{snap:03d}_{args.variant}.npz") as c:
            npix = int(c["npix"])
            f = max(npix // args.npix_out, 1)
            grid_m_full = c["grid_m"]
            grid_mHI_full = c["grid_mHI"]
            grid_ne_full = c["grid_nesc"]
            grid_ni_full = c["grid_nint"]
            redshift = float(c["redshift"])
            boxsize = float(c["boxsize"])
            depth_cmpc = float(c["depth"]) / 1000.0 / HUBBLE
            geometry = {k: c[k].item() for k in ("boxsize", "z0", "depth", "axis")}
        box_cmpc = boxsize / 1000.0 / HUBBLE
        geometry["redshift"] = redshift
        box_means = None
        if args.normalization_reference == "box":
            box_means = load_box_means(snap, args.variant, geometry)
            np.testing.assert_allclose(box_means["hubble"], HUBBLE)
            print(f"[box means] snap{snap:03d}: {box_means}", flush=True)
        uion = None
        if not args.drop_fesc_row and args.bottom_row == "uion":
            if args.normalization_reference == "none":
                uion, radiation_z = load_absolute_uion(snap, geometry, HUBBLE, args.uion_smooth_cmpc)
            else:
                uion, radiation_z = load_relative_uion(
                    snap, geometry, HUBBLE, args.uion_smooth_cmpc,
                    reference_energy=box_means["ion_energy_per_voxel"] if box_means else None,
                )
            if abs(radiation_z - redshift) > 0.002:
                raise ValueError(f"Gas/radiation redshift mismatch at snap{snap:03d}")
            print(f"[uion] snap{snap:03d}, ren z={radiation_z:.6f}, "
                  f"p16/p50/p84={np.percentile(uion, [16, 50, 84])}", flush=True)
        source_pix = (
            np.isfinite(grid_ni_full)
            & np.isfinite(grid_ne_full)
            & (grid_ni_full > 0.0)
            & (grid_ne_full >= 0.0)
        )
        ix, iy = np.nonzero(source_pix)
        pix_full = box_cmpc / npix
        x_gal = (ix.astype(np.float32) + 0.5) * pix_full
        y_gal = (iy.astype(np.float32) + 0.5) * pix_full
        fesc_gal = (
            grid_ne_full[source_pix] / np.maximum(grid_ni_full[source_pix], 1e-30)
        ).astype(np.float32, copy=False)
        print(f"[points] snap{snap:03d}: {fesc_gal.size:,} unsmoothed source pixels", flush=True)

        grid_m = block_reduce(grid_m_full, f)
        grid_mHI = block_reduce(grid_mHI_full, f)
        grid_ne = block_reduce(grid_ne_full, f)
        grid_ni = block_reduce(grid_ni_full, f)
        n = grid_m.shape[0]
        pix_area = (box_cmpc / n) ** 2
        gas_slab_mean = float(grid_m.sum()) / (boxsize**2 * geometry["depth"])
        gas_reference = box_means["gas_density_code"] if box_means else gas_slab_mean
        mean_gas_mass_per_pixel = gas_reference * (boxsize / n)**2 * geometry["depth"]
        delta = np.where(grid_m > 0.0, grid_m / mean_gas_mass_per_pixel, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            xhi = np.where(grid_m > 0, grid_mHI / np.maximum(grid_m, 1e-30), np.nan)
        sig = max(2 * 2048 // args.npix_out, 1)
        # Volume density (s^-1 cMpc^-3), not a surface density: dividing by the
        # slab depth removes the dependence on the arbitrary slab thickness and
        # makes each pixel directly comparable to the global \dot n_esc(z).
        nesc_s = gaussian_filter(grid_ne, sig) / pix_area / depth_cmpc
        nesc_mean = float(np.nanmean(nesc_s))
        nesc_reference = box_means["escaped_emissivity"] if box_means else nesc_mean
        nesc_relative = None
        if args.emissivity_mode == "relative":
            nesc_relative, nesc_mean = relative_emissivity(nesc_s, nesc_reference)
        slab_fesc = np.nansum(grid_ne_full) / max(np.nansum(grid_ni_full), 1e-30)

        # Photon-weighted escape fraction, smoothed on a fixed *physical* scale.
        # The escape field is sparsely sampled (one value per source pixel, and
        # only 3-7% of pixels are occupied), so at small kernels it is shot
        # noise dominated.
        #
        # 2026-08-22: the justification that used to sit here, that the spread
        # narrows more slowly than Poisson and therefore reveals real
        # correlated structure, does NOT hold. A paired-shuffle null (move each
        # pixel's (nesc, nint) pair together to a random occupied position, so
        # only the spatial arrangement is destroyed) reproduces the same
        # shallow slope, because it comes from the clustering of the source
        # positions rather than from f_esc. Measured over 0.5-20 cMpc on snaps
        # 74/92/111/121, real/shuffled spread is 0.81-1.10 with mean 0.95 and
        # no trend with kernel, i.e. no excess structure at any scale, and 10
        # cMpc is no better than 2. Compare the ratio, never the slope.
        #
        # This does not contradict the environment result of fig22: that one
        # controls for halo mass, and this field does not, so a ~10% modulation
        # sits under a ~15% sampling floor here. See _diag/_diag_smooth_scan.py.
        def fesc_fields(smooth_cmpc: float):
            """Photon-weighted field, its deviation, and the resid field at one kernel."""
            sig_fesc = smooth_cmpc / (box_cmpc / n)
            ne_s = gaussian_filter(grid_ne, sig_fesc)
            ni_s = gaussian_filter(grid_ni, sig_fesc)
            ni_floor = 1e-6 * float(np.nanmax(ni_s))
            fesc_field = np.where(ni_s > ni_floor, ne_s / np.maximum(ni_s, 1e-30), np.nan)
            # Reference = this slab's own area-weighted level, so every panel is
            # centered on zero by construction and only structure survives.
            fesc_ref = float(np.nanmean(fesc_field))
            fesc_dev_field = 100.0 * (1.0 - fesc_field / max(fesc_ref, 1e-30))
            resid_field = None
            if args.fesc_row_source == "resid":
                rp = CACHE_DIR / f"residmap_snap{snap:03d}_{args.variant}.npz"
                with np.load(rp) as rc:
                    rsum = block_reduce(np.asarray(rc["grid_rsum"], float), f)
                    rcnt = block_reduce(np.asarray(rc["grid_cnt"], float), f)
                resid_field, n_kernel = smoothed_residual(
                    rsum, rcnt, sig_fesc, args.resid_min_halos
                )
                keep = np.isfinite(resid_field)
                print(f"[resid] snap{snap:03d} k={smooth_cmpc:g}: "
                      f"{np.nanstd(resid_field):.3f} pp sd, "
                      f"{int(rcnt.sum()):,} halos, "
                      f"{100.0 * (1.0 - keep.mean()):.2f}% of area masked "
                      f"(weighted count <{args.resid_min_halos:g} or no support)",
                      flush=True)
            return fesc_field, fesc_dev_field, fesc_ref, resid_field

        fesc_field = fesc_dev_field = resid_field = None
        fesc_ref = np.nan
        if need_escape:
            fesc_field, fesc_dev_field, fesc_ref, resid_field = fesc_fields(
                args.fesc_smooth_cmpc
            )
        if need_escape and args.fesc_split_cmpc is not None:
            # Anti-diagonal split. The array is plotted transposed with
            # origin="lower", so array index (ix, iy) lands at panel (x, y) and
            # the line ix + iy = n runs from the top-left corner to the
            # bottom-right one. ix + iy < n is the triangle touching the
            # bottom-left corner: keep the default kernel there, alternate
            # kernel in the upper-right triangle.
            f2, d2, r2, res2 = fesc_fields(args.fesc_split_cmpc)
            ii, jj = np.indices(fesc_field.shape)
            upper_right = (ii + jj) >= n
            fesc_field = np.where(upper_right, f2, fesc_field)
            fesc_dev_field = np.where(upper_right, d2, fesc_dev_field)
            if resid_field is not None:
                resid_field = np.where(upper_right, res2, resid_field)
            print(f"[split] snap{snap:03d}: lower-left {args.fesc_smooth_cmpc:g} cMpc, "
                  f"upper-right {args.fesc_split_cmpc:g} cMpc "
                  f"(dev sd {np.nanstd(np.where(upper_right, np.nan, fesc_dev_field)):.2f} "
                  f"vs {np.nanstd(np.where(upper_right, d2, np.nan)):.2f} pp)", flush=True)

        cols.append(
            {
                "z": redshift,
                "uion": uion,
                "xhi_global": global_neutral_fraction(redshift),
                "nesc_mean": nesc_mean,
                "nesc_reference": nesc_reference,
                "nesc_relative": nesc_relative,
                "gas_slab_mean": gas_slab_mean,
                "gas_reference": gas_reference,
                "box_means": box_means,
                "resid_field": resid_field,
                "delta": delta,
                "gas_density": comoving_gas_density(grid_m, boxsize, geometry["depth"], HUBBLE) / 1e9,
                "xhi": np.where(xhi > 0.0, xhi, np.nan),
                "nesc": np.where(nesc_s > 0, nesc_s, np.nan),
                "fesc_field": fesc_field,
                "fesc_dev_field": fesc_dev_field,
                "fesc_ref": fesc_ref,
                "x_gal": x_gal,
                "y_gal": y_gal,
                "fesc_gal": fesc_gal,
                "fesc_dev": 100.0 * (1.0 - fesc_gal / max(fesc_ref, 1e-30)),
                "slab_fesc": slab_fesc,
                "box": box_cmpc,
            }
        )

    fs = args.font_scale
    setup_style(fs)
    ncol = len(cols)
    nrow = 3 if args.drop_fesc_row else 4
    # Panels are square and pinned to panel_w, so the canvas has to lose exactly
    # one row's worth of height or the layout leaves a blank strip at the bottom.
    fig = plt.figure(figsize=(1.84 * ncol + 0.15, 7.0 * nrow / 4.0))
    fig_w, fig_h = fig.get_size_inches()
    left, panel_right, top = 0.012, 0.914, 0.978
    cbar_width = 0.009
    panel_w = (panel_right - left) / ncol
    panel_h = panel_w * fig_w / fig_h
    axes = np.empty((nrow, ncol), dtype=object)
    caxes = []
    for i in range(nrow):
        y0 = top - (i + 1) * panel_h
        for j in range(ncol):
            axes[i, j] = fig.add_axes([left + j * panel_w, y0, panel_w, panel_h])
        caxes.append(fig.add_axes([panel_right, y0, cbar_width, panel_h]))

    absolute_fields = args.normalization_reference == "none"
    gas_key = "gas_density" if absolute_fields else "delta"
    gas_label = (r"$\rho_{\rm gas}\ [10^9\,\mathrm{M}_{\odot}\,\mathrm{cMpc}^{-3}]$"
                 if absolute_fields else r"$\rho_{\rm gas}/\langle\rho_{\rm gas}\rangle$")
    gas_limits = color_limits([col[gas_key] for col in cols], args.gas_limits,
                              log=args.gas_scale == "log")
    gas_norm = (LogNorm if args.gas_scale == "log" else Normalize)(*gas_limits)
    gas_cmap = args.gas_palette
    if args.gas_palette == "BrBG_r":
        if args.gas_scale != "linear":
            p.error("--gas-palette BrBG_r requires --gas-scale linear")
        if not absolute_fields:
            gas_cmap = reference_colormap(args.gas_palette, gas_norm)

    emissivity_key = "nesc_relative" if args.emissivity_mode == "relative" else "nesc"
    emissivity_label = (
        r"$\dot n_{\rm esc}\, /\,\langle\dot n_{\rm esc}\rangle$"
        if args.emissivity_mode == "relative"
        else r"$\dot n_{\rm esc}\ [{\rm s^{-1}\,cMpc^{-3}}]$"
    )
    rows = [
        (
            gas_key,
            gas_norm,
            gas_cmap,
            gas_label,
        ),
        (
            emissivity_key,
            LogNorm(
                *color_limits(
                    [col[emissivity_key] for col in cols], args.emissivity_limits,
                    log=True, pct=(10.0, 99.5)
                )
            ),
            args.emissivity_palette,
            emissivity_label,
        ),
        (
            "xhi",
            LogNorm(*percentile_limits([col["xhi"] for col in cols], positive=True)),
            "viridis",
            r"$x_{\rm HI}$",
        ),
    ]
    for i, (key, norm, cmap, label) in enumerate(rows):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.12")
        for j, col in enumerate(cols):
            ax = axes[i, j]
            box = col["box"]
            im = ax.imshow(
                col[key].T,
                origin="lower",
                extent=(0, box, 0, box),
                norm=norm,
                cmap=cm,
                rasterized=True,
                interpolation="nearest",
            )
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.text(
                    0.5,
                    0.965,
                    f"z = {col['z']:.2f}",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    color="white",
                    fontsize=17.0 * fs,
                    fontfamily="DejaVu Sans",
                    fontweight="bold",
                    path_effects=TEXT_STROKE,
                )
            if key == "xhi":
                # Two significant figures either side of the overlap, so the
                # nearly-ionized columns do not both collapse onto "0.003".
                xg = col["xhi_global"]
                txt = f"{xg:.3f}" if xg >= 0.01 else f"{xg:.4f}"
                annotate_panel(ax, rf"$\bar{{x}}_{{\rm HI}} = {txt}$", fs)
            elif key == emissivity_key:
                # Smaller than the x_HI readout because this string is twice
                # as long and at 12.2 it spanned 96% of the panel width.
                shown_mean = col["nesc_reference"]
                mant, exp = f"{shown_mean:.1e}".split("e")
                mean_label = (
                    rf"$\langle\dot n_{{\rm esc}}\rangle = "
                    rf"{mant}\times10^{{{int(exp)}}}$"
                )
                annotate_panel(
                    ax,
                    mean_label,
                    fs,
                    size=9.8,
                )
        cb = fig.colorbar(im, cax=caxes[i])
        style_colorbar(cb, norm, label, scale=fs)

    if not args.drop_fesc_row and args.bottom_row == "uion":
        uion_unit = 1e56 if absolute_fields else 1.0
        if absolute_fields:
            uion_norm = Normalize(*percentile_limits([col["uion"] / uion_unit for col in cols], positive=True))
            uion_cmap = "RdBu_r"
            uion_label = r"$u_{\rm ion}\ [10^{56}\,\mathrm{erg}\,\mathrm{cMpc}^{-3}]$"
        else:
            if args.uion_scale == "centered":
                uion_norm = TwoSlopeNorm(vmin=0.03, vcenter=1.0, vmax=3.0)
                uion_cmap = "RdBu_r"
            else:
                uion_norm = Normalize(vmin=0.03, vmax=3.0)
                uion_cmap = reference_colormap("RdBu_r", uion_norm)
            uion_label = r"$u_{\rm ion}\, /\,\langle u_{\rm ion}\rangle$"
        for j, col in enumerate(cols):
            ax = axes[3, j]
            im = ax.imshow(col["uion"].T / uion_unit, origin="lower",
                           extent=(0, col["box"], 0, col["box"]),
                           norm=uion_norm, cmap=uion_cmap, rasterized=True,
                           interpolation="nearest")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]), ax.set_yticks([])
        cb = fig.colorbar(im, cax=caxes[3])
        style_colorbar(cb, uion_norm, uion_label, scale=fs)
        if not absolute_fields:
            if args.uion_scale == "centered":
                cb.set_ticks([0.1, 0.5, 1.0, 2.0, 3.0], labels=["0.1", "0.5", "1", "2", "3"])
            else:
                cb.set_ticks([0.5, 1.0, 1.5, 2.0, 2.5], labels=["0.5", "1", "1.5", "2", "2.5"])
        place_colorbar_label(cb)
    elif need_escape and args.fesc_row_source == "resid":
        fesc_key = "resid_field"
        lo, hi = percentile_limits(
            [col["resid_field"] for col in cols], pct=(2.0, 98.0)
        )
        span = max(abs(lo), abs(hi))
        fesc_norm = Normalize(-span, span)
        # Reversed relative to the photon row: there the plotted quantity is
        # 1 - f/<f>, so leaky is negative; here the residual itself is plotted
        # and leaky is positive. Red stays leaky in both.
        fesc_cmap = plt.get_cmap("RdBu_r")
        fesc_label = (
            r"$\langle f_{\rm esc}-\hat{f}(M_{\rm halo})\rangle\ [\%]$"
        )
        fesc_cm = fesc_cmap.copy()
        fesc_cm.set_bad("0.55")
        for j, col in enumerate(cols):
            ax = axes[3, j]
            im = ax.imshow(
                col[fesc_key].T,
                origin="lower",
                extent=(0, col["box"], 0, col["box"]),
                norm=fesc_norm,
                cmap=fesc_cm,
                rasterized=True,
                interpolation="nearest",
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]), ax.set_yticks([])
        cb = fig.colorbar(im, cax=caxes[3])
        style_colorbar(cb, fesc_norm, fesc_label, scale=fs)
    elif need_escape:
        if args.fesc_mode == "deviation":
            fesc_key = "fesc_dev_field"
            # Symmetric about zero so the diverging map reads as above/below mean.
            lo, hi = percentile_limits(
                [col["fesc_dev_field"] for col in cols], pct=(2.0, 98.0)
            )
            span = max(abs(lo), abs(hi))
            fesc_norm = Normalize(-span, span)
            fesc_cmap = plt.get_cmap("RdBu")  # red = above the slab mean (leakier)
            fesc_label = r"$100\,(1 - f_{\rm esc}/\langle f_{\rm esc}\rangle)$"
        else:
            fesc_key = "fesc_field"
            fesc_norm = Normalize(
                *percentile_limits([col["fesc_field"] for col in cols], pct=(2.0, 98.0))
            )
            fesc_cmap = plt.get_cmap("RdBu_r")
            fesc_label = r"$\langle f_{\rm esc}\rangle_{\dot N_{\rm int}}$"
        fesc_cm = fesc_cmap.copy()
        # Neutral gray, deliberately outside the diverging colormap, so regions with
        # no ionizing sources cannot be mistaken for a plotted value.
        fesc_cm.set_bad("0.55")
        for j, col in enumerate(cols):
            ax = axes[3, j]
            box = col["box"]
            im = ax.imshow(
                col[fesc_key].T,
                origin="lower",
                extent=(0, box, 0, box),
                norm=fesc_norm,
                cmap=fesc_cm,
                rasterized=True,
                interpolation="nearest",
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]), ax.set_yticks([])
        cb = fig.colorbar(im, cax=caxes[3])
        style_colorbar(cb, fesc_norm, fesc_label, scale=fs)

    # Identical colorbar x bounds let all labels share the largest tick clearance.
    label_x = max(cax.yaxis.label.get_position()[0] for cax in caxes)
    for cax in caxes:
        inset_colorbar_ticklabels(cax)
        cax.yaxis.set_label_coords(label_x, 0.5)

    if need_escape and args.fesc_split_cmpc is not None:
        for j, col in enumerate(cols):
            ax = axes[3, j]
            box = col["box"]
            ax.plot([0, box], [box, 0], color="black", lw=0.9 * fs, zorder=5)
            common = dict(
                transform=ax.transAxes, fontsize=9.0 * fs, color="white",
                fontfamily="DejaVu Sans", fontweight="bold",
                path_effects=TEXT_STROKE, zorder=6,
            )
            ax.text(0.04, 0.04, f"{args.fesc_smooth_cmpc:g} cMpc",
                    ha="left", va="bottom", **common)
            ax.text(0.96, 0.96, f"{args.fesc_split_cmpc:g} cMpc",
                    ha="right", va="top", **common)

    ax0 = axes[0, 0]
    box = cols[0]["box"]
    x0, y0 = 0.07 * box, 0.05 * box
    cap = 0.0045 * box
    # The label goes down first, left-aligned on where the bar would start, and
    # is pulled back inside the panel if it overhangs. Centering it on the bar
    # instead used to push its left half off the panel: the bar starts at 7% of
    # a 500 cMpc panel and its midpoint sits at 17%, while "100 cMpc" is about a
    # third of the panel wide, so the leading "1" landed on the white margin.
    bar_label = ax0.text(
        x0,
        y0 + 0.013 * box,
        "100 cMpc",
        color="white",
        ha="left",
        va="bottom",
        fontsize=10.7 * fs,
        fontfamily="DejaVu Sans",
        fontweight="bold",
        path_effects=TEXT_STROKE,
    )
    fit_inside(ax0, bar_label, box)
    # Then the bar, centered under the label rather than starting with it. The
    # label is wider than the 100 cMpc it annotates, so left-aligning both left
    # the bar hanging off to one side.
    fig.canvas.draw()
    bb = bar_label.get_window_extent(renderer=fig.canvas.get_renderer())
    bb = bb.transformed(ax0.transData.inverted())
    xc = 0.5 * (bb.x0 + bb.x1)
    for color, lw, z in (("0.12", 3.45, 10), ("white", 2.05, 11)):
        pad = cap if color == "0.12" else 0.0
        ax0.plot(
            [xc - 50.0 - pad, xc + 50.0 + pad],
            [y0, y0],
            color=color,
            lw=lw,
            solid_capstyle="butt",
            zorder=z,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = args.out_stem or (
        "fig00_showcase_slab_multiz_3row"
        if args.drop_fesc_row
        else "fig00_showcase_slab_multiz_split"
        if args.fesc_split_cmpc is not None
        else "fig00_showcase_slab_multiz"
    )
    if args.gas_scale == "linear" and args.out_stem is None:
        name += "_gas_linear"
        if args.gas_palette != "magma":
            name += "_diverging"
    if args.emissivity_mode == "relative" and args.out_stem is None:
        name += "_relative_emissivity"
    if args.normalization_reference == "box" and args.out_stem is None:
        name += "_box"
    if args.normalization_reference == "none" and args.out_stem is None:
        name += "_absolute"
    stem = OUT_DIR / name
    bbox = "tight"
    if args.pad_bottom_in > 0.0:
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        bbox = Bbox.from_extents(bb.x0 - 0.035, bb.y0 - 0.035 - args.pad_bottom_in,
                                 bb.x1 + 0.035, bb.y1 + 0.035)
    fig.savefig(f"{stem}.pdf", bbox_inches=bbox, pad_inches=0.035)
    fig.savefig(f"{stem}.png", dpi=250, bbox_inches=bbox, pad_inches=0.035)
    with open(f"{stem}_summary.txt", "w") as fh:
        fh.write(f"normalization_reference {args.normalization_reference}\n")
        fh.write(
            f"gas_scale {args.gas_scale}; "
            f"vmin {rows[0][1].vmin:.10g}; vmax {rows[0][1].vmax:.10g}; "
            f"palette {args.gas_palette}; norm {type(gas_norm).__name__}\n"
        )
        fh.write(
            "fesc_point_definition one non-empty native slab pixel per point, "
            "colored by unsmoothed <fesc>_Ndot_int = grid_nesc / grid_nint\n"
        )
        fh.write(
            "color_limits gas: "
            + ("fixed; " if args.gas_limits else "pooled 1st--99th percentiles; ")
            + "xHI: pooled 1st--99th percentiles; emissivity: "
            + ("fixed; " if args.emissivity_limits else "pooled 10th--99.5th percentiles; ")
            + ("uion: pooled 1st--99th percentiles; " if absolute_fields else "uion: fixed 0.03--3; ")
            + "log rows use positive finite values\n"
        )
        fh.write(
            f"emissivity_mode {args.emissivity_mode}; "
            f"vmin {rows[1][1].vmin:.10g}; vmax {rows[1][1].vmax:.10g}; "
            f"palette {args.emissivity_palette}; "
            "log normalization; annotation uses the selected reference mean\n"
        )
        fh.write("display_saturation snap z row area_fraction_below area_fraction_above\n")
        for snap, col in zip(args.snaps, cols):
            for key, norm, _, _ in rows[:2]:
                field = col[key]
                finite = np.isfinite(field)
                count = int(finite.sum())
                below = np.count_nonzero(finite & (field < norm.vmin)) / count if count else np.nan
                above = np.count_nonzero(finite & (field > norm.vmax)) / count if count else np.nan
                fh.write(f"display_saturation {snap:03d} {col['z']:.6f} {key} "
                         f"{below:.8f} {above:.8f}\n")
        if args.emissivity_mode == "relative":
            fh.write("emissivity_diagnostics snap z slab_mean_s-1_cMpc-3 reference_mean_s-1_cMpc-3 relative_mean\n")
            for snap, col in zip(args.snaps, cols):
                fh.write(f"emissivity {snap:03d} {col['z']:.6f} {col['nesc_mean']:.10e} "
                         f"{col['nesc_reference']:.10e} {col['nesc_relative'].mean():.10f}\n")
        else:
            fh.write("emissivity_diagnostics snap z slab_mean_s-1_cMpc-3 reference_mean_s-1_cMpc-3\n")
            for snap, col in zip(args.snaps, cols):
                fh.write(f"emissivity {snap:03d} {col['z']:.6f} {col['nesc_mean']:.10e} "
                         f"{col['nesc_reference']:.10e}\n")
        if absolute_fields:
            fh.write("gas_diagnostics snap z mean_Msun_cMpc-3; colorbar units 1e9 Msun/cMpc^3\n")
            for snap, col in zip(args.snaps, cols):
                fh.write(f"gas {snap:03d} {col['z']:.6f} {col['gas_density'].mean()*1e9:.10e}\n")
        else:
            fh.write("gas_diagnostics snap z slab_density_code reference_density_code slab_over_reference\n")
            for snap, col in zip(args.snaps, cols):
                fh.write(f"gas {snap:03d} {col['z']:.6f} {col['gas_slab_mean']:.10e} "
                         f"{col['gas_reference']:.10e} {col['gas_slab_mean']/col['gas_reference']:.10f}\n")
        if args.drop_fesc_row:
            fh.write("bottom_row dropped\n")
        elif args.bottom_row == "uion":
            if absolute_fields:
                fh.write(
                    f"bottom_row uion: absolute slab-averaged 13.6--100 eV energy density [erg/cMpc^3]; "
                    f"Gaussian sigma {args.uion_smooth_cmpc:g} cMpc; strictly linear color scale; "
                    f"colorbar units 1e56 erg/cMpc^3, limits {uion_norm.vmin:.10g}--{uion_norm.vmax:.10g}; "
                    "RdBu_r, no mean reference; no halo-count mask\n"
                )
            else:
                fh.write(
                    f"bottom_row uion: slab-averaged 13.6--100 eV energy density / {args.normalization_reference} mean; "
                    f"Gaussian sigma {args.uion_smooth_cmpc:g} cMpc; "
                    f"fixed color limits 0.03--3; normalization {type(uion_norm).__name__}; "
                    "RdBu_r neutral color at 1; no halo-count mask\n"
                )
        elif args.fesc_row_source == "resid":
            fh.write(
                f"fesc_row_mode resid (number-weighted mean of the per-halo "
                f"residual against fhat(M_halo), {args.fesc_smooth_cmpc:g} cMpc "
                f"kernel, pixels under {args.resid_min_halos:g} halos per kernel "
                f"masked)\n"
            )
        else:
            fh.write(
                f"fesc_row_mode {args.fesc_mode} (smoothed photon-weighted field, "
                f"{args.fesc_smooth_cmpc:g} cMpc kernel)\n"
            )
        if args.fesc_split_cmpc is not None:
            fh.write(
                f"fesc_row_split anti-diagonal: lower-left {args.fesc_smooth_cmpc:g} cMpc, "
                f"upper-right {args.fesc_split_cmpc:g} cMpc; field percentiles below "
                "mix both halves\n"
            )
        if need_escape:
            fh.write(
                "snap z slab_fesc_global fesc_ref_area n_fesc_points "
                "field_p16 field_p50 field_p84 dev_p16 dev_p50 dev_p84\n"
            )
        for snap, col in zip(args.snaps, cols) if need_escape else ():
            g16, g50, g84 = np.nanpercentile(col["fesc_field"], [16, 50, 84])
            d16, d50, d84 = np.nanpercentile(col["fesc_dev_field"], [16, 50, 84])
            fh.write(
                f"{snap:03d} {col['z']:.6f} {col['slab_fesc']:.6e} "
                f"{col['fesc_ref']:.6f} {col['fesc_gal'].size:d} "
                f"{g16:.4f} {g50:.4f} {g84:.4f} "
                f"{d16:.2f} {d50:.2f} {d84:.2f}\n"
            )
        if args.bottom_row == "uion" and not args.drop_fesc_row:
            fh.write("uion_diagnostics snap z mean p16 p50 p84 p84_over_p16\n")
            for snap, col in zip(args.snaps, cols):
                q16, q50, q84 = np.percentile(col["uion"], [16, 50, 84])
                fh.write(f"uion {snap:03d} {col['z']:.6f} {col['uion'].mean():.10e} "
                         f"{q16:.10e} {q50:.10e} {q84:.10e} {q84/q16:.8f}\n")
        if need_escape and args.fesc_row_source == "resid":
            fh.write("residual_diagnostics snap z masked_area_pct sd_pp p16_pp p50_pp p84_pp\n")
            for snap, col in zip(args.snaps, cols):
                field = col["resid_field"]
                pct = np.nanpercentile(field, [16, 50, 84])
                fh.write(
                    f"residual {snap:03d} {col['z']:.6f} "
                    f"{100.0 * np.mean(~np.isfinite(field)):.6f} "
                    f"{np.nanstd(field):.6f} "
                    + " ".join(f"{v:.6f}" for v in pct) + "\n"
                )
    # Keep the copy the paper actually compiles in step with the source,
    # as the other showcase scripts already do.
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        shutil.copy2(f"{stem}.{ext}", TEXT_FIG_DIR / f"{stem.name}.{ext}")
    shutil.copy2(f"{stem}_summary.txt", TEXT_FIG_DIR / f"{stem.name}_summary.txt")
    print(f"[saved] {stem}.pdf (and copied to text/fig)")


if __name__ == "__main__":
    main()
