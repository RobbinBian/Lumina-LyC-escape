#!/usr/bin/env python3
"""Neutral-island local escape showcase figure.

This companion to fig00_showcase_slab_multiz first selects one neutral-island
boundary patch from the z=5.23 slab cache, then zooms to a well-resolved
fesc source inside that same local environment.

Usage:
  python plot_showcase_neutral_island.py --snap 111
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_simpath  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import ConnectionPatch, Rectangle

try:
    from scipy.ndimage import gaussian_filter
except Exception:
    gaussian_filter = None

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "showcase_slab"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
DEFAULT_SIMPATH = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
)
DEFAULT_GASPATH = Path("/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots")
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# COLT ray-traced projections for the two zoom panels, written by
# code/pipeline/fig00b_projections.slurm.
RAYTRACE_DIR = Path("/home/yuanbian/orcd/pool/LyC/fig00b_proj/output")
# Bottom of the logarithmic x_HI colour ramp in the ray-traced panels.
RAYTRACE_XHI_FLOOR = 1.0e-4
# LyC photoionization cross-section at the Lyman limit, for tau = sigma * N_HI.
SIGMA_HI_LYC = 6.3e-18
# Quadrant layout of the zoom panels, clockwise from upper left.  Each entry is
# (key, label, colormap, log scale).  tau_LyC is the only one that directly sets
# the escape fraction, so it takes the upper-left slot and carries a tau = 1
# contour separating the transparent part of the halo from the opaque part.
QUADRANT_SPEC = (
    ("tau", r"$\log\,\tau_{\rm LyC}$", "magma", True),
    ("T", r"$\log\,T\ [{\rm K}]$", "inferno", True),
    ("Z", r"$\log\,Z/Z_\odot$", "viridis", True),
    ("xHeII", r"$x_{\rm HeII}$", "cividis", False),
)
HUBBLE = 0.6766
DEFAULT_OMEGA_M = 0.30964144
DEFAULT_OMEGA_L = 1.0 - DEFAULT_OMEGA_M
MSUN_G = 1.98847e33
PKPC_CM = 3.0856775814913673e21
PC_CM = 3.0856775814913673e18
PROTON_MASS_G = 1.67262192369e-24
MPC_CM = 3.0856775814913673e24
HYDROGEN_MASS_FRAC = 0.76
# EoS escape fraction, matching f_esc^ISM = 0.18 in the paper.  This was
# hardcoded to 0.1 here, which understated every quoted total escape
# fraction by a factor 1.8 relative to the text.
FESC_ISM = 0.18
H_ALPHA_ENERGY_ERG = 3.03e-12
ALPHA_HA_CASEB_1E4 = 1.17e-13
HALPHA_TO_HBETA_CASEB_1E4 = 2.86
TEXT_STROKE = [pe.Stroke(linewidth=2.25, foreground="0.12"), pe.Normal()]
# Per-target label offsets (fraction of the crop) so the two markers, which sit
# close together, do not collide: high goes up-left, low goes down-right.
# "high" sits against the top edge under the colorbar strip, so its label goes
# straight out to the left rather than up.
LABEL_PLACEMENT = {
    "high": (-0.014, 0.0, "right", "center"),
    "low": (0.019, 0.0, "left", "center"),
}


@dataclass(frozen=True)
class HaloChoice:
    label: str
    halo_index: int
    gid: int
    subhalo_id: int | None
    edgecolor: str


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.linewidth": 0.85,
            "savefig.dpi": 420,
        }
    )


def stroked_text(ax, *args, **kwargs):
    kwargs.setdefault("path_effects", TEXT_STROKE)
    return ax.text(*args, **kwargs)


# Colorbar footprint in figure units.  The three panels have different widths,
# so an axes-fraction loc would render three different bar lengths.
CBAR_W_FIG = 0.145
CBAR_H_FIG = 0.0125


def cbar_loc(ax, x0: float, y0: float) -> tuple[float, float, float, float]:
    """Axes-fraction loc that renders CBAR_W_FIG x CBAR_H_FIG in figure units."""
    pos = ax.get_position()
    return (x0, y0, CBAR_W_FIG / pos.width, CBAR_H_FIG / pos.height)


def add_hbar(ax, im, label, loc, color="white", ticksize=6.5, title_pad=4.2):
    # zorder 30 keeps the bar above the halo scatter without needing a backing
    # strip: the bar is opaque, so overlapping points fall behind it cleanly.
    cax = ax.inset_axes(loc, zorder=30)
    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(color)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=ticksize, colors=color, length=2.0, pad=1.0)
    cax.set_title(label, fontsize=ticksize + 0.5, color=color, pad=title_pad)
    for tick in cb.ax.get_xticklabels():
        tick.set_path_effects(TEXT_STROKE)
    cax.title.set_path_effects(TEXT_STROKE)
    return cb


def scale_bar(ax, x0, y0, length, label, color="white", lw=1.5):
    yrange = ax.get_ylim()[1] - ax.get_ylim()[0]
    tick = 0.020 * abs(yrange)
    ax.plot(
        [x0, x0 + length],
        [y0, y0],
        color="0.1",
        lw=lw + 1.5,
        solid_capstyle="butt",
        zorder=20,
        alpha=0.65,
    )
    ax.plot(
        [x0, x0],
        [y0 - 0.45 * tick, y0 + 0.45 * tick],
        color="0.1",
        lw=lw + 1.5,
        solid_capstyle="butt",
        zorder=20,
        alpha=0.65,
    )
    ax.plot(
        [x0 + length, x0 + length],
        [y0 - 0.45 * tick, y0 + 0.45 * tick],
        color="0.1",
        lw=lw + 1.5,
        solid_capstyle="butt",
        zorder=20,
        alpha=0.65,
    )
    ax.plot(
        [x0, x0 + length],
        [y0, y0],
        color=color,
        lw=lw,
        solid_capstyle="butt",
        zorder=21,
    )
    ax.plot(
        [x0, x0],
        [y0 - 0.45 * tick, y0 + 0.45 * tick],
        color=color,
        lw=lw,
        solid_capstyle="butt",
        zorder=21,
    )
    ax.plot(
        [x0 + length, x0 + length],
        [y0 - 0.45 * tick, y0 + 0.45 * tick],
        color=color,
        lw=lw,
        solid_capstyle="butt",
        zorder=21,
    )
    stroked_text(
        ax,
        x0 + 0.5 * length,
        y0 + 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
        label,
        color=color,
        ha="center",
        va="bottom",
        fontsize=8.2,
        zorder=22,
    )


def sci_label(value: float, precision: int = 2) -> str:
    if not np.isfinite(value) or value <= 0.0:
        return r"{\rm n/a}"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / (10.0**exponent)
    return rf"{mantissa:.{precision}f}\times10^{{{exponent:d}}}"


def crop_extent(arr: np.ndarray, box: float, bounds: tuple[float, float, float, float]):
    x0, x1, y0, y1 = bounds
    n = arr.shape[0]
    i0 = max(0, int(np.floor(x0 / box * n)))
    i1 = min(n, int(np.ceil(x1 / box * n)))
    j0 = max(0, int(np.floor(y0 / box * n)))
    j1 = min(n, int(np.ceil(y1 / box * n)))
    extent = (i0 / n * box, i1 / n * box, j0 / n * box, j1 / n * box)
    return arr[i0:i1, j0:j1], extent


def positive_limits(
    arrays: list[np.ndarray],
    pct: tuple[float, float] = (2.0, 98.0),
    fallback: tuple[float, float] = (1.0, 1.0e5),
) -> tuple[float, float]:
    vals = []
    for arr in arrays:
        v = np.asarray(arr, dtype=float)
        v = v[np.isfinite(v) & (v > 0.0)]
        if v.size:
            vals.append(v)
    if not vals:
        return fallback
    lo, hi = np.nanpercentile(np.concatenate(vals), pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return fallback
    return float(lo), float(hi)


def finite_limits(
    arrays: list[np.ndarray],
    pct: tuple[float, float] = (2.0, 98.0),
    fallback: tuple[float, float] = (5.0, 10.0),
) -> tuple[float, float]:
    vals = []
    for arr in arrays:
        v = np.asarray(arr, dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            vals.append(v)
    if not vals:
        return fallback
    lo, hi = np.nanpercentile(np.concatenate(vals), pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return fallback
    return float(lo), float(hi)


def smooth_positive_map(arr: np.ndarray, sigma_pixels: float) -> np.ndarray:
    sigma = float(sigma_pixels)
    if sigma <= 0.0 or gaussian_filter is None:
        return arr
    return gaussian_filter(arr, sigma=sigma, mode="constant", cval=0.0, truncate=3.0)


def neutral_excess_at_fixed_column(
    x_hi: np.ndarray,
    gas_column: np.ndarray,
    n_bins: int = 40,
    min_pixels: int = 50,
) -> np.ndarray:
    """Neutral fraction divided by its median at the same gas column.

    x_HI alone confounds two things: gas can be neutral because it is dense
    enough to self-shield, or because no ionizing source has reached it.
    Dividing by the median x_HI of all pixels at the same column density
    removes the density part, so what is left is the radiation field.  Values
    far above one mark gas that is far more neutral than its density warrants.
    """
    valid = np.isfinite(x_hi) & np.isfinite(gas_column) & (gas_column > 0.0) & (x_hi > 0.0)
    if not np.any(valid):
        return np.full_like(x_hi, np.nan, dtype=np.float64)

    log_n = np.full_like(gas_column, np.nan, dtype=np.float64)
    log_n[gas_column > 0.0] = np.log10(gas_column[gas_column > 0.0])
    edges = np.unique(np.nanpercentile(log_n[valid], np.linspace(0.0, 100.0, n_bins + 1)))
    index = np.digitize(log_n, edges) - 1

    median = np.full(edges.size, np.nan, dtype=np.float64)
    for b in range(edges.size):
        sel = valid & (index == b)
        if int(np.count_nonzero(sel)) > min_pixels:
            median[b] = float(np.median(x_hi[sel]))

    out = np.full_like(x_hi, np.nan, dtype=np.float64)
    use = valid & (index >= 0) & (index < edges.size)
    ref = median[np.clip(index[use], 0, edges.size - 1)]
    out[use] = np.divide(x_hi[use], ref, out=np.full(ref.shape, np.nan), where=ref > 0.0)
    return out


def raytrace_alpha(
    column: np.ndarray,
    f_cut: float = 1.0e-4,
    f_sat: float = 1.0,
    target: float = 0.2,
    rtol: float = 0.05,
    boost: float = 1.15,
    max_iter: int = 100,
) -> np.ndarray:
    """Log-stretched opacity from a column-density map.

    Ported from get_alpha() in astrosmith/colt-thesan-zooms
    candidates/repack/healpix/plot-images.py.  The dynamic range of a column
    density map spans many decades, so the opacity is a log stretch between
    f_cut * max and max, with f_cut tuned until the mean opacity lands on
    `target`.  That keeps the rendered filling factor the same from halo to
    halo instead of having it track whichever one happens to be denser.
    """
    finite = np.isfinite(column) & (column > 0.0)
    if not np.any(finite):
        return np.zeros_like(column, dtype=np.float64)
    peak = float(np.max(column[finite]))
    tmin, tmax = target * (1.0 - rtol), target * (1.0 + rtol)
    alpha = np.zeros_like(column, dtype=np.float64)
    prev = 0.0
    for _ in range(max_iter):
        scaled = np.where(finite, column / (peak * f_sat), f_cut)
        scaled = np.clip(scaled, f_cut, 1.0 if f_sat < 1.0 else None)
        alpha = 1.0 - np.log10(scaled) / np.log10(f_cut)
        mean = float(np.mean(alpha))
        if mean < tmin:
            f_cut /= boost
        elif mean > tmax:
            f_cut *= boost
        else:
            break
        if prev > 0.0 and abs(1.0 - prev / max(mean, 1e-30)) < 1.0e-3:
            break
        prev = mean
    return np.clip(alpha, 0.0, 1.0)


def raytrace_rgba_HI(
    x_hi: np.ndarray,
    alpha: np.ndarray,
    xhi_floor: float = RAYTRACE_XHI_FLOOR,
) -> np.ndarray:
    """Neutral-fraction colours at the given opacity.

    Ported from get_rgba_HI() in the same file.  Ionized gas reads blue,
    half-neutral gas green, fully neutral gas orange-red, and the opacity
    carries the gas column, so a single panel shows both where the gas is and
    whether the LyC has cleared it.

    Aaron's version ramps linearly in x_HI, which suits the THESAN-Zooms halos
    where much of the gas is neutral.  These two sit inside an ionized bubble
    with median x_HI of a few times 1e-3, so a linear ramp puts the whole panel
    at the blue end.  The ramp here is logarithmic between `xhi_floor` and 1.
    """
    z = np.clip(np.asarray(x_hi, dtype=np.float64), xhi_floor, 1.0)
    z = (np.log10(z) - np.log10(xhi_floor)) / (-np.log10(xhi_floor))
    rgba = np.zeros((z.shape[0], z.shape[1], 4), dtype=np.float64)
    rgba[:, :, 3] = np.clip(alpha, 0.0, 1.0)
    z0, zh, z1 = 0.0, 0.5, 1.0
    r0, rh, r1 = 0.1, 0.9, 1.0
    g0, gh, g1 = 0.9, 0.2, 0.9
    b0, bh, b1 = 1.0, 0.9, 0.1
    low = z < 0.5
    for channel, (c0, ch, c1) in enumerate(((r0, rh, r1), (g0, gh, g1), (b0, bh, b1))):
        rgba[low, channel] = c0 + (z[low] - z0) * (ch - c0) / (zh - z0)
        rgba[~low, channel] = c1 + (z[~low] - z1) * (ch - c1) / (zh - z1)
    return rgba


_CATALOG_GIDS: dict[tuple[int, str], np.ndarray] = {}


def read_catalog_row(snap: int, variant: str, gid: int, fields: tuple[str, ...]) -> dict[str, float] | None:
    """Look up one halo's catalog entry.  The gid column is sorted, so bisect it.

    The gid list is cached per (snap, variant) because it is ~30 million rows and
    both showcase halos come from the same file.
    """
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    if not path.exists():
        return None
    key = (int(snap), str(variant))
    if key not in _CATALOG_GIDS:
        with h5py.File(path, "r") as f:
            _CATALOG_GIDS[key] = np.asarray(f["gid"][:], dtype=np.int64)
    gids = _CATALOG_GIDS[key]
    i = int(np.searchsorted(gids, int(gid)))
    if i >= gids.size or int(gids[i]) != int(gid):
        return None
    with h5py.File(path, "r") as f:
        h = float(f.attrs.get("HubbleParam", HUBBLE))
        out = {"HubbleParam": h}
        for name in fields:
            if name in f:
                out[name] = float(f[name][i])
    return out


def build_quadrant_maps(
    *,
    snap: int,
    gid: int,
    projection_axis: int,
    camera: int | None = None,
    suffix: str = "_quad",
) -> dict[str, object]:
    """Read the four-field COLT projection used by the quadrant panels.

    COLT writes, per camera, the hydrogen column and three mass- or
    density-weighted averages along each ray.  tau_LyC is formed here because
    it is the product of two of them and is what actually gates the escape.
    """
    path = RAYTRACE_DIR / f"fig00b_proj_s{snap:03d}_g{gid}{suffix}.hdf5"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing quadrant projection {path}. Build it with "
            f"GIDS=\"{gid}\" SUFFIX={suffix} sbatch code/pipeline/fig00b_projections.slurm"
        )
    with h5py.File(path, "r") as f:
        directions = np.asarray(f["camera_directions"][:], dtype=np.float64)
        if camera is None:
            axis_unit = np.zeros(3)
            axis_unit[int(projection_axis)] = 1.0
            camera = int(np.argmax(np.abs(directions @ axis_unit)))
        n_h = np.asarray(f["proj_nH_sum"][camera], dtype=np.float64).T
        x_hi = np.asarray(f["proj_xHI_nH"][camera], dtype=np.float64).T
        temp = np.asarray(f["proj_T_mass"][camera], dtype=np.float64).T
        metal = np.asarray(f["proj_Z_mass"][camera], dtype=np.float64).T
        x_heii = np.asarray(f["proj_xHeII_nHe"][camera], dtype=np.float64).T
        image_radius_cm = float(f.attrs["image_radius"])
        proj_depth_cm = float(f.attrs["proj_depth"])
        z_out = float(f.attrs["z"])
    half_ckpc = image_radius_cm / PKPC_CM * (1.0 + z_out)
    # proj_nH_sum is the path-averaged density in cm^-3, so the column needs the
    # projection depth.  A handful of rays land exactly on a cell centre and come
    # back as inf/nan; drop them rather than let them set the colour scale.
    for arr in (n_h, x_hi, temp, metal, x_heii):
        arr[~np.isfinite(arr)] = np.nan
    n_h_column = n_h * proj_depth_cm
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = SIGMA_HI_LYC * x_hi * n_h_column
    return {
        "tau": tau,
        "x_HI": x_hi,
        "T": temp,
        "Z": metal / 0.0127,  # solar metallicity, Asplund et al. (2009)
        "xHeII": x_heii,
        "N_H": n_h_column,
        "extent": (-half_ckpc, half_ckpc, -half_ckpc, half_ckpc),
        "half_ckpc": float(half_ckpc),
        "camera": int(camera),
    }


def crop_maps_to_aspect(maps: dict[str, object], aspect: float) -> dict[str, object]:
    """Cut the square projection down to a width:height ratio, keeping the centre.

    Used when the zoom panel is a rectangle: cropping keeps the pixels square,
    whereas stretching a square image to fill would distort every structure in
    it.  The field of view narrows in the short direction, which is the honest
    trade for filling the panel.
    """
    if aspect <= 1.0:
        return maps
    out = dict(maps)
    x0, x1, y0, y1 = maps["extent"]
    sample = np.asarray(maps["tau"], dtype=np.float64)
    ny, nx = sample.shape
    new_ny = max(2, int(round(nx / aspect)))
    if new_ny >= ny:
        return maps
    j0 = (ny - new_ny) // 2
    for key in ("tau", "x_HI", "T", "Z", "xHeII", "N_H"):
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float64)[j0:j0 + new_ny, :]
    span_y = 0.5 * (y1 - y0) * new_ny / ny
    out["extent"] = (x0, x1, -span_y, span_y)
    out["half_ckpc_y"] = float(span_y)
    return out


def draw_quadrants(
    ax,
    maps: dict[str, object],
    norms: dict[str, object],
    tau_contour: bool = True,
    spec=None,
) -> None:
    """Draw four fields into the four quadrants of one panel.

    `spec` is a sequence of (key, label, cmap, use_log), clockwise from upper
    left; it defaults to QUADRANT_SPEC so callers that want a different set of
    fields can pass their own without touching the default figure.
    """
    spec = QUADRANT_SPEC if spec is None else spec
    extent = maps["extent"]
    sample = np.asarray(maps[spec[0][0]], dtype=np.float64)
    ny, nx = sample.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = 0.5 * ny, 0.5 * nx
    masks = (
        (yy >= cy) & (xx < cx),
        (yy >= cy) & (xx >= cx),
        (yy < cy) & (xx < cx),
        (yy < cy) & (xx >= cx),
    )
    for (key, _label, cmap_name, use_log), mask in zip(spec, masks):
        data = np.asarray(maps[key], dtype=np.float64).copy()
        if use_log:
            with np.errstate(invalid="ignore", divide="ignore"):
                data = np.where(data > 0.0, np.log10(data), np.nan)
        data = np.where(mask, data, np.nan)
        cmap = plt.get_cmap(cmap_name).copy()
        # Fully transparent, not a dark colour: the four quadrants are four
        # imshow calls over the same extent, so an opaque "bad" colour would let
        # each one paint over the previous three.
        cmap.set_bad(color=(0.0, 0.0, 0.0, 0.0))
        ax.imshow(
            data,
            origin="lower",
            extent=extent,
            norm=norms[key],
            cmap=cmap,
            interpolation="nearest",
            aspect="auto",
            rasterized=True,
        )
    # tau = 1 divides the halo into the part LyC can leave and the part it cannot
    if tau_contour:
        tau = np.asarray(maps["tau"], dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_tau = np.where(tau > 0.0, np.log10(tau), np.nan)
        gx = np.linspace(extent[0], extent[1], log_tau.shape[1])
        gy = np.linspace(extent[2], extent[3], log_tau.shape[0])
        ax.contour(
            gx, gy, np.nan_to_num(log_tau, nan=-99.0), levels=[0.0],
            colors="white", linewidths=0.7, alpha=0.75,
        )
    for frac in (0.0,):
        ax.axhline(frac, color="white", lw=0.5, alpha=0.45)
        ax.axvline(frac, color="white", lw=0.5, alpha=0.45)


def build_raytrace_projection_map(
    *,
    snap: int,
    gid: int,
    projection_axis: int,
    camera: int | None = None,
    alpha_target: float = 0.2,
    suffix: str = "",
) -> dict[str, object]:
    """Read one halo's COLT ray-traced projection.

    The file is written by code/pipeline/fig00b_projections.slurm, which runs
    COLT's `!projections` module on a freshly built IC for this halo.  It holds
    proj_nH_sum (H column density per ray) and proj_xHI_nH (n_H-weighted
    neutral fraction) for eight cameras.  Unlike the SPH-kernel maps this
    replaces, the sightline integral is the same ray tracing COLT uses for the
    escape fractions themselves, so the panels and f_esc come from one calculation.

    By default the camera closest to the slab projection axis is used, so the
    zoom panels look along the same direction as the panels above them.
    """
    path = RAYTRACE_DIR / f"fig00b_proj_s{snap:03d}_g{gid}{suffix}.hdf5"
    if not path.exists():
        shown = suffix if suffix else "(empty)"
        raise FileNotFoundError(
            f"Missing ray-traced projection {path}. Build it with "
            f"SUFFIX={shown} sbatch code/pipeline/fig00b_projections.slurm"
        )
    with h5py.File(path, "r") as f:
        directions = np.asarray(f["camera_directions"][:], dtype=np.float64)
        if camera is None:
            axis_unit = np.zeros(3)
            axis_unit[int(projection_axis)] = 1.0
            camera = int(np.argmax(np.abs(directions @ axis_unit)))
        n_h = np.asarray(f["proj_nH_sum"][camera], dtype=np.float64)
        x_hi = np.asarray(f["proj_xHI_nH"][camera], dtype=np.float64)
        image_radius_cm = float(f.attrs["image_radius"])
        z_out = float(f.attrs["z"])
        n_cameras = int(f.attrs["n_cameras"])
        cos_axis = float(abs(directions[camera][int(projection_axis)]))

    # COLT writes images as [x, y]; imshow wants row = y.
    n_h = n_h.T
    x_hi = x_hi.T
    alpha = raytrace_alpha(n_h, target=alpha_target)
    half_ckpc = image_radius_cm / PKPC_CM * (1.0 + z_out)
    finite = np.isfinite(n_h) & (n_h > 0.0)
    return {
        "rgba": raytrace_rgba_HI(x_hi, alpha),
        "x_hi": x_hi,
        "n_h": n_h,
        "alpha": alpha,
        "extent": (-half_ckpc, half_ckpc, -half_ckpc, half_ckpc),
        "camera": int(camera),
        "n_cameras": n_cameras,
        "cos_axis": cos_axis,
        "half_ckpc": float(half_ckpc),
        "nh_med": float(np.nanmedian(n_h[finite])) if np.any(finite) else np.nan,
        "nh_max": float(np.nanmax(n_h[finite])) if np.any(finite) else np.nan,
        "xhi_med": float(np.nanmedian(x_hi[finite])) if np.any(finite) else np.nan,
        "alpha_mean": float(np.mean(alpha)),
    }


def adaptive_particle_deposit(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    *,
    half_width: float,
    npix: int,
    min_sigma_pixels: float,
    neighbor_count: int = 20,
    max_sigma_pixels: float = 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deposit particle weights onto a projected grid with local adaptive kernels."""
    n = int(npix)
    image = np.zeros((n, n), dtype=np.float64)
    width = 2.0 * float(half_width)
    pixel = width / n
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    good = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(weights)
        & (weights > 0.0)
        & (np.abs(x) <= half_width)
        & (np.abs(y) <= half_width)
    )
    if not np.any(good):
        return image, np.empty(0, dtype=np.float64)

    x = x[good]
    y = y[good]
    weights = weights[good]
    if x.size >= 30_000 and gaussian_filter is not None:
        edges = np.linspace(-half_width, half_width, n + 1)
        hist, _, _ = np.histogram2d(x, y, bins=(edges, edges), weights=weights)
        sigma = max(0.6, float(min_sigma_pixels))
        return smooth_positive_map(hist, sigma), np.full(x.size, sigma, dtype=np.float64)

    px = (x + half_width) / pixel - 0.5
    py = (y + half_width) / pixel - 0.5
    min_sigma = max(0.55, float(min_sigma_pixels))
    sigma = np.full(x.size, min_sigma, dtype=np.float64)
    if cKDTree is not None and x.size > 4:
        k = min(max(2, int(neighbor_count)), x.size - 1)
        try:
            distances = cKDTree(np.column_stack([x, y])).query(
                np.column_stack([x, y]), k=k + 1, workers=-1
            )[0]
        except TypeError:
            distances = cKDTree(np.column_stack([x, y])).query(
                np.column_stack([x, y]), k=k + 1
            )[0]
        local_sigma = 0.38 * distances[:, -1] / max(pixel, 1e-30)
        sigma = np.maximum(sigma, local_sigma)
    sigma = np.clip(sigma, min_sigma, float(max_sigma_pixels))

    for xi, yi, wi, si in zip(px, py, weights, sigma):
        radius = max(1, int(np.ceil(3.0 * si)))
        ix0 = max(0, int(np.floor(xi - radius)))
        ix1 = min(n - 1, int(np.ceil(xi + radius)))
        iy0 = max(0, int(np.floor(yi - radius)))
        iy1 = min(n - 1, int(np.ceil(yi + radius)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        gx = np.arange(ix0, ix1 + 1, dtype=np.float64)
        gy = np.arange(iy0, iy1 + 1, dtype=np.float64)
        kernel = np.exp(
            -0.5
            * (
                ((gx[:, None] - xi) / si) ** 2
                + ((gy[None, :] - yi) / si) ** 2
            )
        )
        ksum = float(np.sum(kernel))
        if ksum > 0.0:
            image[ix0 : ix1 + 1, iy0 : iy1 + 1] += wi * kernel / ksum
    return image, sigma


def cosmic_time_from_scale_factor_gyr(
    a: np.ndarray | float,
    *,
    omega_m: float,
    omega_l: float,
    h: float,
) -> np.ndarray:
    aa = np.clip(np.asarray(a, dtype=np.float64), 1e-8, 1.0)
    hubble_time_gyr = 9.778 / h
    if omega_l <= 0.0:
        out = 2.0 / (3.0 * np.sqrt(omega_m)) * hubble_time_gyr * aa**1.5
    else:
        prefactor = 2.0 / (3.0 * np.sqrt(omega_l))
        arg = np.sqrt(omega_l / omega_m) * aa**1.5
        out = hubble_time_gyr * prefactor * np.arcsinh(arg)
    return np.asarray(out, dtype=np.float64)


def set_log_cbar_ticks(cb, norm: LogNorm) -> None:
    lo = int(np.floor(np.log10(norm.vmin)))
    hi = int(np.ceil(np.log10(norm.vmax)))
    powers = np.arange(lo, hi + 1)
    ticks = 10.0**powers
    ticks = ticks[(ticks >= norm.vmin) & (ticks <= norm.vmax)]
    if ticks.size > 4:
        ticks = ticks[:: max(1, int(np.ceil(ticks.size / 4)))]
    cb.set_ticks(ticks)
    cb.set_ticklabels([rf"$10^{{{int(np.log10(t))}}}$" for t in ticks])
    for tick in cb.ax.get_xticklabels():
        tick.set_path_effects(TEXT_STROKE)


def resolve_halo_index(
    gid: int,
    local_x: np.ndarray,
    local_y: np.ndarray,
    island_origin: tuple[float, float],
    snap: int,
    *,
    tol_cmpc: float = 1e-3,
) -> int:
    """Row of the halos array matching `gid`, found by position rather than trusted.

    `win_island_halos` stores no gid column, only (lx, ly, M200, ...), and its
    row order shifts whenever the catalog it was built from gains or loses
    halos elsewhere in the box (e.g. an ongoing merge campaign). A row index
    calibrated against one cache vintage silently points at the wrong halo
    once a fresh cache is built from an updated catalog -- exactly what
    happened when a 2026-08-27 rebuild added 1,635 halos to this island and
    shifted "gid 66258" from row 30 to row 31. Look it up by its stable
    global position instead, and fail loudly rather than plot the wrong halo.
    """
    with h5py.File(Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5", "r") as f:
        gpos = np.asarray(f["Group/GroupPos"][gid], dtype=np.float64)
    target_x = (gpos[0] - island_origin[0]) / 1000.0 / HUBBLE
    target_y = (gpos[1] - island_origin[1]) / 1000.0 / HUBBLE
    dist = np.hypot(local_x - target_x, local_y - target_y)
    idx = int(np.argmin(dist))
    if dist[idx] > tol_cmpc:
        raise RuntimeError(
            f"gid {gid}: nearest halo in the window sits {dist[idx]:.4f} cMpc "
            f"away (tol {tol_cmpc}); it may have fallen outside this window "
            "or the window/catalog do not match"
        )
    return idx


def zoom_bounds(
    x: float,
    y: float,
    *,
    size: float,
    island_size: float,
) -> tuple[float, float, float, float]:
    x0 = float(np.clip(x - 0.5 * size, 0.0, island_size - size))
    y0 = float(np.clip(y - 0.5 * size, 0.0, island_size - size))
    return (x0, x0 + size, y0, y0 + size)


def column_density(mhi_code: np.ndarray, pix_cmpc: float, z: float) -> np.ndarray:
    """H I column density [cm^-2] from per-pixel H I gas mass in 1e10 Msun/h.

    Unlike the slab-averaged volume density this does not depend on the
    projection depth, so windows of different depth share one scale.
    """
    area_pcm2 = (pix_cmpc * MPC_CM / (1.0 + z)) ** 2
    mhi_g = mhi_code * 1e10 / HUBBLE * MSUN_G * HYDROGEN_MASS_FRAC
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mhi_code > 0.0, mhi_g / (PROTON_MASS_G * area_pcm2), np.nan)


def load_window(c, name: str, *, boxsize: float, global_depth: float, global_z0: float):
    """One high-resolution window of the slab cache, or None if it is absent.

    meta is [cx, cy, size, npix] in old caches and gains [depth, zc] (both in
    ckpc/h) in caches built with per-window depths.
    """
    key = f"win_{name}_m"
    if key not in c.files:
        return None
    meta = np.asarray(c[f"win_{name}_meta"], dtype=np.float64)
    cx, cy, size, npix = meta[:4]
    depth = float(meta[4]) if meta.size > 4 else global_depth
    zc = float(meta[5]) if meta.size > 5 else global_z0
    return {
        "name": name,
        "m": c[key].astype(np.float64),
        "mHI": c[f"win_{name}_mHI"].astype(np.float64),
        "halos": c[f"win_{name}_halos"].astype(np.float64),
        "origin": (cx - 0.5 * size, cy - 0.5 * size),
        "size_cmpc": size / 1000.0 / HUBBLE,
        "pix_cmpc": size / 1000.0 / HUBBLE / int(npix),
        "depth_cmpc": depth / 1000.0 / HUBBLE,
        "zc": zc,
        "boxsize": boxsize,
    }


def window_offset_cmpc(win: dict, ref: dict) -> tuple[float, float]:
    """Offset that maps `win`-local cMpc coordinates into `ref`-local ones.

    Both origins are in-plane ckpc/h in the same global frame, so the offset
    is their periodic difference.
    """
    box = win["boxsize"]
    dx = np.mod(win["origin"][0] - ref["origin"][0] + 0.5 * box, box) - 0.5 * box
    dy = np.mod(win["origin"][1] - ref["origin"][1] + 0.5 * box, box) - 0.5 * box
    return float(dx) / 1000.0 / HUBBLE, float(dy) / 1000.0 / HUBBLE


def draw_tau_contour(ax, col: np.ndarray, extent, **kw):
    """tau_912 = 1 contour of a column-density map indexed [ix, iy]."""
    nx, ny = col.shape
    xs = extent[0] + (np.arange(nx) + 0.5) * (extent[1] - extent[0]) / nx
    ys = extent[2] + (np.arange(ny) + 0.5) * (extent[3] - extent[2]) / ny
    field = np.where(np.isfinite(col), col, 0.0)
    # Contour a lightly smoothed field: at native resolution the tau = 1 line
    # shatters into pixel-scale loops in the ionized regions.
    sig = float(kw.pop("smooth_pixels", 2.0))
    if sig > 0.0 and gaussian_filter is not None:
        field = gaussian_filter(field, sigma=sig, mode="nearest")
    return ax.contour(
        xs,
        ys,
        field.T,
        levels=[1.0 / SIGMA_HI_LYC],
        colors=kw.pop("colors", "white"),
        linewidths=kw.pop("linewidths", 0.35),
        alpha=kw.pop("alpha", 0.75),
        zorder=kw.pop("zorder", 12),
    )


def draw_halo_points(
    ax,
    *,
    local_x: np.ndarray,
    local_y: np.ndarray,
    fesc: np.ndarray,
    nesc: np.ndarray,
    mask: np.ndarray,
    cmap,
    norm,
    max_points: int,
    color_by: str = "source",
):
    """Draw the halo population of the patch.

    color_by="source" gives every halo the same colour and lets size carry the
    escaped photon rate, so the panel shows where the ionizing sources sit.
    color_by="fesc" colours them by escape fraction instead; measured in this
    patch, f_esc has no spatial organisation (the residual at fixed halo mass
    correlates with local x_HI at r = +0.03), so that encoding invites the
    reader to look for a pattern that is not there.
    """
    keep = np.flatnonzero(mask)
    if keep.size > max_points:
        keep = keep[np.argsort(nesc[keep])[-max_points:]]
    log_nesc = np.log10(np.maximum(nesc[keep], 1.0))
    sizes = 3.5 + 13.0 * np.clip((log_nesc - 50.0) / 4.0, 0.0, 1.0) ** 1.35
    if color_by == "fesc":
        return ax.scatter(
            local_x[keep],
            local_y[keep],
            c=np.clip(fesc[keep], 0.0, 1.0),
            s=sizes,
            cmap=cmap,
            norm=norm,
            linewidths=0.16,
            edgecolors="black",
            alpha=0.82,
            zorder=10,
            rasterized=True,
        )
    return ax.scatter(
        local_x[keep],
        local_y[keep],
        c="#e9f2ff",
        s=sizes,
        linewidths=0.16,
        edgecolors="#0b1220",
        alpha=0.85,
        zorder=10,
        rasterized=True,
    )


def minimal_image(delta: np.ndarray, box: float) -> np.ndarray:
    return delta - box * np.round(delta / box)


def h5_read_first(
    candidates: list[tuple[Path, str]],
    *,
    slc=slice(None),
    description: str,
) -> np.ndarray:
    errors: list[str] = []
    for path, dataset in candidates:
        try:
            with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
                if dataset in handle:
                    return np.asarray(handle[dataset][slc])
                errors.append(f"{path}: missing {dataset}")
        except (FileNotFoundError, PermissionError, OSError) as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    tried = "\n  ".join(errors)
    raise RuntimeError(f"Could not read {description}. Tried:\n  {tried}")


def read_sim_meta(snap: int, simpath: Path) -> dict[str, float]:
    candidates = [
        simpath / f"snap_{snap:03d}.hdf5",
        simpath / "PartType4" / f"PartType4_{snap:03d}.hdf5",
        simpath / f"fof_subhalo_tab_{snap:03d}.hdf5",
    ]
    errors: list[str] = []
    for path in candidates:
        try:
            with h5py.File(path, "r", rdcc_nbytes=32 * 1024 * 1024) as handle:
                if "Header" not in handle:
                    errors.append(f"{path}: missing Header")
                    continue
                header = handle["Header"].attrs
                params = handle["Parameters"].attrs if "Parameters" in handle else {}
                box_code = float(header["BoxSize"])
                h = float(params.get("HubbleParam", HUBBLE))
                int_scale = float(header.get("IntToCoordFactor", box_code / (2**32)))
                return {
                    "box_code": box_code,
                    "box_ckpc": box_code / h,
                    "h": h,
                    "omega_m": float(params.get("Omega0", header.get("Omega0", DEFAULT_OMEGA_M))),
                    "omega_l": float(
                        params.get("OmegaLambda", header.get("OmegaLambda", DEFAULT_OMEGA_L))
                    ),
                    "int_scale": int_scale,
                    "coord_factor_ckpc": int_scale / h,
                    "mass_unit_msun": 1.0e10 / h,
                }
        except (FileNotFoundError, PermissionError, OSError) as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    tried = "\n  ".join(errors)
    raise RuntimeError(f"Could not read snapshot metadata for snap {snap:03d}. Tried:\n  {tried}")


def read_groupcat_row(simpath: Path, snap: int, group: str, field: str, row: int) -> np.ndarray:
    return h5_read_first(
        [
            (simpath / f"fof_subhalo_tab_{snap:03d}.hdf5", f"{group}/{field}"),
            (simpath / group / field / f"{field}_{snap:03d}.hdf5", field),
        ],
        slc=int(row),
        description=f"{group}/{field}[{row}]",
    )


def read_parttype4_field(simpath: Path, snap: int, field: str, start: int, count: int) -> np.ndarray:
    if count <= 0:
        return np.empty(0)
    slc = slice(int(start), int(start + count))
    return h5_read_first(
        [
            (simpath / "PartType4" / f"{field}_{snap:03d}.hdf5", field),
            (simpath / "PartType4" / f"PartType4_{snap:03d}.hdf5", f"PartType4/{field}"),
            (simpath / "PartType4" / f"PartType4_{snap:03d}.hdf5", field),
            (simpath / f"snap_{snap:03d}.hdf5", f"PartType4/{field}"),
        ],
        slc=slc,
        description=f"PartType4/{field}[{start}:{start + count}]",
    )


def read_parttype0_field(gaspath: Path, snap: int, field: str, start: int, count: int) -> np.ndarray:
    if count <= 0:
        return np.empty(0)
    slc = slice(int(start), int(start + count))
    return h5_read_first(
        [
            (gaspath / "PartType0" / f"{field}_{snap:03d}.hdf5", field),
            (gaspath / "PartType0" / field / f"{field}_{snap:03d}.hdf5", field),
            (gaspath / "PartType0" / f"PartType0_{snap:03d}.hdf5", f"PartType0/{field}"),
            (gaspath / f"snap_{snap:03d}.hdf5", f"PartType0/{field}"),
        ],
        slc=slc,
        description=f"PartType0/{field}[{start}:{start + count}]",
    )


def build_halpha_surface_brightness_map(
    *,
    snap: int,
    simpath: Path,
    gaspath: Path,
    gid: int,
    subhalo_id: int | None,
    z: float,
    expected_m200_code: float,
    fov_ckpc: float,
    npix: int,
    projection_axis: int,
    smooth_pixels: float,
    gas_max_sigma_pixels: float,
) -> dict[str, object]:
    meta = read_sim_meta(snap, simpath)
    group_m200 = float(read_groupcat_row(simpath, snap, "Group", "Group_M_Crit200", gid))
    rel = abs(group_m200 - expected_m200_code) / max(abs(expected_m200_code), 1e-30)
    if rel > 0.05:
        raise RuntimeError(
            f"{simpath} group catalog does not match the slab cache for gid {gid}: "
            f"Group_M_Crit200={group_m200:.6e}, slab/catalog value={expected_m200_code:.6e}."
        )

    if subhalo_id is not None and subhalo_id >= 0:
        offset_type = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloOffsetType", int(subhalo_id)),
            dtype=np.int64,
        )
        len_type = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloLenType", int(subhalo_id)),
            dtype=np.int64,
        )
        center_code = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloPos", int(subhalo_id)),
            dtype=np.float64,
        )
        target_desc = f"gid {gid} / subhalo {subhalo_id}"
    else:
        offset_type = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupOffsetType", gid),
            dtype=np.int64,
        )
        len_type = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupLenType", gid),
            dtype=np.int64,
        )
        center_code = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupPos", gid),
            dtype=np.float64,
        )
        target_desc = f"gid {gid}"

    gas_offset = int(offset_type[0])
    gas_len = int(len_type[0])
    if gas_len <= 0:
        raise RuntimeError(f"{target_desc} has no PartType0 particles in the requested catalog.")

    coords = read_parttype0_field(gaspath, snap, "IntCoordinates", gas_offset, gas_len).astype(np.float64)
    mass = read_parttype0_field(gaspath, snap, "Masses", gas_offset, gas_len).astype(np.float64)
    density = read_parttype0_field(gaspath, snap, "Density", gas_offset, gas_len).astype(np.float64)
    xhii = read_parttype0_field(gaspath, snap, "HII_Fraction", gas_offset, gas_len).astype(np.float64)

    coords_ckpc = coords * meta["coord_factor_ckpc"]
    center_ckpc = (center_code % meta["box_code"]) / meta["h"]
    delta = minimal_image(coords_ckpc - center_ckpc[None, :], meta["box_ckpc"])
    mass_g = mass * meta["mass_unit_msun"] * MSUN_G
    rho_g_cm3 = density * 1.0e10 * meta["h"] ** 2 * (1.0 + z) ** 3 * MSUN_G / (PKPC_CM**3)
    xhii = np.clip(xhii, 0.0, 1.0)
    good = (
        np.all(np.isfinite(delta), axis=1)
        & np.isfinite(mass_g)
        & (mass_g > 0.0)
        & np.isfinite(rho_g_cm3)
        & (rho_g_cm3 > 0.0)
        & np.isfinite(xhii)
    )
    if not np.any(good):
        raise RuntimeError(f"{target_desc} has no finite gas particles for Halpha projection.")

    delta = delta[good]
    mass_g = mass_g[good]
    rho_g_cm3 = rho_g_cm3[good]
    xhii = xhii[good]
    n_h = HYDROGEN_MASS_FRAC * rho_g_cm3 / PROTON_MASS_G
    n_p = xhii * n_h
    volume_cm3 = mass_g / rho_g_cm3
    lum_ha = ALPHA_HA_CASEB_1E4 * H_ALPHA_ENERGY_ERG * n_p**2 * volume_cm3
    lum_ha = np.where(np.isfinite(lum_ha) & (lum_ha > 0.0), lum_ha, 0.0)
    if np.sum(lum_ha) > 0.0:
        delta = delta - np.average(delta, axis=0, weights=lum_ha)

    axes = [ax for ax in (0, 1, 2) if ax != projection_axis]
    half = 0.5 * float(fov_ckpc)
    keep = (
        (np.abs(delta[:, axes[0]]) <= half)
        & (np.abs(delta[:, axes[1]]) <= half)
    )
    if not np.any(keep):
        raise RuntimeError(f"{target_desc} has no gas particles inside the {fov_ckpc:.1f} ckpc zoom.")

    x = delta[keep, axes[0]]
    y = delta[keep, axes[1]]
    weights = lum_ha[keep]
    hist, kernel_sigma = adaptive_particle_deposit(
        x,
        y,
        weights,
        half_width=half,
        npix=int(npix),
        min_sigma_pixels=float(smooth_pixels),
        neighbor_count=8,
        max_sigma_pixels=float(gas_max_sigma_pixels),
    )
    pixel_pc = (float(fov_ckpc) / int(npix)) / (1.0 + z) * 1000.0
    sb_ha = hist / max(pixel_pc**2, 1e-30)
    sb_hb = sb_ha / HALPHA_TO_HBETA_CASEB_1E4
    log_sb_ha = np.full_like(sb_ha, np.nan, dtype=np.float64)
    mask = sb_ha > 0.0
    log_sb_ha[mask] = np.log10(sb_ha[mask])
    log_sb_hb = np.full_like(sb_hb, np.nan, dtype=np.float64)
    mask_hb = sb_hb > 0.0
    log_sb_hb[mask_hb] = np.log10(sb_hb[mask_hb])
    return {
        "log_sb_ha": log_sb_ha,
        "log_sb_hb": log_sb_hb,
        "extent": (-half, half, -half, half),
        "n_gas_total": int(good.sum()),
        "n_gas_plot": int(keep.sum()),
        "gas_mass_plot": float(np.sum(mass_g[keep]) / MSUN_G),
        "halpha_lum_total": float(np.sum(lum_ha)),
        "halpha_lum_plot": float(np.sum(weights)),
        "smooth_pixels": float(smooth_pixels),
        "gas_max_sigma_pixels": float(gas_max_sigma_pixels),
        "kernel_sigma_med": float(np.nanmedian(kernel_sigma)) if kernel_sigma.size else np.nan,
        "kernel_sigma_p95": float(np.nanpercentile(kernel_sigma, 95.0)) if kernel_sigma.size else np.nan,
        "ionized_mass_frac_plot": float(np.sum(mass_g[keep] * xhii[keep]) / np.sum(mass_g[keep])),
        "sbha_log_med": float(np.nanmedian(log_sb_ha[mask])) if np.any(mask) else np.nan,
        "sbha_log_p95": float(np.nanpercentile(log_sb_ha[mask], 95.0)) if np.any(mask) else np.nan,
        "sbhb_log_med": float(np.nanmedian(log_sb_hb[mask_hb])) if np.any(mask_hb) else np.nan,
        "sbhb_log_p95": float(np.nanpercentile(log_sb_hb[mask_hb], 95.0)) if np.any(mask_hb) else np.nan,
    }


def build_gas_ionization_ratio_map(
    *,
    snap: int,
    simpath: Path,
    gaspath: Path,
    gid: int,
    subhalo_id: int | None,
    expected_m200_code: float,
    fov_ckpc: float,
    npix: int,
    projection_axis: int,
    smooth_pixels: float,
) -> dict[str, object]:
    meta = read_sim_meta(snap, simpath)
    group_m200 = float(read_groupcat_row(simpath, snap, "Group", "Group_M_Crit200", gid))
    rel = abs(group_m200 - expected_m200_code) / max(abs(expected_m200_code), 1e-30)
    if rel > 0.05:
        raise RuntimeError(
            f"{simpath} group catalog does not match the slab cache for gid {gid}: "
            f"Group_M_Crit200={group_m200:.6e}, slab/catalog value={expected_m200_code:.6e}."
        )

    if subhalo_id is not None and subhalo_id >= 0:
        offset_type = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloOffsetType", int(subhalo_id)),
            dtype=np.int64,
        )
        len_type = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloLenType", int(subhalo_id)),
            dtype=np.int64,
        )
        center_code = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloPos", int(subhalo_id)),
            dtype=np.float64,
        )
        target_desc = f"gid {gid} / subhalo {subhalo_id}"
    else:
        offset_type = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupOffsetType", gid),
            dtype=np.int64,
        )
        len_type = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupLenType", gid),
            dtype=np.int64,
        )
        center_code = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupPos", gid),
            dtype=np.float64,
        )
        target_desc = f"gid {gid}"

    gas_offset = int(offset_type[0])
    gas_len = int(len_type[0])
    if gas_len <= 0:
        raise RuntimeError(f"{target_desc} has no PartType0 particles in the requested catalog.")

    coords = read_parttype0_field(gaspath, snap, "IntCoordinates", gas_offset, gas_len).astype(np.float64)
    mass = read_parttype0_field(gaspath, snap, "Masses", gas_offset, gas_len).astype(np.float64)
    xhii = read_parttype0_field(gaspath, snap, "HII_Fraction", gas_offset, gas_len).astype(np.float64)

    coords_ckpc = coords * meta["coord_factor_ckpc"]
    center_ckpc = (center_code % meta["box_code"]) / meta["h"]
    delta = minimal_image(coords_ckpc - center_ckpc[None, :], meta["box_ckpc"])
    mass_msun = mass * meta["mass_unit_msun"]
    xhii = np.clip(xhii, 0.0, 1.0)
    good = (
        np.all(np.isfinite(delta), axis=1)
        & np.isfinite(mass_msun)
        & (mass_msun > 0.0)
        & np.isfinite(xhii)
    )
    if not np.any(good):
        raise RuntimeError(f"{target_desc} has no finite gas particles for ionization projection.")

    delta = delta[good]
    mass_msun = mass_msun[good]
    xhii = xhii[good]
    ion_center_weight = mass_msun * xhii
    center_weight = ion_center_weight if np.sum(ion_center_weight) > 0.0 else mass_msun
    delta = delta - np.average(delta, axis=0, weights=center_weight)[None, :]

    axes = [ax for ax in (0, 1, 2) if ax != projection_axis]
    half = 0.5 * float(fov_ckpc)
    keep = (
        (np.abs(delta[:, axes[0]]) <= half)
        & (np.abs(delta[:, axes[1]]) <= half)
    )
    if not np.any(keep):
        raise RuntimeError(f"{target_desc} has no gas particles inside the {fov_ckpc:.1f} ckpc zoom.")

    x = delta[keep, axes[0]]
    y = delta[keep, axes[1]]
    hii_weight = mass_msun[keep] * xhii[keep]
    hi_weight = mass_msun[keep] * (1.0 - xhii[keep])
    hist_hii, kernel_sigma = adaptive_particle_deposit(
        x,
        y,
        hii_weight,
        half_width=half,
        npix=int(npix),
        min_sigma_pixels=float(smooth_pixels),
    )
    hist_hi, _ = adaptive_particle_deposit(
        x,
        y,
        hi_weight,
        half_width=half,
        npix=int(npix),
        min_sigma_pixels=float(smooth_pixels),
    )
    total = hist_hii + hist_hi
    positive = total[np.isfinite(total) & (total > 0.0)]
    eps = max(float(np.nanpercentile(positive, 1.0)) * 1e-4, 1e-30) if positive.size else 1e-30
    ratio = (hist_hii + eps) / (hist_hi + eps)
    log_ratio = np.full_like(ratio, np.nan, dtype=np.float64)
    mask = ratio > 0.0
    log_ratio[mask] = np.log10(ratio[mask])
    return {
        "log_ion_ratio": log_ratio,
        "extent": (-half, half, -half, half),
        "n_gas_total": int(good.sum()),
        "n_gas_plot": int(keep.sum()),
        "gas_mass_plot": float(np.sum(mass_msun[keep])),
        "hii_mass_plot": float(np.sum(hii_weight)),
        "hi_mass_plot": float(np.sum(hi_weight)),
        "smooth_pixels": float(smooth_pixels),
        "kernel_sigma_med": float(np.nanmedian(kernel_sigma)) if kernel_sigma.size else np.nan,
        "kernel_sigma_p95": float(np.nanpercentile(kernel_sigma, 95.0)) if kernel_sigma.size else np.nan,
        "log_ratio_med": float(np.nanmedian(log_ratio[mask])) if np.any(mask) else np.nan,
        "log_ratio_p95": float(np.nanpercentile(log_ratio[mask], 95.0)) if np.any(mask) else np.nan,
    }


def build_stellar_surface_density_map(
    *,
    snap: int,
    simpath: Path,
    gid: int,
    subhalo_id: int | None,
    z: float,
    expected_m200_code: float,
    ndot_int_corr: float,
    fov_ckpc: float,
    npix: int,
    projection_axis: int,
    smooth_pixels: float,
    ion_max_sigma_pixels: float,
) -> dict[str, object]:
    meta = read_sim_meta(snap, simpath)
    group_m200 = float(read_groupcat_row(simpath, snap, "Group", "Group_M_Crit200", gid))
    rel = abs(group_m200 - expected_m200_code) / max(abs(expected_m200_code), 1e-30)
    if rel > 0.05:
        raise RuntimeError(
            f"{simpath} group catalog does not match the slab cache for gid {gid}: "
            f"Group_M_Crit200={group_m200:.6e}, slab/catalog value={expected_m200_code:.6e}."
        )

    if subhalo_id is not None and subhalo_id >= 0:
        offset_type = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloOffsetType", int(subhalo_id)),
            dtype=np.int64,
        )
        len_type = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloLenType", int(subhalo_id)),
            dtype=np.int64,
        )
        center_code = np.asarray(
            read_groupcat_row(simpath, snap, "Subhalo", "SubhaloPos", int(subhalo_id)),
            dtype=np.float64,
        )
        target_desc = f"gid {gid} / subhalo {subhalo_id}"
    else:
        offset_type = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupOffsetType", gid),
            dtype=np.int64,
        )
        len_type = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupLenType", gid),
            dtype=np.int64,
        )
        center_code = np.asarray(
            read_groupcat_row(simpath, snap, "Group", "GroupPos", gid),
            dtype=np.float64,
        )
        target_desc = f"gid {gid}"
    star_offset = int(offset_type[4])
    star_len = int(len_type[4])
    if star_len <= 0:
        raise RuntimeError(f"{target_desc} has no PartType4 particles in the requested catalog.")

    coords = read_parttype4_field(simpath, snap, "IntCoordinates", star_offset, star_len).astype(np.float64)
    mass = read_parttype4_field(simpath, snap, "Masses", star_offset, star_len).astype(np.float64)
    init_mass = read_parttype4_field(simpath, snap, "GFM_InitialMass", star_offset, star_len).astype(np.float64)
    try:
        aform = read_parttype4_field(
            simpath, snap, "GFM_StellarFormationTime", star_offset, star_len
        ).astype(np.float64)
        valid_star = aform > 0.0
    except RuntimeError:
        aform = np.full(star_len, 1.0 / (1.0 + z), dtype=np.float64)
        valid_star = np.ones(star_len, dtype=bool)

    coords_ckpc = coords * meta["coord_factor_ckpc"]
    center_ckpc = (center_code % meta["box_code"]) / meta["h"]
    delta = minimal_image(coords_ckpc - center_ckpc[None, :], meta["box_ckpc"])
    mass_msun = mass * meta["mass_unit_msun"]
    init_mass_msun = init_mass * meta["mass_unit_msun"]
    good = valid_star & np.all(np.isfinite(delta), axis=1) & np.isfinite(mass_msun) & (mass_msun > 0.0)
    if not np.any(good):
        raise RuntimeError(f"{target_desc} has no finite stellar particles after filtering winds/non-stars.")

    delta = delta[good]
    mass_msun = mass_msun[good]
    init_mass_msun = init_mass_msun[good]
    aform = aform[good]
    com = np.average(delta, axis=0, weights=mass_msun)
    delta = delta - com[None, :]
    t_now = cosmic_time_from_scale_factor_gyr(
        1.0 / (1.0 + z),
        omega_m=meta["omega_m"],
        omega_l=meta["omega_l"],
        h=meta["h"],
    )
    t_form = cosmic_time_from_scale_factor_gyr(
        aform,
        omega_m=meta["omega_m"],
        omega_l=meta["omega_l"],
        h=meta["h"],
    )
    age_myr = np.maximum(0.0, (t_now - t_form) * 1000.0)
    # A compact young-star proxy for ionizing morphology.  It is normalized below
    # to the halo's catalog Ndot_int_corr, so only the spatial weighting is modelled.
    ion_weight = np.where(age_myr <= 50.0, init_mass_msun * np.exp(-age_myr / 8.0), 0.0)
    ion_weight = np.where(np.isfinite(ion_weight) & (ion_weight > 0.0), ion_weight, 0.0)
    if np.sum(ion_weight) <= 0.0:
        ion_weight = np.where(np.isfinite(init_mass_msun) & (init_mass_msun > 0.0), init_mass_msun, 0.0)
    if np.sum(ion_weight) > 0.0 and np.isfinite(ndot_int_corr) and ndot_int_corr > 0.0:
        ion_lum = ion_weight / np.sum(ion_weight) * float(ndot_int_corr)
    else:
        ion_lum = np.zeros_like(ion_weight)
    if np.sum(ion_lum) > 0.0:
        delta = delta - delta[int(np.argmax(ion_lum))][None, :]
    axes = [ax for ax in (0, 1, 2) if ax != projection_axis]
    half = 0.5 * float(fov_ckpc)
    keep = (
        (np.abs(delta[:, axes[0]]) <= half)
        & (np.abs(delta[:, axes[1]]) <= half)
    )
    if not np.any(keep):
        raise RuntimeError(f"{target_desc} has no stellar particles inside the {fov_ckpc:.1f} ckpc zoom.")

    x = delta[keep, axes[0]]
    y = delta[keep, axes[1]]
    weights = mass_msun[keep]
    weights_ion = ion_lum[keep]
    hist, kernel_sigma = adaptive_particle_deposit(
        x,
        y,
        weights,
        half_width=half,
        npix=int(npix),
        min_sigma_pixels=float(smooth_pixels),
    )
    hist_ion, kernel_sigma_ion = adaptive_particle_deposit(
        x,
        y,
        weights_ion,
        half_width=half,
        npix=int(npix),
        min_sigma_pixels=float(smooth_pixels),
        neighbor_count=4,
        max_sigma_pixels=float(ion_max_sigma_pixels),
    )
    pixel_pkpc = (float(fov_ckpc) / int(npix)) / (1.0 + z)
    sigma = hist / max(pixel_pkpc**2, 1e-30)
    sb_ion = hist_ion / max((pixel_pkpc * 1000.0) ** 2, 1e-30)
    log_sigma = np.full_like(sigma, np.nan, dtype=np.float64)
    mask = sigma > 0.0
    log_sigma[mask] = np.log10(sigma[mask])
    log_sb_ion = np.full_like(sb_ion, np.nan, dtype=np.float64)
    mask_ion = sb_ion > 0.0
    log_sb_ion[mask_ion] = np.log10(sb_ion[mask_ion])
    return {
        "log_sigma": log_sigma,
        "log_sb_ion": log_sb_ion,
        "extent": (-half, half, -half, half),
        "n_star_total": int(good.sum()),
        "n_star_plot": int(keep.sum()),
        "mass_plot": float(np.sum(weights)),
        "ion_lum_plot": float(np.sum(weights_ion)),
        "smooth_pixels": float(smooth_pixels),
        "ion_max_sigma_pixels": float(ion_max_sigma_pixels),
        "kernel_sigma_med": float(np.nanmedian(kernel_sigma)) if kernel_sigma.size else np.nan,
        "kernel_sigma_p95": float(np.nanpercentile(kernel_sigma, 95.0)) if kernel_sigma.size else np.nan,
        "kernel_sigma_ion_med": (
            float(np.nanmedian(kernel_sigma_ion)) if kernel_sigma_ion.size else np.nan
        ),
        "kernel_sigma_ion_p95": (
            float(np.nanpercentile(kernel_sigma_ion, 95.0)) if kernel_sigma_ion.size else np.nan
        ),
        "young_star_lt10_total": int(np.count_nonzero(age_myr < 10.0)),
        "young_star_lt50_total": int(np.count_nonzero(age_myr < 50.0)),
        "young_star_lt10_plot": int(np.count_nonzero(age_myr[keep] < 10.0)),
        "young_star_lt50_plot": int(np.count_nonzero(age_myr[keep] < 50.0)),
        "sigma_log_med": float(np.nanmedian(log_sigma[mask])) if np.any(mask) else np.nan,
        "sigma_log_p95": float(np.nanpercentile(log_sigma[mask], 95.0)) if np.any(mask) else np.nan,
        "sbion_log_med": float(np.nanmedian(log_sb_ion[mask_ion])) if np.any(mask_ion) else np.nan,
        "sbion_log_p95": float(np.nanpercentile(log_sb_ion[mask_ion], 95.0)) if np.any(mask_ion) else np.nan,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--variant", default="dtm")
    # Rectangular crop (Aaron): wider than tall so the inset fills the column.
    # This aspect (25.77 x 14.0) is the one that makes the two morphology panels
    # tile the column exactly, leaving no seam under the inset.
    p.add_argument("--patch-bounds", type=float, nargs=4, default=[26.62, 52.38, 40.6, 54.6])
    p.add_argument("--object-zoom-cmpc", type=float, default=None)
    p.add_argument("--galaxy-zoom-ckpc", type=float, default=150.0)
    p.add_argument("--galaxy-npix", type=int, default=512)
    # "rt" is the default: COLT ray-traced projections, the same sightline
    # integration the escape fractions come from.  The SPH-kernel surface
    # brightness maps are kept for comparison.
    p.add_argument(
        "--morph-quantity",
        choices=("quad", "rt", "sbha", "sbhb", "sbion"),
        default="quad",
        help=(
            "Zoom panels. 'quad' splits each into four COLT-projected fields "
            "(tau_LyC, T, Z, x_HeII); 'rt' is the single x_HI over N_H image."
        ),
    )
    p.add_argument(
        "--rt-camera",
        type=int,
        default=None,
        help="COLT camera index (0-7); default picks the one nearest the slab axis.",
    )
    p.add_argument(
        "--patch-quantity",
        choices=("excess", "xhi_column", "nhi", "nhi_column"),
        default="excess",
        help=(
            "Upper-right background. 'excess' is the neutral excess at fixed gas "
            "column, which separates the radiation field from density; the other "
            "two repeat the neutral fraction already shown in the other panels. "
            "'nhi_column' is the H I column density in cm^-2 with a tau_912 = 1 "
            "contour, the quantity that actually sets the LyC opacity, and it "
            "uses the thinner 'patch' window of the cache when one is present."
        ),
    )
    p.add_argument(
        "--windows-cache",
        type=Path,
        default=None,
        help="slab window cache to read; defaults to the _windows.npz of the snap",
    )
    p.add_argument(
        "--mid-window",
        default="mid",
        help=(
            "Name of the intermediate (~2.5 cMpc) window in the cache, drawn as an "
            "N_HI inset in the lower-left corner of the patch with its own source "
            "points and the object-zoom marker. 'none' disables it; a missing "
            "window is skipped with a notice so older caches still render."
        ),
    )
    p.add_argument(
        "--mid-crop-aspect",
        type=float,
        default=None,
        help="width/height of the crop taken from the square mid window; "
        "defaults to the patch aspect so the inset scales the patch exactly",
    )
    p.add_argument(
        "--mid-inset-frac",
        type=float,
        default=0.34,
        help="inset width and height as a fraction of the patch axes",
    )
    p.add_argument(
        "--out-stem",
        default=None,
        help="output basename; defaults to fig00b_showcase_neutral_island_snapNNN",
    )
    p.add_argument(
        "--panel-second-line",
        choices=("ndot_per_mstar", "ndot_int", "mhalo"),
        default="ndot_per_mstar",
        help="Second annotation line on the zoom panels.",
    )
    p.add_argument(
        "--two-halos",
        action="store_true",
        help="Draw the old high/low pair instead of one quadrant panel.",
    )
    p.add_argument(
        "--patch-points",
        choices=("none", "source", "fesc"),
        default="none",
        help=(
            "Halo markers on the patch: off, sized by escaped rate, or coloured "
            "by f_esc. Off by default so the panel shows the field alone."
        ),
    )
    p.add_argument(
        "--excess-reference",
        choices=("window", "crop"),
        default="window",
        help=(
            "Region the reference median x_HI(N_H) of the 'excess' patch map is "
            "measured over. 'window' uses the whole 80 cMpc island window, where "
            "the island is only 3.5%% of pixels. 'crop' reproduces the published "
            "behaviour and measures it inside the plotted crop, where the island "
            "is 17%% of pixels and so sets its own baseline (see the note above "
            "neutral_excess_at_fixed_column)."
        ),
    )
    p.add_argument(
        "--patch-excess-max",
        type=float,
        default=100.0,
        help="Top of the neutral-excess colour scale on the patch.",
    )
    p.add_argument(
        "--patch-alpha-target",
        type=float,
        default=0.45,
        help="Mean opacity of the patch background.",
    )
    p.add_argument(
        "--quad-suffix",
        type=str,
        default="_quad",
        help="Which four-field projection set the quadrant panels read.",
    )
    p.add_argument(
        "--rt-suffix",
        type=str,
        default="_mid",
        help=(
            "Which projection set to read. '_mid' is 200 ckpc (0.7 R200), the "
            "compromise between seeing the halo and keeping the Voronoi cells "
            "smaller than the structures; '_rvir' is 300 ckpc (past 1 R200, "
            "where the outskirts break into single cells); '' is the original "
            "150 ckpc."
        ),
    )
    p.add_argument(
        "--rt-r200-circle",
        action="store_true",
        default=True,
        help="Draw the virial radius on the zoom panels.",
    )
    p.add_argument(
        "--rt-alpha-target",
        type=float,
        default=0.08,
        help="Mean opacity the ray-traced panels are stretched to (Aaron uses 0.15 for the HI/n_H images).",
    )
    p.add_argument("--morph-smooth-pixels", type=float, default=1.0)
    p.add_argument("--morph-gas-max-sigma-pixels", type=float, default=8.0)
    p.add_argument("--morph-ion-max-sigma-pixels", type=float, default=1.10)
    p.add_argument("--simpath", type=Path, default=DEFAULT_SIMPATH)
    p.add_argument("--gaspath", type=Path, default=DEFAULT_GASPATH)
    p.add_argument("--max-patch-points", type=int, default=160)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    patch_bounds = tuple(float(v) for v in args.patch_bounds)
    object_zoom_cmpc = (
        float(args.object_zoom_cmpc)
        if args.object_zoom_cmpc is not None
        else float(args.galaxy_zoom_ckpc) / 1000.0
    )
    # Both above 1e11, so the zoom panels have enough gas cells to resolve, and
    # 11 cMpc apart so their markers do not collide on the patch.  f_esc differs
    # by 4.9x between them.  The two most massive halos in the patch would have
    # been the obvious pick but they sit 0.8 cMpc apart and differ by only 2x.
    # Indices are rows of win_island_halos; gids matched by position.
    # One showcase halo, shown as a quadrant panel.  It is the most massive in
    # the boundary patch (5813 gas cells), which is what the quadrants need;
    # the previous low-f_esc partner had 2368 and could not carry a quarter
    # panel each.  Pass --two-halos to get the old side-by-side pair back.
    choices = [
        HaloChoice("high", halo_index=30, gid=66258, subhalo_id=None, edgecolor="#ffde59"),
    ]
    if args.two_halos:
        choices.append(
            HaloChoice("low", halo_index=151, gid=270179, subhalo_id=None, edgecolor="#5ed2ff")
        )

    cache_path = (
        Path(args.windows_cache)
        if args.windows_cache is not None
        else CACHE_DIR / f"showcase_slab_snap{args.snap:03d}_{args.variant}_windows.npz"
    )
    with np.load(cache_path) as c:
        z = float(c["redshift"])
        imeta = c["win_island_meta"]
        island_size = imeta[2] / 1000.0 / HUBBLE
        wm = c["win_island_m"].astype(np.float64)
        wh = c["win_island_mHI"].astype(np.float64)
        pts = c["win_island_halos"].astype(np.float64)
        axis = int(c["axis"])
        depth_ckpc_h = float(c["depth"])
        boxsize_ckpc_h = float(c["boxsize"])
        z0_ckpc_h = float(c["z0"])
        island_ref = {
            "origin": (float(imeta[0]) - 0.5 * float(imeta[2]),
                       float(imeta[1]) - 0.5 * float(imeta[2])),
            "boxsize": boxsize_ckpc_h,
        }
        win_kw = dict(boxsize=boxsize_ckpc_h, global_depth=depth_ckpc_h, global_z0=z0_ckpc_h)
        win_mid = (
            load_window(c, args.mid_window, **win_kw) if args.mid_window != "none" else None
        )
        win_patch = load_window(c, "patch", **win_kw)
    if args.mid_window != "none" and win_mid is None:
        print(f"[mid] window '{args.mid_window}' not in {cache_path.name}; inset skipped")
    if win_patch is None:
        print(f"[patch] no 'patch' window in {cache_path.name}; column map uses the island window")

    with np.errstate(invalid="ignore", divide="ignore"):
        xhi = np.where(wm > 0.0, wh / np.maximum(wm, 1e-30), np.nan)
        fesc_raw = np.where(pts[:, 4] > 0.0, pts[:, 3] / np.maximum(pts[:, 4], 1e-30), np.nan)
        fesc = FESC_ISM * fesc_raw

    # Sightline-averaged physical neutral-hydrogen number density.  The cache
    # stores gas mass * (1 - x_HII) per pixel in 1e10 Msun/h, summed through the
    # slab, so the column only needs the hydrogen mass fraction and the physical
    # volume of the pixel column.  Unlike x_HII/x_HI this is bounded, has real
    # units, and is the quantity that actually sets the LyC opacity.
    win_pix_cmpc = island_size / float(wh.shape[0])
    win_depth_cmpc = float(depth_ckpc_h) / 1000.0 / HUBBLE
    vol_pcm3 = (
        (win_pix_cmpc * MPC_CM / (1.0 + z)) ** 2
        * (win_depth_cmpc * MPC_CM / (1.0 + z))
    )
    mhi_g = wh * 1e10 / HUBBLE * MSUN_G * HYDROGEN_MASS_FRAC
    with np.errstate(invalid="ignore", divide="ignore"):
        n_hi = np.where(wh > 0.0, mhi_g / (PROTON_MASS_G * vol_pcm3), np.nan)

    local_x = pts[:, 0] / 1000.0 / HUBBLE
    local_y = pts[:, 1] / 1000.0 / HUBBLE
    m200 = pts[:, 2] * 1e10 / HUBBLE
    nesc = pts[:, 3]
    nint = pts[:, 4]

    # win_island_halos carries no gid column, so a halo_index calibrated
    # against one cache is only valid for that cache's row order. Re-resolve
    # it by position every run rather than trust the stored number.
    for i, choice in enumerate(choices):
        resolved = resolve_halo_index(
            choice.gid, local_x, local_y, island_ref["origin"], args.snap
        )
        if resolved != choice.halo_index:
            print(
                f"[halo] {choice.label} gid {choice.gid}: halo_index "
                f"{choice.halo_index} -> {resolved} (cache row order shifted)",
                flush=True,
            )
        choices[i] = replace(choice, halo_index=resolved)

    setup_style()
    fig = plt.figure(figsize=(7.25, 4.75), facecolor="white")
    fig_w, fig_h = fig.get_size_inches()

    # Gapless tiling.  Every box is derived rather than hand-placed: the main
    # panel is square (the window is square), the right column then fills the
    # remaining width flush against it, the inset height follows the aspect of
    # --patch-bounds, and the morphology panels take exactly what is left, so no
    # seams open up if the crop is changed.
    fig_ar = fig_w / fig_h
    x_left, x_right = 0.012, 1.0
    y_bot, y_top = 0.115, 0.885
    col_h = y_top - y_bot
    main_w = col_h / fig_ar
    ax_main = fig.add_axes([x_left, y_bot, main_w, col_h])
    col_x0 = x_left + main_w
    col_w = x_right - col_x0
    pb_w = patch_bounds[1] - patch_bounds[0]
    pb_h = patch_bounds[3] - patch_bounds[2]
    patch_h = col_w * fig_ar * (pb_h / max(pb_w, 1e-30))
    obj_h = col_h - patch_h
    if len(choices) == 1:
        # Fill the column: a rectangle, not a square, so nothing is left blank.
        # The quadrant images are stretched to match (aspect="auto" below).
        obj_w = col_w
    else:
        obj_w = obj_h / fig_ar
    obj_x0 = col_x0 + 0.5 * (col_w - len(choices) * obj_w)
    ax_patch = fig.add_axes([col_x0, y_top - patch_h, col_w, patch_h])
    ax_main.set_zorder(1)
    ax_patch.set_zorder(2)
    ax_obj = {
        ch.label: fig.add_axes([obj_x0 + i * obj_w, y_bot, obj_w, obj_h])
        for i, ch in enumerate(choices)
    }
    for ax in ax_obj.values():
        ax.set_zorder(6)

    cm_xhi = plt.get_cmap("viridis").copy()
    cm_xhi.set_bad("0.08")
    cm_ratio = plt.get_cmap("magma").copy()
    cm_ratio.set_bad("0.03")
    cm_fesc = plt.get_cmap("coolwarm").copy()
    cm_patch_xhi = LinearSegmentedColormap.from_list(
        "raytrace_xhi", [(0.1, 0.9, 1.0), (0.9, 0.2, 0.9), (1.0, 0.9, 0.1)]
    )
    # Ionized-and-as-expected in the cool colours, over-neutral in the hot ones,
    # with the crossover sitting at a ratio of one.
    cm_excess = LinearSegmentedColormap.from_list(
        "neutral_excess",
        ["#0d1b2a", "#1b4f72", "#3b8fb5", "#cfe3ea", "#f2c14e", "#e07a2f", "#a02c1e", "#4a0d0a"],
    )
    cm_excess.set_bad("#05070d")
    if args.morph_quantity == "quad":
        morph_key = "tau"
        morph_label = r"$\log\,\tau_{\rm LyC}$"
        morph_summary_key = "quad"
        morph_fallback = (-5.0, 0.5)
        cm_morph = plt.get_cmap("magma").copy()
    elif args.morph_quantity == "rt":
        # The ray-traced panels carry their own RGBA, so there is no scalar
        # field to normalize.  The colorbar is the x_HI ramp of raytrace_rgba_HI.
        morph_key = "rgba"
        morph_label = r"$x_{\rm HI}$ (colour), $N_{\rm H}$ (opacity)"
        morph_summary_key = "rt"
        morph_fallback = (0.0, 1.0)
        cm_morph = LinearSegmentedColormap.from_list(
            "raytrace_xhi",
            [(0.1, 0.9, 1.0), (0.9, 0.2, 0.9), (1.0, 0.9, 0.1)],
        )
    elif args.morph_quantity in ("sbha", "sbhb"):
        if args.morph_quantity == "sbha":
            morph_key = "log_sb_ha"
            morph_label = r"$\log {\rm SB}_{\rm H\alpha}$"
            morph_summary_key = "sbha"
        else:
            morph_key = "log_sb_hb"
            morph_label = r"$\log {\rm SB}_{\rm H\beta}$"
            morph_summary_key = "sbhb"
        morph_fallback = (29.0, 37.0)
        cm_morph = LinearSegmentedColormap.from_list(
            "halpha_glow",
            ["#030000", "#170200", "#3b0600", "#7a1200", "#c83205", "#ff9b1a", "#fff1a0"],
        )
    else:
        morph_key = "log_sb_ion"
        morph_label = r"$\log {\rm SB}_{\rm ion}$"
        morph_summary_key = "sbion"
        morph_fallback = (39.0, 47.0)
        cm_morph = LinearSegmentedColormap.from_list(
            "ion_glow",
            ["#050005", "#210027", "#4b0066", "#8524a4", "#007ad6", "#25d7ff", "#ffff80"],
        )
    cm_morph.set_bad("#02030a")
    norm_xhi = LogNorm(vmin=1e-5, vmax=1.0)
    norm_fesc = Normalize(vmin=0.0, vmax=FESC_ISM)
    object_bounds = {
        choice.label: zoom_bounds(
            float(local_x[choice.halo_index]),
            float(local_y[choice.halo_index]),
            size=object_zoom_cmpc,
            island_size=island_size,
        )
        for choice in choices
    }
    nhi_patch, patch_ext = crop_extent(n_hi, island_size, patch_bounds)
    xhi_patch, _ = crop_extent(xhi, island_size, patch_bounds)
    gas_patch, _ = crop_extent(wm, island_size, patch_bounds)

    # H I column of the patch. The dedicated 'patch' window (thinner depth,
    # finer pixels) is preferred; it lives in its own local frame, so the crop
    # bounds go in shifted and the extent comes back shifted.
    if win_patch is not None:
        pox, poy = window_offset_cmpc(win_patch, island_ref)
        pcol_full = column_density(win_patch["mHI"], win_patch["pix_cmpc"], z)
        nhi_col_patch, ext_l = crop_extent(
            pcol_full,
            win_patch["size_cmpc"],
            (patch_bounds[0] - pox, patch_bounds[1] - pox,
             patch_bounds[2] - poy, patch_bounds[3] - poy),
        )
        nhi_col_ext = (ext_l[0] + pox, ext_l[1] + pox, ext_l[2] + poy, ext_l[3] + poy)
        patch_col_depth_cmpc = win_patch["depth_cmpc"]
        del pcol_full
    else:
        nhi_col_patch, nhi_col_ext = crop_extent(
            column_density(wh, win_pix_cmpc, z), island_size, patch_bounds
        )
        patch_col_depth_cmpc = win_depth_cmpc

    # Intermediate window: a crop with the patch aspect out of the square
    # window, plus everything needed to place it back on the patch.
    mid = None
    mid_object_boxes: dict[str, tuple[float, float, float, float]] = {}
    if win_mid is not None:
        mox, moy = window_offset_cmpc(win_mid, island_ref)
        mcol_full = column_density(win_mid["mHI"], win_mid["pix_cmpc"], z)
        S = win_mid["size_cmpc"]
        aspect = (
            float(args.mid_crop_aspect)
            if args.mid_crop_aspect is not None
            else (patch_bounds[1] - patch_bounds[0]) / (patch_bounds[3] - patch_bounds[2])
        )
        crop_h = min(S, S / max(aspect, 1e-6))
        mid_col, mid_ext = crop_extent(
            mcol_full, S, (0.0, S, 0.5 * (S - crop_h), 0.5 * (S + crop_h))
        )
        mh = win_mid["halos"]
        with np.errstate(invalid="ignore", divide="ignore"):
            mid_fesc = FESC_ISM * np.where(mh[:, 4] > 0.0, mh[:, 3] / np.maximum(mh[:, 4], 1e-30), np.nan)
        mid = {
            "col": mid_col,
            "ext": mid_ext,
            "offset": (mox, moy),
            "island_box": (mid_ext[0] + mox, mid_ext[1] + mox, mid_ext[2] + moy, mid_ext[3] + moy),
            "x": mh[:, 0] / 1000.0 / HUBBLE,
            "y": mh[:, 1] / 1000.0 / HUBBLE,
            "m200": mh[:, 2] * 1e10 / HUBBLE,
            "nesc": mh[:, 3],
            "fesc": mid_fesc,
            "depth_cmpc": win_mid["depth_cmpc"],
            "pix_cmpc": win_mid["pix_cmpc"],
        }
        del mcol_full
        print(
            f"[mid] {win_mid['name']}: {S:.2f} cMpc, {win_mid['pix_cmpc'] * 1000:.1f} ckpc/px, "
            f"depth {win_mid['depth_cmpc']:.2f} cMpc, {mh.shape[0]} halos, crop {mid_ext}"
        )
    nhi_zoom_crops = {
        choice.label: crop_extent(n_hi, island_size, object_bounds[choice.label])
        for choice in choices
    }
    if args.morph_quantity == "quad":
        object_maps = {
            choice.label: build_quadrant_maps(
                snap=args.snap,
                gid=choice.gid,
                projection_axis=axis,
                camera=args.rt_camera,
                suffix=args.quad_suffix,
            )
            for choice in choices
        }
    elif args.morph_quantity == "rt":
        object_maps = {
            choice.label: build_raytrace_projection_map(
                snap=args.snap,
                gid=choice.gid,
                projection_axis=axis,
                camera=args.rt_camera,
                alpha_target=float(args.rt_alpha_target),
                suffix=args.rt_suffix,
            )
            for choice in choices
        }
    elif args.morph_quantity in ("sbha", "sbhb"):
        object_maps = {
            choice.label: build_halpha_surface_brightness_map(
                snap=args.snap,
                simpath=args.simpath,
                gaspath=args.gaspath,
                gid=choice.gid,
                subhalo_id=choice.subhalo_id,
                z=z,
                expected_m200_code=float(pts[choice.halo_index, 2]),
                fov_ckpc=float(args.galaxy_zoom_ckpc),
                npix=int(args.galaxy_npix),
                projection_axis=axis,
                smooth_pixels=float(args.morph_smooth_pixels),
                gas_max_sigma_pixels=float(args.morph_gas_max_sigma_pixels),
            )
            for choice in choices
        }
    else:
        object_maps = {
            choice.label: build_stellar_surface_density_map(
                snap=args.snap,
                simpath=args.simpath,
                gid=choice.gid,
                subhalo_id=choice.subhalo_id,
                z=z,
                expected_m200_code=float(pts[choice.halo_index, 2]),
                ndot_int_corr=float(nint[choice.halo_index]),
                fov_ckpc=float(args.galaxy_zoom_ckpc),
                npix=int(args.galaxy_npix),
                projection_axis=axis,
                smooth_pixels=float(args.morph_smooth_pixels),
                ion_max_sigma_pixels=float(args.morph_ion_max_sigma_pixels),
            )
            for choice in choices
        }
    norm_nhi_patch = LogNorm(
        *positive_limits([nhi_patch], pct=(0.5, 99.5), fallback=(1e-10, 1e-3))
    )
    # One column scale for the patch and the inset, so the two levels compare.
    norm_nhi_col = LogNorm(
        *positive_limits(
            [nhi_col_patch] + ([mid["col"]] if mid is not None else []),
            pct=(0.5, 99.5),
            fallback=(1e15, 1e21),
        )
    )
    if args.morph_quantity == "quad":
        def _shared(key, use_log, lo, hi, fixed=None):
            if fixed is not None:
                return Normalize(*fixed)
            vals = []
            for ch in choices:
                a = np.asarray(object_maps[ch.label][key], dtype=np.float64)
                a = a[np.isfinite(a)]
                if use_log:
                    a = np.log10(a[a > 0.0])
                vals.append(a)
            v = np.concatenate(vals)
            return Normalize(float(np.percentile(v, lo)), float(np.percentile(v, hi)))

        quad_norms = {
            "tau": Normalize(-5.0, 0.5),
            "T": _shared("T", True, 3.0, 99.8),
            "Z": _shared("Z", True, 5.0, 99.5),
            "xHeII": Normalize(0.0, 1.0),
        }
        norm_morph = quad_norms["tau"]
    elif args.morph_quantity == "rt":
        norm_morph = LogNorm(RAYTRACE_XHI_FLOOR, 1.0)  # matches raytrace_rgba_HI
    else:
        morph_lo, morph_hi = finite_limits(
            [object_maps[choice.label][morph_key] for choice in choices],
            pct=(3.0, 99.7),
            fallback=morph_fallback,
        )
        morph_hi = max(morph_lo + 1.0, morph_hi)
        norm_morph = Normalize(morph_lo, morph_hi)
    im0 = ax_main.imshow(
        np.clip(xhi, 1e-5, 1.0).T,
        origin="lower",
        extent=(0.0, island_size, 0.0, island_size),
        norm=norm_xhi,
        cmap=cm_xhi,
        interpolation="nearest",
        rasterized=True,
    )
    ax_main.add_patch(
        Rectangle(
            (patch_bounds[0], patch_bounds[2]),
            patch_bounds[1] - patch_bounds[0],
            patch_bounds[3] - patch_bounds[2],
            fill=False,
            edgecolor="white",
            linewidth=1.15,
            zorder=15,
        )
    )
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    for spine in ax_main.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("0.12")
    stroked_text(
        ax_main,
        0.035,
        0.965,
        rf"$z = {z:.2f}$",
        transform=ax_main.transAxes,
        color="white",
        fontsize=12.5,
        ha="left",
        va="top",
    )
    scale_bar(ax_main, 0.07 * island_size, 0.055 * island_size, 10.0, "10 cMpc")
    add_hbar(ax_main, im0, r"$x_{\rm HI}$", loc=cbar_loc(ax_main, 0.655, 0.055))

    if args.patch_quantity == "excess":
        # Neutral excess at fixed gas column.  The island saturates the top of
        # the ramp because it is thousands of times more neutral than its
        # density alone would give; the dark filaments threading the ionized
        # side are self-shielded dense gas, which is the same effect locally.
        if args.excess_reference == "window":
            excess_patch, _ = crop_extent(
                neutral_excess_at_fixed_column(xhi, wm), island_size, patch_bounds
            )
        else:
            excess_patch = neutral_excess_at_fixed_column(xhi_patch, gas_patch)
        # Top of the ramp sits near the 99.9th percentile of the field.  It was
        # 3000, far above the data (p99 = 47), which squeezed almost everything
        # into the blue end and left the warm colours for 0.4% of pixels.
        excess_max = float(args.patch_excess_max)
        if args.excess_reference == "window" and excess_max <= 100.0:
            # A window reference puts truly ionized gas at ~1 by construction and
            # the island near 1e4, so the crop-tuned top of 100 would saturate
            # both the island and its whole boundary into one colour.
            excess_max = 2.0e4
        norm_excess = LogNorm(vmin=0.3, vmax=excess_max)
        imp = ax_patch.imshow(
            excess_patch.T,
            origin="lower",
            extent=patch_ext,
            norm=norm_excess,
            cmap=cm_excess,
            interpolation="none",
            resample=False,
            rasterized=True,
        )
    elif args.patch_quantity == "xhi_column":
        # Two channels instead of one: colour carries the neutral fraction and
        # opacity the gas column, the same encoding as the ray-traced halo
        # panels below.  Ionized gas reads cyan, the neutral island olive, and
        # the filaments stay visible inside both, which a single n_HI ramp
        # cannot show at once.
        ax_patch.set_facecolor("#02030a")
        imp = ax_patch.imshow(
            raytrace_rgba_HI(
                xhi_patch.T,
                raytrace_alpha(gas_patch.T, target=float(args.patch_alpha_target)),
            ),
            origin="lower",
            extent=patch_ext,
            interpolation="bilinear",
            rasterized=True,
        )
    elif args.patch_quantity == "nhi_column":
        imp = ax_patch.imshow(
            nhi_col_patch.T,
            origin="lower",
            extent=nhi_col_ext,
            norm=norm_nhi_col,
            cmap=cm_ratio,
            interpolation="none",
            resample=False,
            rasterized=True,
        )
        draw_tau_contour(ax_patch, nhi_col_patch, nhi_col_ext)
    else:
        imp = ax_patch.imshow(
            nhi_patch.T,
            origin="lower",
            extent=patch_ext,
            norm=norm_nhi_patch,
            cmap=cm_ratio,
            interpolation="none",
            resample=False,
            rasterized=True,
        )
    patch_mask = (
        (local_x >= patch_bounds[0])
        & (local_x <= patch_bounds[1])
        & (local_y >= patch_bounds[2])
        & (local_y <= patch_bounds[3])
        & np.isfinite(fesc)
        & (m200 > 3e8)
        & (nesc > 0.0)
    )
    sc_patch = None
    if args.patch_points != "none":
        sc_patch = draw_halo_points(
            ax_patch,
            local_x=local_x,
            local_y=local_y,
            fesc=fesc,
            nesc=nesc,
            mask=patch_mask,
            cmap=cm_fesc,
            norm=norm_fesc,
            max_points=args.max_patch_points,
            color_by=args.patch_points,
        )
    patch_width = patch_bounds[1] - patch_bounds[0]
    patch_height = patch_bounds[3] - patch_bounds[2]
    # Real rectangles rather than square scatter markers, so their corners are
    # addressable and the zoom connectors below can spring from the two edges,
    # the same way the main panel connects to this one.
    marker_half = 0.014 * patch_width
    patch_marker_boxes: dict[str, tuple[float, float, float, float]] = {}
    for choice in choices:
        hx = float(local_x[choice.halo_index])
        hy = float(local_y[choice.halo_index])
        patch_marker_boxes[choice.label] = (
            hx - marker_half,
            hx + marker_half,
            hy - marker_half,
            hy + marker_half,
        )
        ax_patch.add_patch(
            Rectangle(
                (hx - marker_half, hy - marker_half),
                2.0 * marker_half,
                2.0 * marker_half,
                fill=False,
                edgecolor=choice.edgecolor,
                linewidth=1.45,
                zorder=14,
            )
        )
        # The two targets sit close together in the wide crop, so push their
        # labels to opposite corners instead of using a common offset.
        dx, dy, ha, va = LABEL_PLACEMENT.get(
            choice.label, (0.020, 0.045, "left", "bottom")
        )
        tx = hx + dx * patch_width
        ty = hy + dy * patch_height
        tx = min(max(tx, patch_bounds[0] + 0.20), patch_bounds[1] - 0.20)
        ty = min(max(ty, patch_bounds[2] + 0.20), patch_bounds[3] - 0.20)
        stroked_text(
            ax_patch,
            tx,
            ty,
            choice.label,
            color=choice.edgecolor,
            fontsize=8.6,
            ha=ha,
            va=va,
            zorder=32,
        )
    ax_patch.set_xlim(patch_bounds[0], patch_bounds[1])
    ax_patch.set_ylim(patch_bounds[2], patch_bounds[3])
    ax_patch.set_xticks([])
    ax_patch.set_yticks([])
    for spine in ax_patch.spines.values():
        spine.set_edgecolor("white")
        spine.set_linewidth(1.1)
    patch_width = patch_bounds[1] - patch_bounds[0]
    patch_height = patch_bounds[3] - patch_bounds[2]
    patch_bar = 2.0 if patch_width >= 8.0 else 1.0
    # The inset takes the lower-left corner, so the bar moves to the lower right.
    patch_bar_x0 = (
        patch_bounds[1] - 0.045 * patch_width - patch_bar
        if mid is not None
        else patch_bounds[0] + 0.045 * patch_width
    )
    scale_bar(
        ax_patch,
        patch_bar_x0,
        patch_bounds[2] + 0.075 * patch_height,
        patch_bar,
        f"{patch_bar:.0f} cMpc",
        lw=1.35,
    )
    if args.patch_quantity == "excess":
        cb_patch = add_hbar(
            ax_patch,
            imp,
            r"$x_{\rm HI}\,/\,\langle x_{\rm HI}\rangle_{N_{\rm H}}$",
            loc=cbar_loc(ax_patch, 0.700, 0.885),
            ticksize=6.0,
        )
        if args.excess_reference == "window":
            cb_patch.set_ticks([1.0, 1e2, 1e4])
            cb_patch.set_ticklabels([r"$1$", r"$10^{2}$", r"$10^{4}$"])
        else:
            cb_patch.set_ticks([1.0, 10.0, 100.0])
            cb_patch.set_ticklabels([r"$1$", r"$10$", r"$10^{2}$"])
        for tick in cb_patch.ax.get_xticklabels():
            tick.set_path_effects(TEXT_STROKE)
    elif args.patch_quantity == "xhi_column":
        # imp is an RGBA image, so the bar needs its own mappable on the same
        # ramp raytrace_rgba_HI uses.
        cb_patch = add_hbar(
            ax_patch,
            ScalarMappable(norm=LogNorm(RAYTRACE_XHI_FLOOR, 1.0), cmap=cm_patch_xhi),
            r"$x_{\rm HI}$",
            loc=cbar_loc(ax_patch, 0.700, 0.885),
            ticksize=6.0,
        )
        cb_patch.set_ticks([1e-4, 1e-2, 1.0])
        cb_patch.set_ticklabels([r"$10^{-4}$", r"$10^{-2}$", r"$1$"])
        for tick in cb_patch.ax.get_xticklabels():
            tick.set_path_effects(TEXT_STROKE)
    elif args.patch_quantity == "nhi_column":
        cb_patch = add_hbar(
            ax_patch,
            imp,
            r"$N_{\rm HI}\ [{\rm cm^{-2}}]$",
            loc=cbar_loc(ax_patch, 0.700, 0.885),
            ticksize=6.0,
        )
        set_log_cbar_ticks(cb_patch, norm_nhi_col)
    else:
        cb_patch = add_hbar(
            ax_patch,
            imp,
            r"$n_{\rm HI}\ [{\rm cm^{-3}}]$",
            loc=cbar_loc(ax_patch, 0.700, 0.885),
            ticksize=6.0,
        )
        set_log_cbar_ticks(cb_patch, norm_nhi_patch)
    if args.patch_points == "none":
        pass
    elif args.patch_points == "fesc":
        cb_fesc_patch = add_hbar(
            ax_patch,
            sc_patch,
            r"$f_{\rm esc}$",
            loc=(0.045, 0.885, 0.26, 0.030),
            ticksize=6.0,
        )
        cb_fesc_patch.set_ticks([0.0, 0.05, 0.10, 0.15])
        cb_fesc_patch.set_ticklabels(["0", "0.05", "0.10", "0.15"])
        for tick in cb_fesc_patch.ax.get_xticklabels():
            tick.set_path_effects(TEXT_STROKE)
    else:
        # Size legend in place of the f_esc bar: the points now say where the
        # ionizing sources are and how strong they are, nothing more.
        legend_handles = [
            plt.scatter([], [], s=size, c="#e9f2ff", linewidths=0.16, edgecolors="#0b1220")
            for size in (3.5, 8.0, 16.5)
        ]
        leg = ax_patch.legend(
            legend_handles,
            [r"$10^{50}$", r"$10^{52}$", r"$10^{54}$"],
            title=r"$\dot{N}_{\rm esc}\ [{\rm s^{-1}}]$",
            loc="upper left",
            bbox_to_anchor=(0.012, 0.995),
            frameon=False,
            handletextpad=0.35,
            columnspacing=0.8,
            labelspacing=0.30,
            ncol=3,
            fontsize=6.4,
        )
        leg.get_title().set_fontsize(6.6)
        leg.get_title().set_color("white")
        leg.get_title().set_path_effects(TEXT_STROKE)
        for text in leg.get_texts():
            text.set_color("white")
            text.set_path_effects(TEXT_STROKE)

    for ya, yb in ((patch_bounds[3], 1.0), (patch_bounds[2], 0.0)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(patch_bounds[1], ya),
                coordsA=ax_main.transData,
                xyB=(0.0, yb),
                coordsB=ax_patch.transAxes,
                color="0.85",
                linewidth=0.7,
                alpha=0.65,
                zorder=3,
            )
        )

    # Intermediate level: the ~2.5 cMpc window as an inset in the lower-left
    # corner of the patch (island interior, uniform), same column scale and
    # colormap as the patch, its own sources, and the object-zoom marker so the
    # chain patch -> inset -> object panel reads continuously.
    ax_mid = None
    if mid is not None:
        frac = float(args.mid_inset_frac)
        ax_mid = ax_patch.inset_axes([0.012, 0.012, frac, frac], zorder=20)
        ax_mid.imshow(
            mid["col"].T,
            origin="lower",
            extent=mid["ext"],
            norm=norm_nhi_col,
            cmap=cm_ratio,
            interpolation="none",
            resample=False,
            rasterized=True,
        )
        draw_tau_contour(ax_mid, mid["col"], mid["ext"])
        ex = mid["ext"]
        mid_mask = (
            (mid["x"] >= ex[0]) & (mid["x"] <= ex[1])
            & (mid["y"] >= ex[2]) & (mid["y"] <= ex[3])
            & np.isfinite(mid["fesc"]) & (mid["m200"] > 3e8) & (mid["nesc"] > 0.0)
        )
        draw_halo_points(
            ax_mid,
            local_x=mid["x"],
            local_y=mid["y"],
            fesc=mid["fesc"],
            nesc=mid["nesc"],
            mask=mid_mask,
            cmap=cm_fesc,
            norm=norm_fesc,
            max_points=args.max_patch_points,
            color_by="fesc" if args.patch_points == "fesc" else "source",
        )
        mox, moy = mid["offset"]
        for choice in choices:
            b = object_bounds[choice.label]
            bl = (b[0] - mox, b[1] - mox, b[2] - moy, b[3] - moy)
            mid_object_boxes[choice.label] = bl
            ax_mid.add_patch(
                Rectangle(
                    (bl[0], bl[2]), bl[1] - bl[0], bl[3] - bl[2],
                    fill=False, edgecolor=choice.edgecolor, linewidth=1.0, zorder=14,
                )
            )
        ax_mid.set_xlim(ex[0], ex[1])
        ax_mid.set_ylim(ex[2], ex[3])
        ax_mid.set_xticks([])
        ax_mid.set_yticks([])
        for spine in ax_mid.spines.values():
            spine.set_edgecolor("#ffde59")
            spine.set_linewidth(0.9)
        scale_bar(
            ax_mid,
            ex[0] + 0.06 * (ex[1] - ex[0]),
            ex[2] + 0.10 * (ex[3] - ex[2]),
            0.5,
            "500 ckpc",
            lw=1.1,
        )
        # Footprint of the inset on the patch and its two connectors.
        ib = mid["island_box"]
        ax_patch.add_patch(
            Rectangle(
                (ib[0], ib[2]), ib[1] - ib[0], ib[3] - ib[2],
                fill=False, edgecolor="#ffde59", linewidth=0.9, zorder=14,
            )
        )
        for corner_x, panel_x in ((ib[0], 0.0), (ib[1], 1.0)):
            fig.add_artist(
                ConnectionPatch(
                    xyA=(corner_x, ib[2]),
                    coordsA=ax_patch.transData,
                    xyB=(panel_x, 1.0),
                    coordsB=ax_mid.transAxes,
                    color="#ffde59",
                    linewidth=0.65,
                    alpha=0.45,
                    zorder=4,
                )
            )

    rows_for_summary = []
    shared_morph_im = None
    r200_by_label: dict[str, float] = {}
    for choice in choices:
        tx = float(local_x[choice.halo_index])
        ty = float(local_y[choice.halo_index])
        bounds = object_bounds[choice.label]
        nhi_obj, _ = nhi_zoom_crops[choice.label]
        obj_map = object_maps[choice.label]
        if args.morph_quantity in ("rt", "quad"):
            # The projection defines the field of view, not --galaxy-zoom-ckpc.
            half_width_ckpc = float(obj_map["half_ckpc"])
        else:
            half_width_ckpc = 0.5 * float(args.galaxy_zoom_ckpc)
        local_core_size = min(0.1, object_zoom_cmpc)
        local_core, _ = crop_extent(
            n_hi,
            island_size,
            zoom_bounds(tx, ty, size=local_core_size, island_size=island_size),
        )
        local_core_vals = local_core[np.isfinite(local_core)]
        obj_vals = nhi_obj[np.isfinite(nhi_obj)]
        pix_i = min(n_hi.shape[0] - 1, max(0, int(tx / island_size * n_hi.shape[0])))
        pix_j = min(n_hi.shape[1] - 1, max(0, int(ty / island_size * n_hi.shape[1])))
        nhi_pix = float(n_hi[pix_i, pix_j])
        nhi_core_med = float(np.nanmedian(local_core_vals)) if local_core_vals.size else np.nan
        nhi_core_p25 = float(np.nanpercentile(local_core_vals, 25)) if local_core_vals.size else np.nan
        nhi_core_p75 = float(np.nanpercentile(local_core_vals, 75)) if local_core_vals.size else np.nan
        nhi_obj_med = float(np.nanmedian(obj_vals)) if obj_vals.size else np.nan
        obj_mask = (
            (local_x >= bounds[0])
            & (local_x <= bounds[1])
            & (local_y >= bounds[2])
            & (local_y <= bounds[3])
            & np.isfinite(fesc)
            & (m200 > 3e8)
            & (nesc > 0.0)
        )

        ax = ax_obj[choice.label]
        if args.morph_quantity == "quad":
            ax.set_facecolor("#02030a")
            panel_aspect = (obj_w * fig_w) / (obj_h * fig_h)
            obj_map = crop_maps_to_aspect(obj_map, panel_aspect)
            draw_quadrants(ax, obj_map, quad_norms)
            im_obj = None
            if shared_morph_im is None:
                shared_morph_im = plt.cm.ScalarMappable(norm=quad_norms["tau"], cmap=cm_morph)
        elif args.morph_quantity == "rt":
            # RGBA already, and the opacity does the work, so it goes over a
            # black panel rather than through a colormap.
            ax.set_facecolor("#02030a")
            im_obj = ax.imshow(
                np.asarray(obj_map["rgba"]),
                origin="lower",
                extent=obj_map["extent"],
                interpolation="bilinear",
                rasterized=True,
            )
            if shared_morph_im is None:
                shared_morph_im = plt.cm.ScalarMappable(norm=norm_morph, cmap=cm_morph)
        else:
            im_obj = ax.imshow(
                np.asarray(obj_map[morph_key]).T,
                origin="lower",
                extent=obj_map["extent"],
                norm=norm_morph,
                cmap=cm_morph,
                interpolation="bilinear",
                rasterized=True,
            )
            if shared_morph_im is None:
                shared_morph_im = im_obj
        ax.set_xlim(-half_width_ckpc, half_width_ckpc)
        half_y = float(obj_map.get("half_ckpc_y", half_width_ckpc)) if isinstance(obj_map, dict) else half_width_ckpc
        ax.set_ylim(-half_y, half_y)
        ax.set_xticks([])
        ax.set_yticks([])
        if args.morph_quantity == "rt" and args.rt_r200_circle:
            r200_ckpc = float(
                read_groupcat_row(args.simpath, args.snap, "Group", "Group_R_Crit200", choice.gid)
            ) / HUBBLE
            r200_by_label[choice.label] = r200_ckpc
        # Only draw the virial radius when the field of view actually reaches it.
        if args.morph_quantity == "rt" and choice.label in r200_by_label and (
            r200_by_label[choice.label] < half_width_ckpc
        ):
            ax.add_artist(
                plt.Circle(
                    (0.0, 0.0),
                    r200_by_label[choice.label],
                    color="white",
                    fill=False,
                    lw=0.85,
                    ls=(0, (4.0, 2.5)),
                    alpha=0.55,
                    zorder=12,
                )
            )
        for spine in ax.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(1.0)
        halo_mass = float(m200[choice.halo_index])
        mean_fesc = float(fesc[choice.halo_index])
        # Second line: the two halos differ by only 21% in M_halo, so that
        # number does not explain their 4.8x difference in f_esc.  The ionizing
        # photon output per unit stellar mass does: the low-f_esc halo makes 4x
        # more per stellar mass and still leaks less.
        second_line = rf"$M_{{\rm halo}}={sci_label(halo_mass)}\,M_\odot$"
        if args.panel_second_line != "mhalo":
            row_cat = read_catalog_row(
                args.snap, args.variant, choice.gid, ("M_stars", "Ndot_int")
            )
            if row_cat and row_cat.get("M_stars", 0.0) > 0.0:
                mstar = row_cat["M_stars"] * 1.0e10 / row_cat["HubbleParam"]
                ndot = row_cat.get("Ndot_int", np.nan)
                if args.panel_second_line == "ndot_per_mstar":
                    second_line = (
                        rf"$\dot{{N}}_{{\rm int}}/M_\star={sci_label(ndot / mstar, 1)}$"
                    )
                else:
                    second_line = rf"$\dot{{N}}_{{\rm int}}={sci_label(ndot, 1)}\,$s$^{{-1}}$"
        stroked_text(
            ax,
            0.045,
            0.935,
            rf"$f_{{\rm esc}}={mean_fesc:.3f}$",
            transform=ax.transAxes,
            color="white",
            fontsize=8.8,
            ha="left",
            va="top",
        )
        stroked_text(
            ax,
            0.045,
            0.845,
            second_line,
            transform=ax.transAxes,
            color="white",
            fontsize=7.2,
            ha="left",
            va="top",
        )
        # Two connectors from the bottom corners of the marker to the top
        # corners of its zoom panel, matching the main-to-patch pair above.
        # With the intermediate inset present the chain runs through it, so the
        # connectors leave the object marker drawn inside the inset instead.
        if ax_mid is not None and choice.label in mid_object_boxes:
            box_x0, box_x1, box_y0, _ = mid_object_boxes[choice.label]
            coords_a = ax_mid.transData
        else:
            box_x0, box_x1, box_y0, _ = patch_marker_boxes[choice.label]
            coords_a = ax_patch.transData
        for corner_x, panel_x in ((box_x0, 0.0), (box_x1, 1.0)):
            fig.add_artist(
                ConnectionPatch(
                    xyA=(corner_x, box_y0),
                    coordsA=coords_a,
                    xyB=(panel_x, 1.0),
                    coordsB=ax.transAxes,
                    color=choice.edgecolor,
                    linewidth=0.65,
                    alpha=0.45,
                    zorder=4,
                )
            )
        row = {
            "label": choice.label,
            "gid": choice.gid,
            "subhalo_id": choice.subhalo_id if choice.subhalo_id is not None else -1,
            "halo_index": choice.halo_index,
            "bounds": bounds,
            "m200": halo_mass,
            "fesc": mean_fesc,
            "nesc": float(nesc[choice.halo_index]),
            "nint": float(nint[choice.halo_index]),
            "nhi_pixel": nhi_pix,
            "nhi_core_size": local_core_size,
            "nhi_core_med": nhi_core_med,
            "nhi_core_p25": nhi_core_p25,
            "nhi_core_p75": nhi_core_p75,
            "nhi_obj_med": nhi_obj_med,
            "zoom_halos": int(obj_mask.sum()),
            "morph_quantity": args.morph_quantity,
        }
        if args.morph_quantity not in ("rt", "quad"):
            row.update(
                {
                    "smooth_pixels": float(obj_map["smooth_pixels"]),
                    "kernel_sigma_med": float(obj_map["kernel_sigma_med"]),
                    "kernel_sigma_p95": float(obj_map["kernel_sigma_p95"]),
                }
            )
        if args.morph_quantity == "quad":
            tau_map = np.asarray(obj_map["tau"], dtype=np.float64)
            good_tau = np.isfinite(tau_map)
            row.update(
                {
                    "rt_camera": int(obj_map["camera"]),
                    "quad_half_ckpc": float(obj_map["half_ckpc"]),
                    "quad_tau_median": float(np.median(tau_map[good_tau & (tau_map > 0)])),
                    "quad_tau_opaque_frac": float(np.mean(good_tau & (tau_map > 1.0))),
                    "quad_NH_median": float(
                        np.median(np.asarray(obj_map["N_H"])[np.isfinite(obj_map["N_H"])])
                    ),
                }
            )
        elif args.morph_quantity == "rt":
            row.update(
                {
                    "rt_camera": int(obj_map["camera"]),
                    "rt_n_cameras": int(obj_map["n_cameras"]),
                    "rt_cos_axis": float(obj_map["cos_axis"]),
                    "rt_half_ckpc": float(obj_map["half_ckpc"]),
                    "rt_nh_med": float(obj_map["nh_med"]),
                    "rt_nh_max": float(obj_map["nh_max"]),
                    "rt_xhi_med": float(obj_map["xhi_med"]),
                    "rt_alpha_mean": float(obj_map["alpha_mean"]),
                }
            )
        elif args.morph_quantity in ("sbha", "sbhb"):
            row.update(
                {
                    "gas_n_total": int(obj_map["n_gas_total"]),
                    "gas_n_plot": int(obj_map["n_gas_plot"]),
                    "gas_mass_plot": float(obj_map["gas_mass_plot"]),
                    "halpha_lum_plot": float(obj_map["halpha_lum_plot"]),
                    "ionized_mass_frac_plot": float(obj_map["ionized_mass_frac_plot"]),
                    "gas_max_sigma_pixels": float(obj_map["gas_max_sigma_pixels"]),
                    "morph_summary_key": morph_summary_key,
                    "morph_log_med": float(obj_map[f"{morph_summary_key}_log_med"]),
                    "morph_log_p95": float(obj_map[f"{morph_summary_key}_log_p95"]),
                }
            )
        else:
            row.update(
                {
                    "ion_max_sigma_pixels": float(obj_map["ion_max_sigma_pixels"]),
                    "star_n_total": int(obj_map["n_star_total"]),
                    "star_n_plot": int(obj_map["n_star_plot"]),
                    "stellar_mass_plot": float(obj_map["mass_plot"]),
                    "ion_lum_plot": float(obj_map["ion_lum_plot"]),
                    "young_star_lt10_total": int(obj_map["young_star_lt10_total"]),
                    "young_star_lt50_total": int(obj_map["young_star_lt50_total"]),
                    "young_star_lt10_plot": int(obj_map["young_star_lt10_plot"]),
                    "young_star_lt50_plot": int(obj_map["young_star_lt50_plot"]),
                    "morph_log_med": float(obj_map["sbion_log_med"]),
                    "morph_log_p95": float(obj_map["sbion_log_p95"]),
                    "kernel_sigma_med": float(obj_map["kernel_sigma_ion_med"]),
                    "kernel_sigma_p95": float(obj_map["kernel_sigma_ion_p95"]),
                }
            )
        rows_for_summary.append(row)

    if args.morph_quantity in ("rt", "quad"):
        zoom_width = 2.0 * float(object_maps[choices[0].label]["half_ckpc"])
    else:
        zoom_width = float(args.galaxy_zoom_ckpc)
    if zoom_width <= 25.0:
        bar_len = 5.0
    elif zoom_width <= 50.0:
        bar_len = 10.0
    elif zoom_width <= 100.0:
        bar_len = 20.0
    else:
        bar_len = 50.0
    bar_pad = 0.10 * zoom_width
    _ax_bar = ax_obj[choices[-1].label]
    _y_lo, _y_hi = _ax_bar.get_ylim()
    scale_bar(
        _ax_bar,
        0.5 * zoom_width - bar_len - bar_pad,
        _y_lo + 0.10 * (_y_hi - _y_lo),
        bar_len,
        f"{bar_len:.0f} ckpc",
        lw=1.25,
    )
    if shared_morph_im is not None:
        cb = add_hbar(
            ax_obj["high"],
            shared_morph_im,
            morph_label,
            loc=cbar_loc(ax_obj["high"], 0.055, 0.075),
            ticksize=6.0,
            title_pad=5.6,
        )
        if args.morph_quantity == "rt":
            cb.set_ticks([1e-4, 1e-2, 1.0])
            cb.set_ticklabels([r"$10^{-4}$", r"$10^{-2}$", r"$1$"])
        else:
            cb.set_ticks(np.linspace(norm_morph.vmin, norm_morph.vmax, 3))
            cb.set_ticklabels([f"{t:.1f}" for t in cb.get_ticks()])
        for tick in cb.ax.get_xticklabels():
            tick.set_path_effects(TEXT_STROKE)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / (args.out_stem or f"fig00b_showcase_neutral_island_snap{args.snap:03d}")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(f"{stem}.png", dpi=420, bbox_inches="tight", pad_inches=0.025)
    with open(f"{stem}_summary.txt", "w") as fh:
        fh.write(f"snap {args.snap:03d} z {z:.6f} variant {args.variant}\n")
        fh.write(
            "island_window center_ckpc_h "
            f"{imeta[0]:.1f} {imeta[1]:.1f} size_cMpc {island_size:.3f}\n"
        )
        fh.write(
            f"boundary_patch_cMpc {patch_bounds[0]:.3f} {patch_bounds[1]:.3f} "
            f"{patch_bounds[2]:.3f} {patch_bounds[3]:.3f} "
            f"halos_available {int(patch_mask.sum())}\n"
        )
        fh.write(
            "island_fesc_percentiles "
            + " ".join(
                f"p{q:d}={np.nanpercentile(fesc[np.isfinite(fesc)], q):.4f}"
                for q in (5, 25, 50, 75, 95)
            )
            + "\n"
        )
        for row in rows_for_summary:
            b = row["bounds"]
            line = (
                f"{row['label']} halo_index {row['halo_index']} gid {row['gid']} "
                f"subhalo_id {row['subhalo_id']} "
                f"Mhalo_Msun {row['m200']:.6e} fesc {row['fesc']:.6f} "
                f"Ndot_esc_corr {row['nesc']:.6e} Ndot_int_corr {row['nint']:.6e} "
                f"nHI_pcm3_pixel {row['nhi_pixel']:.6e} "
                f"log10_nHI_pcm3_pixel {np.log10(row['nhi_pixel']):.4f} "
                f"nhi_core_cMpc {row['nhi_core_size']:.3f} "
                f"nHI_pcm3_core_med {row['nhi_core_med']:.6e} "
                f"log10_nHI_pcm3_core_med {np.log10(row['nhi_core_med']):.4f} "
                f"nHI_pcm3_core_p25_p75 {row['nhi_core_p25']:.6e} "
                f"{row['nhi_core_p75']:.6e} "
                f"nHI_pcm3_object_med {row['nhi_obj_med']:.6e} "
                f"log10_nHI_pcm3_object_med {np.log10(row['nhi_obj_med']):.4f} "
                f"object_bounds_cMpc {b[0]:.3f} {b[1]:.3f} {b[2]:.3f} {b[3]:.3f} "
                f"object_zoom_halos {row['zoom_halos']} "
                f"morphology_quantity {row['morph_quantity']} "
            )
            if row["morph_quantity"] == "quad":
                line += (
                    f"raytrace_camera {row['rt_camera']} "
                    f"quad_half_width_ckpc {row['quad_half_ckpc']:.1f} "
                    f"quad_tau_LyC_median {row['quad_tau_median']:.4e} "
                    f"quad_tau_gt1_area_frac {row['quad_tau_opaque_frac']:.5f} "
                    f"quad_NH_median_pcm2 {row['quad_NH_median']:.4e}\n"
                )
            elif row["morph_quantity"] == "rt":
                line += (
                    f"raytrace_camera {row['rt_camera']}/{row['rt_n_cameras']} "
                    f"raytrace_cos_to_slab_axis {row['rt_cos_axis']:.3f} "
                    f"raytrace_half_width_ckpc {row['rt_half_ckpc']:.1f} "
                    f"raytrace_NH_pcm2_med_max {row['rt_nh_med']:.6e} "
                    f"{row['rt_nh_max']:.6e} "
                    f"raytrace_xHI_med {row['rt_xhi_med']:.6e} "
                    f"raytrace_alpha_mean {row['rt_alpha_mean']:.3f} "
                )
            else:
                line += (
                    f"morphology_zoom_ckpc {float(args.galaxy_zoom_ckpc):.1f} "
                    f"morphology_npix {int(args.galaxy_npix)} "
                    f"morphology_smooth_pixels {row['smooth_pixels']:.2f} "
                    f"kernel_sigma_pix_med_p95 {row['kernel_sigma_med']:.2f} "
                    f"{row['kernel_sigma_p95']:.2f} "
                )
            if row["morph_quantity"] in ("rt", "quad"):
                line += "" if row["morph_quantity"] == "quad" else "\n"
            elif row["morph_quantity"] in ("sbha", "sbhb"):
                sb_summary_label = "Ha" if row["morph_summary_key"] == "sbha" else "Hb"
                line += (
                    f"gas_particles_total {row['gas_n_total']} "
                    f"gas_particles_plotted {row['gas_n_plot']} "
                    f"gas_mass_plot_Msun {row['gas_mass_plot']:.6e} "
                    f"halpha_lum_plot_erg_s {row['halpha_lum_plot']:.6e} "
                    f"ionized_mass_frac_plot {row['ionized_mass_frac_plot']:.6f} "
                    f"morphology_gas_max_sigma_pixels {row['gas_max_sigma_pixels']:.2f} "
                    f"logSB{sb_summary_label}_med_p95 {row['morph_log_med']:.4f} "
                    f"{row['morph_log_p95']:.4f}\n"
                )
            else:
                line += (
                    f"morphology_ion_max_sigma_pixels {row['ion_max_sigma_pixels']:.2f} "
                    f"stellar_particles_total {row['star_n_total']} "
                    f"stellar_particles_plotted {row['star_n_plot']} "
                    f"stellar_mass_plot_Msun {row['stellar_mass_plot']:.6e} "
                    f"ionizing_lum_plot_phot_s {row['ion_lum_plot']:.6e} "
                    f"young_star_lt10_total_plot {row['young_star_lt10_total']} "
                    f"{row['young_star_lt10_plot']} "
                    f"young_star_lt50_total_plot {row['young_star_lt50_total']} "
                    f"{row['young_star_lt50_plot']} "
                    f"logSBion_med_p95 {row['morph_log_med']:.4f} "
                    f"{row['morph_log_p95']:.4f}\n"
                )
            fh.write(line)
        if args.patch_quantity == "nhi_column":
            fin = np.isfinite(nhi_col_patch) & (nhi_col_patch > 0.0)
            p5, p50, p95 = np.nanpercentile(nhi_col_patch[fin], [5, 50, 95])
            lls = float(np.mean(nhi_col_patch[fin] > 1.0 / SIGMA_HI_LYC))
            fh.write(
                f"patch_NHI_pcm2 source {'patch_window' if win_patch is not None else 'island_window'} "
                f"depth_cMpc {patch_col_depth_cmpc:.3f} p5_p50_p95 {p5:.4e} {p50:.4e} {p95:.4e} "
                f"LLS_area_frac {lls:.4f} scale_vmin_vmax {norm_nhi_col.vmin:.4e} {norm_nhi_col.vmax:.4e}\n"
            )
        if mid is not None:
            fin = np.isfinite(mid["col"]) & (mid["col"] > 0.0)
            p5, p50, p95 = np.nanpercentile(mid["col"][fin], [5, 50, 95])
            lls = float(np.mean(mid["col"][fin] > 1.0 / SIGMA_HI_LYC))
            ex = mid["ext"]
            n_src = int(np.count_nonzero(
                (mid["x"] >= ex[0]) & (mid["x"] <= ex[1]) & (mid["y"] >= ex[2]) & (mid["y"] <= ex[3])
                & np.isfinite(mid["fesc"]) & (mid["m200"] > 3e8) & (mid["nesc"] > 0.0)
            ))
            fh.write(
                f"mid_window {args.mid_window} crop_cMpc {ex[0]:.3f} {ex[1]:.3f} {ex[2]:.3f} {ex[3]:.3f} "
                f"island_local_box {' '.join(f'{v:.3f}' for v in mid['island_box'])} "
                f"pixel_ckpc {mid['pix_cmpc'] * 1000:.2f} depth_cMpc {mid['depth_cmpc']:.3f} "
                f"NHI_p5_p50_p95 {p5:.4e} {p50:.4e} {p95:.4e} LLS_area_frac {lls:.4f} "
                f"n_sources_plotted_mask {n_src}\n"
            )
        patch_encoding = {
            "excess": "patch_background_xHI_excess_at_fixed_column_LogNorm",
            "xhi_column": "patch_background_xHI_colour_gas_column_opacity",
            "nhi": "patch_background_nHI_physical_pcm3_LogNorm",
            "nhi_column": "patch_background_NHI_column_pcm2_LogNorm_tau912_contour",
        }[args.patch_quantity]
        fh.write(
            f"visual_encoding main_xHI {patch_encoding} "
            f"{'mid_inset_NHI_same_scale ' if mid is not None else ''}"
            f"object_panels_patch_high_low_morphology_{args.morph_quantity} "
            "patch_halo_points_color_resolved_fesc patch_halo_points_size_log_Ndot_esc_corr "
            "patch_markers_high_low_fesc_sources_inside_boundary_patch\n"
        )
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f"{stem}.pdf", TEXT_FIG_DIR / f"{stem.name}.pdf")
    shutil.copy2(f"{stem}.png", TEXT_FIG_DIR / f"{stem.name}.png")
    shutil.copy2(f"{stem}_summary.txt", TEXT_FIG_DIR / f"{stem.name}_summary.txt")
    print(f"[saved] {stem}.pdf")
    print(f"[saved] {stem}.png")


if __name__ == "__main__":
    main()
