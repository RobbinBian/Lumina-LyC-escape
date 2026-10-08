#!/usr/bin/env python3
"""Showcase with quartered galaxy panels (paper Fig. 1c).

A 2x2 grid of equally sized, gaplessly tiled square panels:

  top-left     neutral island, x_HI over the full 80 cMpc window
  top-right    ionization boundary zoom, gas overdensity with the f_esc halos
  bottom-left  the low-f_esc galaxy, split into four quadrants
  bottom-right the high-f_esc galaxy, split into four quadrants

The two galaxy panels use the TNG50 "four-petal" device: the object is centered,
so the quadrants meet at its core and each carries one link of the LyC escape
chain,

  upper-left   log N_HI        the absorber that blocks LyC
  upper-right  log SB_Halpha   the ionized gas that reprocesses it
  lower-left   log T           the hot channels that clear a path
  lower-right  log Sigma_ion   the stellar sources driving it

Resolution caveat, measured rather than assumed: these ~10^11 Msun halos hold
only ~2000 gas cells in total and span 15-17 resolution elements across the
150 ckpc field, so the quadrants show structure at the Voronoi-cell scale.  The
device is legible, but it cannot reach the detail of a TNG50-resolution box.

Colorbars live in the figure margins, so nothing overlaps the data and no
backing strips are needed.

Usage: python plot_showcase_quadrant.py [--snap 111]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_showcase_neutral_island import (  # noqa: E402
    CACHE_DIR,
    TEXT_STROKE,
    DEFAULT_GASPATH,
    DEFAULT_SIMPATH,
    HUBBLE,
    HYDROGEN_MASS_FRAC,
    MPC_CM,
    MSUN_G,
    OUT_DIR,
    PKPC_CM,
    PROTON_MASS_G,
    TEXT_FIG_DIR,
    HaloChoice,
    adaptive_particle_deposit,
    crop_extent,
    draw_halo_points,
    finite_limits,
    minimal_image,
    positive_limits,
    read_groupcat_row,
    read_parttype0_field,
    read_sim_meta,
    sci_label,
    set_log_cbar_ticks,
    stroked_text,
)

ALPHA_HA_CASEB_1E4 = 1.17e-13
H_ALPHA_ENERGY_ERG = 3.03e-12
SOLAR_METALLICITY = 0.0127
BOLTZMANN_ERG_K = 1.380649e-16
# EoS escape fraction, matching f_esc^ISM = 0.18 in the text.  The older
# showcase scripts hard-coded 0.1 here, which understated every quoted
# total escape fraction by a factor 1.8.
FESC_ISM = 0.18
LYC_CATALOG = Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc')
GAMMA_MINUS_1 = 2.0 / 3.0
HELIUM_MASS_FRAC = 1.0 - HYDROGEN_MASS_FRAC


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


def add_inset_cbar(ax, mappable, loc, label, *, ticksize=5.6, norm=None, above=True):
    """Thin colorbar inside a panel, TNG50 style, labelled on the map itself."""
    cax = ax.inset_axes(loc, zorder=30)
    cb = plt.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("white")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=ticksize, colors="white", length=1.6, width=0.5, pad=1.0)
    if not above:
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
    if isinstance(norm, LogNorm):
        set_log_cbar_ticks(cb, norm)
    cb.ax.minorticks_off()
    for tick in cb.ax.get_xticklabels():
        tick.set_path_effects(TEXT_STROKE)
    cax.set_title(label, fontsize=ticksize + 0.9, color="white", pad=2.6)
    cax.title.set_path_effects(TEXT_STROKE)
    return cb


def add_edge_cbar(fig, mappable, rect, label, *, ticksize=7.0, norm=None):
    """Colorbar in the white figure margin: no backing, nothing to overlap."""
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("0.25")
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=ticksize, colors="0.15", length=2.2, pad=1.4)
    cax.set_title(label, fontsize=ticksize + 0.8, color="0.15", pad=3.6)
    if isinstance(norm, LogNorm):
        set_log_cbar_ticks(cb, norm)
    cb.ax.minorticks_off()
    # set_log_cbar_ticks strokes its labels for dark backgrounds; on the white
    # margin that stroke turns dark text into black smears.
    for tick in cb.ax.get_xticklabels():
        tick.set_path_effects([])
    return cb


def scale_bar(ax, lo, span, length, label, *, frac_x=0.06, frac_y=0.135, lw=1.9):
    x0 = lo[0] + frac_x * span
    y0 = lo[1] + frac_y * span
    cap = 0.006 * span
    ax.plot([x0 - cap, x0 + length + cap], [y0, y0], color="0.08", lw=lw + 1.8,
            solid_capstyle="butt", zorder=19, alpha=0.8)
    ax.plot([x0, x0 + length], [y0, y0], color="white", lw=lw,
            solid_capstyle="butt", zorder=20)
    stroked_text(ax, x0 + 0.5 * length, y0 + 0.016 * span, label, color="white",
                 fontsize=8.4, ha="center", va="bottom", zorder=21)


def build_quadrant_maps(
    *,
    snap: int,
    simpath: Path,
    gaspath: Path,
    gid: int,
    z: float,
    fov_ckpc: float,
    npix: int,
    projection_axis: int,
    smooth_pixels: float,
    gas_max_sigma_pixels: float,
    ratio_smooth_pixels: float = 1.5,
    ratio_neighbor_count: int = 32,
) -> dict[str, object]:
    """All four quadrant maps for one halo, on a single common centre.

    Every quantity is referred to GroupPos rather than to its own light- or
    mass-weighted centroid.  The per-quantity builders in
    plot_showcase_neutral_island each recentre internally (gas on the Halpha
    centroid, stars on the brightest ionizing particle), which differ by up to
    0.13 R200 for these massive halos; that is harmless for a single map but
    would misalign the four quadrants against each other and against the R200
    circle, which is exactly what the four-petal device cannot tolerate.
    """
    meta = read_sim_meta(snap, simpath)
    offset_type = np.asarray(
        read_groupcat_row(simpath, snap, "Group", "GroupOffsetType", gid), dtype=np.int64
    )
    len_type = np.asarray(
        read_groupcat_row(simpath, snap, "Group", "GroupLenType", gid), dtype=np.int64
    )
    center_code = np.asarray(
        read_groupcat_row(simpath, snap, "Group", "GroupPos", gid), dtype=np.float64
    )
    center_ckpc = (center_code % meta["box_code"]) / meta["h"]
    axes = [a for a in (0, 1, 2) if a != projection_axis]
    half = 0.5 * float(fov_ckpc)

    # ---- gas: N_HI, temperature, Halpha ------------------------------------
    gas_offset, gas_len = int(offset_type[0]), int(len_type[0])
    if gas_len <= 0:
        raise RuntimeError(f"gid {gid} has no PartType0 particles.")
    coords = read_parttype0_field(gaspath, snap, "IntCoordinates", gas_offset, gas_len).astype(np.float64)
    mass = read_parttype0_field(gaspath, snap, "Masses", gas_offset, gas_len).astype(np.float64)
    density = read_parttype0_field(gaspath, snap, "Density", gas_offset, gas_len).astype(np.float64)
    xhii = read_parttype0_field(gaspath, snap, "HII_Fraction", gas_offset, gas_len).astype(np.float64)
    uint = read_parttype0_field(gaspath, snap, "InternalEnergy", gas_offset, gas_len).astype(np.float64)
    zmet = read_parttype0_field(gaspath, snap, "GFM_Metallicity", gas_offset, gas_len).astype(np.float64)

    delta = minimal_image(coords * meta["coord_factor_ckpc"] - center_ckpc[None, :], meta["box_ckpc"])
    mass_g = mass * meta["mass_unit_msun"] * MSUN_G
    rho_g_cm3 = density * 1.0e10 * meta["h"] ** 2 * (1.0 + z) ** 3 * MSUN_G / (PKPC_CM**3)
    xhii = np.clip(xhii, 0.0, 1.0)
    good = (
        np.all(np.isfinite(delta), axis=1)
        & np.isfinite(mass_g) & (mass_g > 0.0)
        & np.isfinite(rho_g_cm3) & (rho_g_cm3 > 0.0)
        & np.isfinite(xhii) & np.isfinite(uint) & (uint > 0.0)
        & np.isfinite(zmet)
    )
    if not np.any(good):
        raise RuntimeError(f"gid {gid} has no usable gas particles.")
    delta, mass_g, rho_g_cm3 = delta[good], mass_g[good], rho_g_cm3[good]
    xhii, uint, zmet = xhii[good], uint[good], np.maximum(zmet[good], 0.0)

    n_h = HYDROGEN_MASS_FRAC * rho_g_cm3 / PROTON_MASS_G
    volume_cm3 = mass_g / rho_g_cm3
    lum_ha = ALPHA_HA_CASEB_1E4 * H_ALPHA_ENERGY_ERG * (xhii * n_h) ** 2 * volume_cm3
    lum_ha = np.where(np.isfinite(lum_ha) & (lum_ha > 0.0), lum_ha, 0.0)
    mu = (HYDROGEN_MASS_FRAC + 4.0 * HELIUM_MASS_FRAC) / (
        HYDROGEN_MASS_FRAC * (1.0 + xhii) + HELIUM_MASS_FRAC
    )
    temp_k = GAMMA_MINUS_1 * uint * 1.0e10 * mu * PROTON_MASS_G / BOLTZMANN_ERG_K

    keep = (np.abs(delta[:, axes[0]]) <= half) & (np.abs(delta[:, axes[1]]) <= half)
    if not np.any(keep):
        raise RuntimeError(f"gid {gid} has no gas inside the {fov_ckpc:.0f} ckpc field.")
    x, y = delta[keep, axes[0]], delta[keep, axes[1]]
    dep = dict(half_width=half, npix=int(npix), min_sigma_pixels=float(smooth_pixels),
               neighbor_count=8, max_sigma_pixels=float(gas_max_sigma_pixels))
    mass_hi_g = mass_g[keep] * (1.0 - xhii[keep]) * HYDROGEN_MASS_FRAC
    hist_hi, _ = adaptive_particle_deposit(x, y, mass_hi_g, **dep)
    hist_ha, _ = adaptive_particle_deposit(x, y, lum_ha[keep], **dep)
    # The temperature ratio needs a kernel spanning many cells, not just a few:
    # where one cell dominates the quotient it collapses to that cell's own
    # temperature and the Arepo mesh shows through as flat-topped patches.  Keying
    # the kernel to a more distant neighbour makes it scale with the local cell
    # size automatically, so the dense centre stays sharp while the coarse
    # outskirts blend.  Both halves use the identical kernel, so the ratio is
    # unbiased.
    dep_ratio = dict(dep, neighbor_count=int(ratio_neighbor_count))
    hist_m, _ = adaptive_particle_deposit(x, y, mass_g[keep], **dep_ratio)
    hist_mt, _ = adaptive_particle_deposit(x, y, mass_g[keep] * temp_k[keep], **dep_ratio)
    hist_mz, _ = adaptive_particle_deposit(x, y, mass_g[keep] * zmet[keep], **dep_ratio)
    hist_m_raw, _ = adaptive_particle_deposit(x, y, mass_g[keep], **dep)

    pixel_cm = (float(fov_ckpc) / int(npix)) / (1.0 + z) * PKPC_CM
    pixel_pc = (float(fov_ckpc) / int(npix)) / (1.0 + z) * 1000.0

    def _log(arr, mask):
        out = np.full_like(arr, np.nan, dtype=np.float64)
        out[mask] = np.log10(arr[mask])
        return out

    n_hi_col = hist_hi / PROTON_MASS_G / max(pixel_cm**2, 1e-30)
    log_n_hi = _log(n_hi_col, n_hi_col > 0.0)
    sb_ha = hist_ha / max(pixel_pc**2, 1e-30)
    log_sb_ha = _log(sb_ha, sb_ha > 0.0)
    # Temperature is an intensive ratio, so wherever one cell dominates the
    # kernel sum the quotient collapses to that cell's own temperature and the
    # map turns into flat-topped patches with hard edges: the Arepo mesh showing
    # through.  Blurring numerator and denominator together (which leaves the
    # ratio unbiased) forces several cells into every quotient.  The extensive
    # maps (N_HI, Halpha, Sigma_ion) are plain sums and need no such treatment.
    if float(ratio_smooth_pixels) > 0.0:
        hist_m = gaussian_filter(hist_m, float(ratio_smooth_pixels))
        hist_mt = gaussian_filter(hist_mt, float(ratio_smooth_pixels))
        hist_mz = gaussian_filter(hist_mz, float(ratio_smooth_pixels))
    with np.errstate(invalid="ignore", divide="ignore"):
        temp_map = np.where(hist_m > 0.0, hist_mt / np.maximum(hist_m, 1e-300), np.nan)
        # The wide kernel spreads weight past the real gas edge, so restrict the
        # map to where the narrow-kernel mass map says there is actually gas.
        # A mildly blurred coverage mask: the narrow kernel leaves pinholes
        # between cells that the wide-kernel ratio has perfectly good values for,
        # and those pinholes show up as black specks.
        covered_soft = gaussian_filter((hist_m_raw > 0.0).astype(np.float64), 1.5) > 0.05
        temp_map = np.where(covered_soft, temp_map, np.nan)
        zmet_map = np.where(hist_m > 0.0, hist_mz / np.maximum(hist_m, 1e-300), np.nan)
        zmet_map = np.where(covered_soft, zmet_map, np.nan)
    m_t = np.isfinite(temp_map) & (temp_map > 0.0)
    log_temp = _log(np.where(m_t, temp_map, 1.0), m_t)
    # Metallicity in solar units, the dust proxy of Section 5.3.
    zsun = zmet_map / SOLAR_METALLICITY
    m_z = np.isfinite(zsun) & (zsun > 0.0)
    log_zmet = _log(np.where(m_z, zsun, 1.0), m_z)

    return {
        "covered": covered_soft,
        "log_n_hi": log_n_hi,
        "log_sb_ha": log_sb_ha,
        "log_temp": log_temp,
        "log_zmet": log_zmet,
        "n_gas_plot": int(keep.sum()),
        "zmet_log_med": float(np.nanmedian(log_zmet)),
        "n_hi_log_med": float(np.nanmedian(log_n_hi)),
        "n_hi_log_p95": float(np.nanpercentile(log_n_hi[np.isfinite(log_n_hi)], 95.0)),
        "temp_log_med": float(np.nanmedian(log_temp)),
        "sbha_log_med": float(np.nanmedian(log_sb_ha)),
        "hi_mass_plot": float(np.sum(mass_hi_g) / MSUN_G),
    }


def lookup_catalog(snap: int, variant: str, gids: list[int]) -> dict[int, dict]:
    """Per-halo properties straight from the LyC catalog.

    The massive pair does not sit inside the cached island window, so their
    masses, radii and photon rates cannot come from win_island_halos.
    """
    import h5py

    path = LYC_CATALOG / f"ion_{snap:03d}_{variant}.hdf5"
    out: dict[int, dict] = {}
    with h5py.File(path, "r") as f:
        all_gid = f["gid"][:]
        for g in gids:
            i = int(np.searchsorted(all_gid, g))
            if i >= all_gid.size or int(all_gid[i]) != g:
                raise RuntimeError(f"gid {g} not present in {path}")
            out[g] = {
                "row": i,
                "m200_code": float(f["M_200"][i]),
                "r200_ckpc_h": float(f["R_200"][i]),
                "fesc_resolved": float(f["f_esc"][i]),
                "ndot_int_corr": float(f["Ndot_int_corr"][i]),
                "ndot_esc_corr": float(f["Ndot_esc_corr"][i]),
                "mstar_code": float(f["M_stars"][i]),
            }
    return out


def coverage_aperture(covered: np.ndarray, half: float, *, fill=0.995, taper=0.12,
                      force_radius: float | None = None):
    """Radius out to which the map is essentially complete, plus a soft edge.

    The gas of a FoF group ends on a ragged percolation surface, which projects
    into a sawtooth outline.  Rather than pretend there is data beyond it, the
    map is shown inside the largest radius that is still ~fully covered and is
    faded out over the outermost `taper` of that radius, so the panel ends on a
    clean circular falloff instead of a torn edge.
    """
    n = covered.shape[0]
    c = 0.5 * (n - 1)
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - c, yy - c) / (0.5 * n) * half

    edges = np.linspace(0.0, half, 64)
    r_fill = half
    for lo, hi in zip(edges[:-1], edges[1:]):
        shell = (r >= lo) & (r < hi)
        if shell.sum() == 0:
            continue
        if covered[shell].mean() < fill:
            r_fill = lo
            break
    if force_radius is not None:
        r_fill = float(force_radius)
    r_in = (1.0 - taper) * r_fill
    alpha = np.clip((r_fill - r) / max(r_fill - r_in, 1e-9), 0.0, 1.0)
    return r_fill, alpha


def quadrant_slice(arr: np.ndarray, which: str, half: float):
    """One quadrant of a centered square map, with its own extent.

    Slicing beats masking the full frame with NaN: imshow paints masked pixels
    in the colormap's "bad" colour, which is opaque, so four overlaid full-frame
    images would simply bury each other.
    """
    nx, ny = arr.shape
    hx, hy = nx // 2, ny // 2
    sub = {"ul": arr[:hx, hy:], "ur": arr[hx:, hy:],
           "ll": arr[:hx, :hy], "lr": arr[hx:, :hy]}[which]
    ext = {"ul": (-half, 0.0, 0.0, half), "ur": (0.0, half, 0.0, half),
           "ll": (-half, 0.0, -half, 0.0), "lr": (0.0, half, -half, 0.0)}[which]
    return sub, ext


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--variant", default="dtm")
    p.add_argument("--patch-bounds", type=float, nargs=4, default=[32.5, 46.5, 40.6, 54.6])
    p.add_argument("--galaxy-zoom-ckpc", type=float, default=1090.0,
                   help="panel side length; 2 R200 by default so the R200 circle is\n                        inscribed. A side of R200 instead keeps the complete-data\n                        radius at 0.98 of the half-width, but R200 then falls outside")
    p.add_argument("--galaxy-npix", type=int, default=512)
    p.add_argument("--morph-smooth-pixels", type=float, default=1.0)
    p.add_argument("--morph-gas-max-sigma-pixels", type=float, default=24.0)
    p.add_argument("--aperture", action="store_true",
                   help="fade the edge to the complete-data radius; unnecessary\n                        once the field is inside 0.5 R200, where gas is complete")
    p.add_argument("--aperture-fill", type=float, default=0.995,
                   help="coverage fraction defining the complete-data radius")
    p.add_argument("--aperture-taper", type=float, default=0.06,
                   help="fraction of that radius over which the edge fades out")
    p.add_argument("--ratio-neighbor-count", type=int, default=32,
                   help="neighbour rank setting the temperature kernel width")
    p.add_argument("--ratio-smooth-pixels", type=float, default=1.5,
                   help="extra blur applied to both halves of the temperature ratio")
    p.add_argument("--simpath", type=Path, default=DEFAULT_SIMPATH)
    p.add_argument("--gaspath", type=Path, default=DEFAULT_GASPATH)
    p.add_argument("--max-patch-points", type=int, default=160)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    patch_bounds = tuple(float(v) for v in args.patch_bounds)
    # Two of the most massive halos in the box, matched in mass to 2% but
    # separated by 20x in resolved escape fraction, so the contrast cannot be
    # attributed to mass.  Bottom-left is "low", bottom-right is "high".
    choices = [
        HaloChoice("low", halo_index=-1, gid=27, subhalo_id=None, edgecolor="#5ed2ff"),
        HaloChoice("high", halo_index=-1, gid=23, subhalo_id=None, edgecolor="#ffde59"),
    ]

    cache_path = CACHE_DIR / f"showcase_slab_snap{args.snap:03d}_{args.variant}_windows.npz"
    with np.load(cache_path) as c:
        z = float(c["redshift"])
        imeta = c["win_island_meta"]
        box = float(imeta[2]) / 1000.0 / HUBBLE
        wm = c["win_island_m"].astype(np.float64)
        wh = c["win_island_mHI"].astype(np.float64)
        pts = c["win_island_halos"].astype(np.float64)
        axis = int(c["axis"])
        depth_ckpc_h = float(c["depth"])

    with np.errstate(invalid="ignore", divide="ignore"):
        xhi = np.where(wm > 0.0, wh / np.maximum(wm, 1e-30), np.nan)
        delta_gas = np.where(wm > 0.0, wm / max(wm.mean(), 1e-30), np.nan)

    local_x = pts[:, 0] / 1000.0 / HUBBLE
    local_y = pts[:, 1] / 1000.0 / HUBBLE
    m200 = pts[:, 2] * 1e10 / HUBBLE
    nesc, nint = pts[:, 3], pts[:, 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        fesc = FESC_ISM * np.where(nint > 0.0, nesc / np.maximum(nint, 1e-30), np.nan)

    print("[build] galaxy maps", flush=True)
    meta = read_sim_meta(args.snap, args.simpath)
    cat = lookup_catalog(args.snap, args.variant, [c.gid for c in choices])
    code_to_msun = 1e10 / meta["h"]
    gal = {
        c.label: {
            "m200": cat[c.gid]["m200_code"] * code_to_msun,
            "mstar": cat[c.gid]["mstar_code"] * code_to_msun,
            "r200": cat[c.gid]["r200_ckpc_h"] / meta["h"],
            "fesc": FESC_ISM * cat[c.gid]["ndot_esc_corr"]
                    / max(cat[c.gid]["ndot_int_corr"], 1e-30),
            "fesc_resolved": cat[c.gid]["fesc_resolved"],
            "ndot_int_corr": cat[c.gid]["ndot_int_corr"],
            "m200_code": cat[c.gid]["m200_code"],
        }
        for c in choices
    }
    maps, r200_ckpc = {}, {}
    for ch in choices:
        r200_ckpc[ch.label] = gal[ch.label]["r200"]
        maps[ch.label] = build_quadrant_maps(
            snap=args.snap, simpath=args.simpath, gaspath=args.gaspath, gid=ch.gid, z=z,
            fov_ckpc=float(args.galaxy_zoom_ckpc), npix=int(args.galaxy_npix),
            projection_axis=axis, smooth_pixels=float(args.morph_smooth_pixels),
            gas_max_sigma_pixels=float(args.morph_gas_max_sigma_pixels),
            ratio_smooth_pixels=float(args.ratio_smooth_pixels),
            ratio_neighbor_count=int(args.ratio_neighbor_count),
        )
        m = maps[ch.label]
        print(f"  [ok] {ch.label}: {m['n_gas_plot']:,} gas cells, "
              f"logZ_med {m['zmet_log_med']:.2f}", flush=True)

    setup_style()
    fig = plt.figure(figsize=(7.25, 7.27), facecolor="white")
    fig_w, fig_h = fig.get_size_inches()
    fig_ar = fig_w / fig_h

    x0, x1 = 0.005, 0.995
    cell = 0.5 * (x1 - x0)
    cell_h = cell * fig_ar
    y0 = 0.005
    ax_tl = fig.add_axes([x0, y0 + cell_h, cell, cell_h])
    ax_tr = fig.add_axes([x0 + cell, y0 + cell_h, cell, cell_h])
    ax_gal = {
        choices[0].label: fig.add_axes([x0, y0, cell, cell_h]),
        choices[1].label: fig.add_axes([x0 + cell, y0, cell, cell_h]),
    }

    # ---- top-left: neutral island -----------------------------------------
    cm_xhi = plt.get_cmap("viridis").copy()
    cm_xhi.set_bad("0.08")
    norm_xhi = LogNorm(vmin=1e-5, vmax=1.0)
    im_xhi = ax_tl.imshow(np.clip(xhi, 1e-5, 1.0).T, origin="lower",
                          extent=(0.0, box, 0.0, box), norm=norm_xhi, cmap=cm_xhi,
                          interpolation="nearest", rasterized=True)
    ax_tl.add_patch(
        Rectangle((patch_bounds[0], patch_bounds[2]),
                  patch_bounds[1] - patch_bounds[0], patch_bounds[3] - patch_bounds[2],
                  fill=False, edgecolor="white", linewidth=1.15, zorder=15)
    )
    ax_tl.set_xlim(0.0, box)
    ax_tl.set_ylim(0.0, box)
    stroked_text(ax_tl, 0.035, 0.965, rf"$z = {z:.2f}$", transform=ax_tl.transAxes,
                 color="white", fontsize=12.5, ha="left", va="top")
    scale_bar(ax_tl, (0.0, 0.0), box, 10.0, "10 cMpc")

    # ---- top-right: boundary zoom, n_HI + halos ----------------------------
    delta_patch, patch_ext = crop_extent(delta_gas, box, patch_bounds)
    cm_delta = plt.get_cmap("magma").copy()
    cm_delta.set_bad("0.03")
    norm_delta = LogNorm(*positive_limits([delta_patch], pct=(0.5, 99.5), fallback=(0.1, 30.0)))
    im_delta = ax_tr.imshow(delta_patch.T, origin="lower", extent=patch_ext, norm=norm_delta,
                            cmap=cm_delta, interpolation="none", resample=False, rasterized=True)
    patch_mask = (
        (local_x >= patch_bounds[0]) & (local_x <= patch_bounds[1])
        & (local_y >= patch_bounds[2]) & (local_y <= patch_bounds[3])
        & np.isfinite(fesc) & (m200 > 3e8) & (nesc > 0.0)
    )
    cm_fesc = plt.get_cmap("coolwarm").copy()
    norm_fesc = Normalize(vmin=0.0, vmax=FESC_ISM)
    sc = draw_halo_points(ax_tr, local_x=local_x, local_y=local_y, fesc=fesc, nesc=nesc,
                          mask=patch_mask, cmap=cm_fesc, norm=norm_fesc,
                          max_points=args.max_patch_points)
    pw = patch_bounds[1] - patch_bounds[0]
    ph = patch_bounds[3] - patch_bounds[2]
    ax_tr.set_xlim(patch_bounds[0], patch_bounds[1])
    ax_tr.set_ylim(patch_bounds[2], patch_bounds[3])
    scale_bar(ax_tr, (patch_bounds[0], patch_bounds[2]), pw, 2.0, "2 cMpc")

    # ---- bottom row: the two galaxies, quartered ---------------------------
    cm_morph = LinearSegmentedColormap.from_list(
        "halpha_glow",
        ["#030000", "#170200", "#3b0600", "#7a1200", "#c83205", "#ff9b1a", "#fff1a0"],
    )
    cm_zmet = plt.get_cmap("YlGnBu_r").copy()
    cm_nhi_gal = plt.get_cmap("bone").copy()
    cm_temp = plt.get_cmap("inferno").copy()
    for cm in (cm_morph, cm_zmet, cm_nhi_gal, cm_temp):
        cm.set_bad("#04040a")

    def shared(key, arrays, pct, fallback):
        lo, hi = finite_limits(arrays, pct=pct, fallback=fallback)
        return Normalize(lo, max(lo + 1.0, hi))

    norm_q = {
        "ul": shared("ul", [maps[c.label]["log_n_hi"] for c in choices], (5.0, 99.7), (15.0, 22.0)),
        "ur": shared("ur", [maps[c.label]["log_sb_ha"] for c in choices], (3.0, 99.7), (29.0, 37.0)),
        "ll": shared("ll", [maps[c.label]["log_temp"] for c in choices], (2.0, 99.8), (3.8, 6.5)),
        "lr": shared("lr", [maps[c.label]["log_zmet"] for c in choices], (2.0, 99.5), (-3.0, 0.0)),
    }
    cmap_q = {"ul": cm_nhi_gal, "ur": cm_morph, "ll": cm_temp, "lr": cm_zmet}

    half = 0.5 * float(args.galaxy_zoom_ckpc)
    # One aperture for both panels: the smaller of the two complete-data radii,
    # so the pair stays directly comparable rather than being cropped differently.
    r_common = min(
        coverage_aperture(np.asarray(maps[c.label]["covered"]), half,
                          fill=float(args.aperture_fill),
                          taper=float(args.aperture_taper))[0]
        for c in choices
    )
    print(f"[aperture] common complete-data radius {r_common:.0f} ckpc", flush=True)
    quad_im = {}
    aperture = {}
    for ch in choices:
        ax = ax_gal[ch.label]
        if not args.aperture:
            alpha_map = np.ones_like(np.asarray(maps[ch.label]["log_n_hi"]))
        else:
            _, alpha_map = coverage_aperture(
                np.asarray(maps[ch.label]["covered"]), half,
                fill=float(args.aperture_fill), taper=float(args.aperture_taper),
                force_radius=r_common,
            )
        aperture[ch.label] = r_common
        source = {
            "ul": np.asarray(maps[ch.label]["log_n_hi"], dtype=np.float64),
            "ur": np.asarray(maps[ch.label]["log_sb_ha"], dtype=np.float64),
            "ll": np.asarray(maps[ch.label]["log_temp"], dtype=np.float64),
            "lr": np.asarray(maps[ch.label]["log_zmet"], dtype=np.float64),
        }
        for key, arr in source.items():
            sub, ext = quadrant_slice(arr, key, half)
            a_sub, _ = quadrant_slice(alpha_map, key, half)
            im = ax.imshow(sub.T, origin="lower", extent=ext, norm=norm_q[key],
                           cmap=cmap_q[key], interpolation="bilinear",
                           alpha=a_sub.T, rasterized=True)
            quad_im.setdefault(key, im)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.axhline(0.0, color="white", lw=0.55, alpha=0.75, zorder=12)
        ax.axvline(0.0, color="white", lw=0.55, alpha=0.75, zorder=12)
        # R200 itself, unlabelled.  It only fits when the panel side is 2 R200,
        # which is what --galaxy-zoom-ckpc defaults to for that reason.
        ax.add_patch(Circle((0.0, 0.0), r200_ckpc[ch.label], fill=False,
                            edgecolor="white", linewidth=0.9, alpha=0.8, zorder=13))
        stroked_text(ax, 0.030, 0.525, ch.label, transform=ax.transAxes,
                     color=ch.edgecolor, fontsize=11.5, ha="left", va="bottom")
    scale_bar(ax_gal[choices[1].label], (-half, -half), 2.0 * half, 100.0, "100 ckpc",
              frac_y=0.175)

    for ax in ax_gal.values():
        ax.set_facecolor("#04040a")
    for ax in (ax_tl, ax_tr, *ax_gal.values()):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(0.9)

    # ---- colorbars in the margins ------------------------------------------
    # ---- colorbars inside their own panels ---------------------------------
    BAR_H = 0.0105
    add_inset_cbar(ax_tl, im_xhi, (0.055, 0.045, 0.34, BAR_H), r"$x_{\rm HI}$", norm=norm_xhi)
    add_inset_cbar(ax_tr, sc, (0.055, 0.045, 0.30, BAR_H), r"$f_{\rm esc}$")
    add_inset_cbar(ax_tr, im_delta, (0.615, 0.045, 0.34, BAR_H),
                   r"$\rho_{\rm gas}/\langle\rho_{\rm gas}\rangle$", norm=norm_delta)
    labels = {
        "ul": r"$\log N_{\rm HI}$",
        "ur": r"$\log {\rm SB}_{\rm H\alpha}$",
        "ll": r"$\log T\ [{\rm K}]$",
        "lr": r"$\log Z\ [Z_\odot]$",
    }
    # Each quadrant is labelled along the panel edge it touches, so the reader
    # never has to look outside the panel to decode a colour.
    # low and high share every colour scale, so each bar is drawn once, placed
    # beside the quadrant it belongs to: left-hand quadrants on the left panel,
    # right-hand quadrants on the right one.
    lo_lab, hi_lab = choices[0].label, choices[1].label
    slots = {
        "ul": (lo_lab, 0.055, 0.958, True),
        "ll": (lo_lab, 0.055, 0.030, False),
        "ur": (hi_lab, 0.615, 0.958, True),
        "lr": (hi_lab, 0.615, 0.030, False),
    }
    for key, (panel, bx, by, above) in slots.items():
        add_inset_cbar(ax_gal[panel], quad_im[key], (bx, by, 0.33, BAR_H),
                       labels[key], ticksize=5.2, above=above)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"fig00c_showcase_quadrant_snap{args.snap:03d}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{stem}.png", dpi=420, bbox_inches="tight", pad_inches=0.02)
    with open(f"{stem}_summary.txt", "w") as fh:
        fh.write(f"snap {args.snap:03d} z {z:.6f} variant {args.variant}\n")
        fh.write("layout 2x2_equal_gapless tl=xHI_window tr=nHI_patch+fesc "
                 "bl=low_quadrants br=high_quadrants\n")
        fh.write("galaxy_quadrants ul=logNHI ur=logSBHa ll=logT lr=logZ\n")
        fh.write(f"galaxy_fov_ckpc {args.galaxy_zoom_ckpc:.1f} npix {args.galaxy_npix}\n")
        for key in ("ul", "ur", "ll", "lr"):
            fh.write(f"quadrant {key} vmin {norm_q[key].vmin:.4f} vmax {norm_q[key].vmax:.4f}\n")
        for ch in choices:
            g = h_ = maps[ch.label]
            fh.write(
                f"{ch.label} gid {ch.gid} Mhalo_Msun {gal[ch.label]['m200']:.6e} "
                f"Mstar_Msun {gal[ch.label]['mstar']:.6e} "
                f"fesc_total {gal[ch.label]['fesc']:.6f} "
                f"fesc_resolved {gal[ch.label]['fesc_resolved']:.6f} "
                f"R200_ckpc {r200_ckpc[ch.label]:.2f} aperture_ckpc {aperture[ch.label]:.1f} "
                f"gas_cells_in_field {g['n_gas_plot']:d} logZ_med {g['zmet_log_med']:.4f} "
                f"logNHI_med {g['n_hi_log_med']:.4f} logNHI_p95 {g['n_hi_log_p95']:.4f} "
                f"logT_med {g['temp_log_med']:.4f} HI_mass_Msun {g['hi_mass_plot']:.6e} "
                f"logSBHa_med {h_['sbha_log_med']:.4f}\n"
            )
    print(f"[saved] {stem}.pdf")

    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext_ in ("pdf", "png"):
        shutil.copy2(f"{stem}.{ext_}", TEXT_FIG_DIR / f"{stem.name}.{ext_}")
    shutil.copy2(f"{stem}_summary.txt", TEXT_FIG_DIR / f"{stem.name}_summary.txt")


if __name__ == "__main__":
    main()
