#!/usr/bin/env python3
"""
Representative LyC escape products for individual massive halos.

Shows all three per-halo data products released with the catalog: the
frequency-resolved escape spectra, the polar-angle escape profiles about the
stellar and cold-gas spin axis, and the HEALPix escape sky map.  The catalog
only contains ionizing spectral bins (lambda <= 912 A).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import shutil

import h5py
import hdf5plugin  # noqa: F401
import healpy as hp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as mpe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"

SNAP = 80  # default z = 6.99057; use --snap 97 for z = 5.99049
EV_TO_ANGSTROM = 12398.4193
NSIDE_MAP = 10  # matches n_side_map in the COLT config (RING ordering)
# Subgrid ISM escape fraction applied to the resolved COLT values, so that
# everything plotted here is the total f_esc^ISM * f_esc used throughout the
# paper rather than the resolved-only quantity.
F_ESC_CLOUD = 0.18

# Spectral-bin reliability: solid curves where the intrinsic BPASS density
# exceeds RELIABLE_FRAC of its peak; a dashed low-count extension down to
# EXTENDED_FRAC, i.e. through
# the ~2 dex intrinsic cliff below ~250 A and past the HeII edge, where the
# Monte Carlo f_esc is noisy but still tracks the fig07p band values.
RELIABLE_FRAC = 3.0e-4
EXTENDED_FRAC = 1.5e-5

# Palette of the paper series (plot_modern_astrophysics_series.py).  FID is
# the near-black fiducial reserved for reference curves, here the intrinsic
# spectrum.  The brightest source takes the purple of the most massive
# stellar-mass bin in fig18, so it keeps its identity across the two figures.
FID = "0.05"
CASE_COLORS = {
    "high": "#0072B2",
    "median": "0.45",
    "low": "#E69F00",
    "bright": "#6a3d9a",
}


@dataclass(frozen=True)
class HaloCase:
    key: str
    title: str
    row: int


# Tick/frame widths keep the fig22 (plot_env_ratio_curves.py) scale so the
# spines stay the same weight. Label and tick type sizes follow fig6
# (plot_fig5_fig6_catalog_style.plot_fig6): axes.labelsize 11.76,
# tick labels 10.11. This figure is saved without bbox_inches at figsize
# width = \textwidth (7.1 in), so those rcParams are the on-page sizes.
# The secondary wavelength axis must inherit the same sizes -- an earlier
# 8.6 pt override made the top x-label look smaller than the y-label and
# the energy label.
_FIG22_SCALE = 12.97 / 8.7


def setup_style() -> None:
    """Axis label and tick sizes matched to fig6_style_photon_percentiles_catalog."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 10.99,
            "axes.labelsize": 11.76,
            "xtick.labelsize": 10.11,
            "ytick.labelsize": 10.11,
            "legend.fontsize": 9.46,
            "axes.linewidth": 0.78 * _FIG22_SCALE,
            "lines.linewidth": 1.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.width": 0.78 * _FIG22_SCALE,
            "ytick.major.width": 0.78 * _FIG22_SCALE,
            "xtick.minor.width": 0.55 * _FIG22_SCALE,
            "ytick.minor.width": 0.55 * _FIG22_SCALE,
            "xtick.major.size": 4.0 * _FIG22_SCALE,
            "ytick.major.size": 4.0 * _FIG22_SCALE,
            "xtick.minor.size": 2.2 * _FIG22_SCALE,
            "ytick.minor.size": 2.2 * _FIG22_SCALE,
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int = SNAP) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


def scalar_indices_for_massive(handle: h5py.File) -> np.ndarray:
    gid = np.asarray(handle["gid"], dtype=np.int64)
    massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
    order = np.argsort(gid)
    pos = np.searchsorted(gid[order], massive_gid)
    return order[pos]


def fold_mu_edge_to_face(mu: np.ndarray) -> np.ndarray:
    arr = np.asarray(mu, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    south = arr[:, :50]
    north = arr[:, 99:49:-1]
    return 0.5 * (south + north)[:, ::-1]


def top_bottom_anisotropy(map_values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(map_values, dtype=float), 0.0, None)
    p90 = np.nanpercentile(values, 90, axis=1)
    p10 = np.nanpercentile(values, 10, axis=1)
    return np.divide(p90, p10, out=np.full_like(p90, np.nan), where=p10 > 0.0)


def valid_spin_axis(l_flag: np.ndarray) -> np.ndarray:
    """L_hat is a real stars+cold-gas axis; 'failed'/'error:*' store the
    (0,0,1) fallback, so mu profiles for those halos are folded about an
    arbitrary box axis and must not be shown as spin-axis profiles."""
    return np.isin(l_flag, [b"stable_plateau", b"no_plateau_fallback", b"ok"])


def select_cases(handle: h5py.File, scalar_idx: np.ndarray) -> list[HaloCase]:
    h = float(handle.attrs["HubbleParam"])
    mvir = np.asarray(handle["M_200"][scalar_idx], dtype=float) * 1.0e10 / h
    ndot = np.asarray(handle["Ndot_int"][scalar_idx], dtype=float)
    fesc = np.asarray(handle["f_esc"][scalar_idx], dtype=float)
    anis = top_bottom_anisotropy(np.asarray(handle["map"], dtype=float))
    axis_ok = valid_spin_axis(np.asarray(handle["L_flag"][scalar_idx]))
    log_mvir = np.log10(mvir)

    mass_matched = (
        (log_mvir >= 11.45)
        & (log_mvir < 11.65)
        & np.isfinite(fesc)
        & np.isfinite(ndot)
        & (ndot > 0)
        & np.isfinite(anis)
        & axis_ok
    )
    rows = np.where(mass_matched)[0]

    # At each epoch select the largest sky contrast within the high/low
    # escape quartiles, together with the nearest-to-median control.
    fq = fesc[rows]
    hi_rows = rows[fq >= np.nanpercentile(fq, 75)]
    lo_rows = rows[fq <= np.nanpercentile(fq, 25)]
    high = int(hi_rows[np.nanargmax(anis[hi_rows])])
    low = int(lo_rows[np.nanargmax(anis[lo_rows])])
    median = int(rows[np.nanargmin(np.abs(fq - np.nanmedian(fq)))])

    bright_candidates = np.where(np.isfinite(ndot) & (ndot > 0) & (log_mvir >= 11.7))[0]
    bright_order = bright_candidates[np.argsort(ndot[bright_candidates])[::-1]]
    bright = int(next((row for row in bright_order if row not in {high, low, median}), bright_order[0]))

    return [
        HaloCase("high", r"High $f_{\rm esc}$, Mass-Matched", high),
        HaloCase("low", r"Low / Anisotropic, Mass-Matched", low),
        HaloCase("median", r"Median Control, Mass-Matched", median),
        HaloCase("bright", r"Bright LyC Source", bright),
    ]


def case_metadata(handle: h5py.File, scalar_idx: np.ndarray, row: int) -> dict[str, float | int | str]:
    h = float(handle.attrs["HubbleParam"])
    idx = int(scalar_idx[row])
    maps = np.asarray(handle["map"][row], dtype=float)
    anis = float(top_bottom_anisotropy(maps[None, :])[0])
    return {
        "gid": int(handle["massive_gid"][row]),
        "log_mvir": float(np.log10(handle["M_200"][idx] * 1.0e10 / h)),
        "log_mstar": float(np.log10(handle["M_stars"][idx] * 1.0e10 / h)),
        "log_ndot": float(np.log10(handle["Ndot_int"][idx])),
        "fesc": float(handle["f_esc"][idx]),
        "anis": anis,
        "l_flag": handle["L_flag"][idx].decode(),
    }


def case_curves(handle, dex_width, row):
    """(masked intrinsic density, escaped density, solid f_esc, dashed f_esc).

    Densities are peak-normalized and NaN below EXTENDED_FRAC of the peak so
    curves terminate instead of drawing a false floor.  f_esc(lambda) is split
    into a reliable solid segment and a low-count dashed extension (which
    includes the boundary bin so the two segments connect).
    """
    bin_ndot = np.asarray(handle["bin_Ndot"][row], dtype=float)
    bin_fesc = np.clip(np.asarray(handle["bin_f_esc"][row], dtype=float), 0.0, 1.0)
    intrinsic = np.divide(bin_ndot, dex_width, out=np.zeros_like(bin_ndot), where=dex_width > 0.0)
    norm = np.nanmax(intrinsic)
    if not np.isfinite(norm) or norm <= 0.0:
        norm = 1.0
    frac = intrinsic / norm
    reliable = frac > RELIABLE_FRAC
    extended = frac > EXTENDED_FRAC
    total_fesc = F_ESC_CLOUD * bin_fesc

    last_solid = np.max(np.where(reliable)[0]) if np.any(reliable) else -1
    dashed = extended & ~reliable
    if last_solid >= 0:
        dashed[last_solid] = True  # connect the segments
    return (
        np.where(extended, frac, np.nan),
        np.where(extended, frac * total_fesc, np.nan),
        np.where(reliable, total_fesc, np.nan),
        np.where(dashed, total_fesc, np.nan),
    )


def edge_marks(ax, labels: bool) -> None:
    # All three names sit at the top so the lower-left corner is free for the
    # redshift / Brightest Source labels.
    for ev, name in ((13.6, "HI"), (24.6, "HeI"), (54.4, "HeII")):
        ax.axvline(ev, color="0.78", lw=0.6 * _FIG22_SCALE, ls=":")
        if labels:
            ax.text(
                ev * (1.03 if ev < 20 else 0.97),
                0.985,
                name,
                rotation=90,
                ha="left" if ev < 20 else "right",
                va="top",
                fontsize=7.6,
                color="0.4",
                transform=ax.get_xaxis_transform(),
            )


def _ev_to_lam(ev):
    return EV_TO_ANGSTROM / np.maximum(np.asarray(ev, dtype=float), 1.0e-3)


def _lam_to_ev(lam):
    return EV_TO_ANGSTROM / np.maximum(np.asarray(lam, dtype=float), 1.0e-3)


def add_wavelength_axis(ax) -> None:
    """Top axis in rest wavelength.  Tick the three photoionization edges so
    they line up with the bottom energy ticks."""
    sec = ax.secondary_xaxis("top", functions=(_ev_to_lam, _lam_to_ev))
    sec.set_xticks([912.0, 504.0, 228.0, 150.0])
    sec.set_xticklabels(["912", "504", "228", "150"])
    sec.xaxis.set_minor_formatter(mticker.NullFormatter())
    sec.xaxis.set_minor_locator(mticker.NullLocator())
    sec.set_xlabel(
        r"Wavelength  $\lambda$ [$\mathrm{\AA}$]",
        fontsize=plt.rcParams["axes.labelsize"],
        labelpad=2.0,
    )
    sec.tick_params(direction="in", pad=2.0,
                    labelsize=plt.rcParams["xtick.labelsize"])


def setup_energy_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlim(12.2, 92.0)
    ax.set_xticks([13.6, 24.6, 54.4])
    ax.set_xticklabels(["13.6", "24.6", "54.4"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel(r"Photon Energy  $E$ [eV]",
                  fontsize=plt.rcParams["axes.labelsize"], labelpad=2)


def population_mean_fesc(handle, scalar_idx, dex_width, logm_min: float = 10.5):
    """Photon-rate-weighted mean total f_esc(E) for massive halos above logm_min.

    Returns (solid, dashed, n_sel), using the same reliability split as the
    individual halo curves so the mean can be drawn with a dashed hard tail.
    """
    h = float(handle.attrs["HubbleParam"])
    mvir = np.asarray(handle["M_200"][scalar_idx], dtype=float) * 1.0e10 / h
    sel = np.isfinite(mvir) & (np.log10(mvir) > logm_min)
    n_sel = int(np.count_nonzero(sel))
    ndot = np.asarray(handle["bin_Ndot"], dtype=float)[sel]
    fesc = np.clip(np.asarray(handle["bin_f_esc"], dtype=float)[sel], 0.0, 1.0)
    weight = np.nansum(ndot, axis=0)
    numer = np.nansum(ndot * fesc, axis=0)
    mean_f = F_ESC_CLOUD * np.divide(
        numer, weight, out=np.full_like(weight, np.nan), where=weight > 0.0
    )
    stacked = np.nansum(ndot, axis=0)
    intrinsic = np.divide(
        stacked, dex_width, out=np.zeros_like(stacked), where=dex_width > 0.0
    )
    norm = np.nanmax(intrinsic)
    frac = intrinsic / norm if np.isfinite(norm) and norm > 0.0 else intrinsic
    reliable = frac > RELIABLE_FRAC
    extended = frac > EXTENDED_FRAC
    last_solid = np.max(np.where(reliable)[0]) if np.any(reliable) else -1
    dashed = extended & ~reliable
    if last_solid >= 0:
        dashed[last_solid] = True
    return (
        np.where(reliable, mean_f, np.nan),
        np.where(dashed, mean_f, np.nan),
        n_sel,
    )


def mollweide_image(map_values: np.ndarray, xsize: int = 1200) -> np.ndarray:
    proj = hp.projector.MollweideProj(xsize=xsize)
    img = proj.projmap(map_values, lambda x, y, z: hp.vec2pix(NSIDE_MAP, x, y, z))
    return np.ma.masked_less(img, -1.0e30)


def plot(snap: int = SNAP) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = catalog_path(snap)
    with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        scalar_idx = scalar_indices_for_massive(handle)
        cases = select_cases(handle, scalar_idx)
        z = float(handle.attrs["Redshift"])
        edges_ev = np.asarray(handle["bin_edges_eV"], dtype=float)
        centers_ev = np.sqrt(edges_ev[:-1] * edges_ev[1:])
        dex_width = np.diff(np.log10(edges_ev))
        mean_solid, mean_dashed, n_mean = population_mean_fesc(
            handle, scalar_idx, dex_width
        )

        # Saved without bbox_inches, at a width matching \textwidth, so the
        # rcParams sizes above render on the page with essentially no LaTeX
        # rescaling (see setup_style).
        fig, axes = plt.subplots(2, 2, figsize=(7.10, 4.85))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # Labels carry the numbers, so the reader never has to go to the
        # caption to learn which halo is which or what "mass-matched" means:
        # the mass-matched trio and the brighter, more massive fourth halo.
        meta = {c.key: case_metadata(handle, scalar_idx, c.row) for c in cases}
        short = {
            "high": r"High $f_{\rm esc}$",
            "median": "Median",
            "low": "Low / Anisotropic",
            "bright": "Brightest Source",
        }
        labels = {
            k: rf"{short[k]} ({meta[k]['log_mvir']:.2f}, "
               rf"{F_ESC_CLOUD * meta[k]['fesc']:.3f})"
            for k in short
        }

        # Top left: the data product itself, for the case where the pair separates
        bright = next(c for c in cases if c.key == "bright")
        y_int, y_esc, _, _ = case_curves(handle, dex_width, bright.row)
        ax_a.plot(centers_ev, y_int, color=FID, lw=2.34, ls="--", label="Intrinsic")
        ax_a.plot(centers_ev, y_esc, color=CASE_COLORS["bright"], lw=2.75, label="Escaped")
        ax_a.set_yscale("log")
        ax_a.set_ylim(2.0e-6, 2.0)
        setup_energy_axis(ax_a)
        edge_marks(ax_a, labels=True)
        add_wavelength_axis(ax_a)
        ax_a.set_ylabel(r"$\dot{N}$  Density", labelpad=3)
        ax_a.legend(loc="upper right", handlelength=1.25, fontsize=8.0,
                    labelspacing=0.28, borderpad=0.28)
        ax_a.text(0.045, 0.125, rf"$z = {z:.2f}$", transform=ax_a.transAxes,
                  ha="left", va="bottom", fontsize=8.2, color="0.15")
        ax_a.text(0.045, 0.035, "Brightest Source", transform=ax_a.transAxes,
                  ha="left", va="bottom", fontsize=8.0, color=CASE_COLORS["bright"])

        # Top right: f_esc(lambda) for all four; dashed where the intrinsic
        # spectrum is in its low-count hard tail
        for case in cases:
            _, _, fesc_solid, fesc_dashed = case_curves(handle, dex_width, case.row)
            ax_b.plot(centers_ev, fesc_solid, color=CASE_COLORS[case.key], lw=2.75,
                      label=labels[case.key])
            ax_b.plot(centers_ev, fesc_dashed, color=CASE_COLORS[case.key], lw=2.04,
                      ls=(0, (2, 1.4)), alpha=0.85)
        ax_b.plot(centers_ev, mean_solid, color=FID, lw=3.16,
                  label=rf"Mean, $\log M_{{\rm halo}} > 10.5$")
        ax_b.plot(centers_ev, mean_dashed, color=FID, lw=2.34,
                  ls=(0, (2, 1.4)), alpha=0.85)
        ax_b.set_ylim(0.0, F_ESC_CLOUD * 1.08)
        ax_b.set_yticks([0.0, 0.05, 0.10, 0.15])
        setup_energy_axis(ax_b)
        edge_marks(ax_b, labels=False)
        add_wavelength_axis(ax_b)
        ax_b.set_ylabel(r"$f_{\rm esc}(E)$")
        legend = ax_b.legend(loc="lower right", fontsize=7.4, handlelength=1.15,
                    labelspacing=0.22, borderpad=0.28, frameon=False,
                    title=r"$(\log M_{\rm halo},\, f_{\rm esc})$",
                    title_fontsize=7.4)
        # The new-epoch bright-source curve crosses the legend area.
        # White text edging preserves readability without a filled box.
        for label in [*legend.get_texts(), legend.get_title()]:
            label.set_path_effects([mpe.withStroke(linewidth=1.6, foreground="white")])

        # Bottom left: folded polar profiles for the valid-spin, mass-matched
        # trio. The fourth halo is shown separately as a simulation-frame sky
        # map, independent of whether its spin-axis fit is valid.
        for lo_mu, hi_mu in ((0.0, 0.2), (0.8, 1.0)):
            ax_c.axvspan(lo_mu, hi_mu, color="0.55", alpha=0.10, lw=0)
        y_min, y_max = 1.0, 1.0
        for case in cases:
            if case.key == "bright":
                continue
            mu_profile = fold_mu_edge_to_face(np.asarray(handle["mu"][case.row], dtype=float))[0]
            mu_mean = float(np.nanmean(mu_profile))
            profile = np.divide(mu_profile, mu_mean, out=np.full_like(mu_profile, np.nan),
                                where=mu_mean > 0.0)
            y_min = min(y_min, np.nanmin(profile))
            y_max = max(y_max, np.nanmax(profile))
            ax_c.plot(np.linspace(0.01, 0.99, profile.size), profile,
                      color=CASE_COLORS[case.key], lw=2.75)
        ax_c.axhline(1.0, color="0.6", lw=0.52, ls=":")
        ax_c.set_xlim(0.0, 1.0)
        pad = 0.15 * (y_max - y_min)
        ax_c.set_ylim(y_min - pad, y_max + 2.6 * pad)
        ax_c.set_xlabel(r"$|\mu|$")
        ax_c.set_ylabel(r"$f_{\rm esc}(|\mu|)\,/\,\langle f_{\rm esc}\rangle$",
                        labelpad=3)
        # The two shaded bands are exactly the R_pol averaging windows, so
        # labelling them names both the geometry and the measure.
        ax_c.text(0.02, 0.035, "Edge-on", transform=ax_c.transAxes,
                  ha="left", va="bottom", fontsize=7.6, color="0.45")
        ax_c.text(0.98, 0.035, "Polar", transform=ax_c.transAxes,
                  ha="right", va="bottom", fontsize=7.6, color="0.45")

        # Bottom right: HEALPix escape sky map of the brightest source
        # (simulation frame; no axis needed, which is what makes it usable here)
        sky = F_ESC_CLOUD * np.clip(np.asarray(handle["map"][bright.row], dtype=float), 0.0, None)
        img = mollweide_image(sky)
        vmax = float(np.nanmax(sky))
        im = ax_d.imshow(img, origin="lower", extent=(-2.02, 2.02, -1.01, 1.01),
                         cmap="magma", vmin=0.0, vmax=vmax, aspect="equal",
                         interpolation="nearest", rasterized=True)
        ax_d.set_axis_off()
        ax_d.text(0.02, 0.035, "Brightest Source", transform=ax_d.transAxes,
                  ha="left", va="bottom", fontsize=8.0, color=CASE_COLORS["bright"],
                  path_effects=[mpe.withStroke(linewidth=1.6, foreground="white")])
        p90, p10 = np.percentile(sky, [90, 10])
        ax_d.text(0.98, 0.04, rf"$f_{{\rm esc}}^{{90/10}} = {p90 / p10:.1f}$",
                  transform=ax_d.transAxes, ha="right", va="bottom",
                  fontsize=7.8, color="0.25")
        cbar = fig.colorbar(im, ax=ax_d, orientation="horizontal",
                            fraction=0.05, pad=0.02, shrink=0.82, aspect=34)
        cbar.set_label(r"Sightline  $f_{\rm esc}$",
                       fontsize=plt.rcParams["axes.labelsize"], labelpad=2.0)
        ticks = mticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(0.0, vmax)
        cbar.set_ticks(ticks[(ticks >= 0.0) & (ticks <= vmax)])
        cbar.ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        cbar.ax.tick_params(labelsize=plt.rcParams["xtick.labelsize"])

        # The top row carries a secondary energy axis, so its own top ticks
        # are suppressed to avoid doubling it.
        for ax in (ax_a, ax_b):
            ax.tick_params(which="both", direction="in", top=False, right=True)
        ax_c.tick_params(which="both", direction="in", top=True, right=True)
        # wspace tighter than a generic grid default: the two columns share
        # one E-axis label rhythm, so the middle gutter can run narrow.
        # left is just enough for the rotated ylabels once they share a
        # column (log ticks on the top-left panel used to push its ylabel
        # farther out than the bottom-left panel).
        fig.subplots_adjust(left=0.115, right=0.985, bottom=0.10, top=0.88,
                            wspace=0.27, hspace=0.26)
        # Same axes-x for both left ylabels (one vertical column).
        for ax in (ax_a, ax_c):
            ax.yaxis.set_label_coords(-0.18, 0.5)

        print("case parameters (for the caption):")
        for case in cases:
            m = meta[case.key]
            print(f"  {case.key:7s} gid={m['gid']:>6d}  logMvir={m['log_mvir']:.2f}  "
                  f"logM*={m['log_mstar']:.2f}  fesc_tot={F_ESC_CLOUD*m['fesc']:.3f}  "
                  f"A90/10={m['anis']:.2f}  logNdot={m['log_ndot']:.2f}  L={m['l_flag']}")
        print(f"  mean    N={n_mean}  logMhalo > 10.5  photon-rate-weighted")

        out = OUT_DIR / f"fig13_representative_lyc_escape_spectra_z{round(z)}.png"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.025)
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
        plt.close(fig)
        provenance = {"snapshot": snap, "redshift": z, "catalog": str(path),
                      "variant": VARIANT, "mean_sample_size": n_mean,
                      "cases": {case.key: {**meta[case.key], "massive_row": case.row,
                                "total_fesc": F_ESC_CLOUD * meta[case.key]["fesc"]}
                                for case in cases}}
        out.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
        text_dir = ROOT / "text" / "fig"
        text_dir.mkdir(parents=True, exist_ok=True)
        for suffix in (".pdf", ".png"):
            source = out.with_suffix(suffix)
            shutil.copy2(source, text_dir / source.name)
        print(f"[sync] {text_dir / out.with_suffix('.pdf').name}", flush=True)

    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snap", type=int, choices=(80, 97), default=SNAP,
                        help="Snapshot: 80 gives z=6.99; 97 gives z=5.99")
    plot(parser.parse_args().snap)


if __name__ == "__main__":
    main()
