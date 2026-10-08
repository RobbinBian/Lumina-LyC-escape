#!/usr/bin/env python3
"""
THESAN-style Fig. 5 and Fig. 6 diagnostics from Lumina merged catalogs.

Fig. 5 style:
  photon-rate density as a function of halo mass, with differential curves and
  cumulative-from-the-massive-end curves.

Fig. 6 style:
  photon-weighted 16/50/84 percentiles of M_halo, M_stars, and halo Ndot_int
  as a function of redshift, separately for intrinsic and escaped photons.

If present, Ndot_outside corrections are included with the same cloud factor:

  Ndot_int_total = Ndot_int + Ndot_outside
  Ndot_esc_total = fesc_cloud * (fesc_catalog * Ndot_int + Ndot_outside)

This avoids using legacy Ndot_esc_corr directly, because that field does not
apply the cloud factor to the inside-R200 catalog f_esc term.

Fig. 5 can use the expanded halo-mass/photon set, including snapshots with
problematic stellar-mass provenance.  Fig. 6 uses a clean M_stars set because
snapshots 074, 102, 106, and 111 contain many M_stars = 0 entries under both
corrected and original provenance checks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import matplotlib.colors as mcolors
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import (
    AutoMinorLocator,
    FixedFormatter,
    FixedLocator,
    LogFormatterMathtext,
    LogLocator,
    MultipleLocator,
    NullFormatter,
    NullLocator,
)

from plot_global_emissivity_overview import cosmic_time_gyr
from lyc_plot_style import REDSHIFT_TICKS, redshift_cmap_norm
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox
from lyc_completeness import (
    paper_completeness_colorbar,
    BEHROOZI_COMPLETENESS_CACHE,
    COMPLETENESS_CACHE,
    COMPLETENESS_LEVEL,
    alpha_ramp_cmap,
    load_completeness_curve,
)


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
from config import get_simpath

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "multi_z"
TEXT_FIG_DIR = ROOT / "text" / "fig"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "multi_z"

# All production snapshots through z=4.75, including the recovered outputs.
FIG5_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
FIG6_SNAPS = FIG5_SNAPS
CACHE_SNAPS = tuple(sorted(set(FIG5_SNAPS) | set(FIG6_SNAPS)))
# Full weighted histograms back the percentile heatmaps at every epoch.
FULL_HIST_SNAPS = frozenset(FIG6_SNAPS)
F_ESC_CLOUD = 0.18
CHUNK_SIZE = 750_000

OUT_FIG5 = OUT_DIR / "fig5_style_photon_density_catalog.png"
OUT_FIG5_BEHROOZI = OUT_DIR / "fig5_style_photon_density_catalog_behroozi.png"
OUT_FIG6 = OUT_DIR / "fig6_style_photon_percentiles_catalog.png"
# v7 (2026-08-22): the outside_only halo group was missing from the photon
# budget, worth 0.5-12.6 per cent of it depending on redshift. New name so v6
# stays on disk and the previous figures remain reproducible.
# v8 (2026-08-22): catalog_path() switched dtm -> dustfree (see its comment).
# New name for the same reason -- v7 stays reproducible on disk.
CACHE = CACHE_DIR / "fig5_fig6_catalog_style_v8_dustfree_outcorr_all15.npz"
LEGACY_CACHES = (
    CACHE_DIR / "fig5_fig6_catalog_style_v5_cloudcorr_no074_102_106_111_all14.npz",
)
FOF_DENOMINATOR_CACHE = (
    ROOT
    / "figures"
    / "_intermediate_cache"
    / "modern_astrophysics_series"
    / "catalog_completeness_fused_v1.npz"
)
THESAN_FIG6_DIGITIZED = ROOT / "figures" / "_digitized" / "thesan_fig6" / "thesan_fig6_digitized.npz"
THESAN_FIG6_EXTRACTOR = ROOT / "code" / "analysis" / "extract_thesan_fig6_curves.py"

LOGM_EDGES = np.arange(7.5, 12.8, 0.15)
LOGM_CENTERS = 0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:])
M_CENTERS = 10.0**LOGM_CENTERS
DEX_M = float(LOGM_EDGES[1] - LOGM_EDGES[0])

Q = np.asarray([0.16, 0.50, 0.84], dtype=np.float64)
Q_LOGMHALO_EDGES = np.arange(7.0, 13.55, 0.025)
Q_LOGMSTAR_EDGES = np.arange(4.0, 12.05, 0.025)
Q_LOGNDOT_EDGES = np.arange(48.0, 57.05, 0.025)
Q_LOGSFR_EDGES = np.arange(-4.0, 4.05, 0.025)
Q_EDGES = (Q_LOGMHALO_EDGES, Q_LOGMSTAR_EDGES, Q_LOGNDOT_EDGES, Q_LOGSFR_EDGES)
COMPLETENESS_MASS_EDGES = np.arange(6.5, 13.85, 0.05)
COMPLETENESS_CHUNK = 4_000_000
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
COMPLETENESS_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)

REDSHIFT_ANCHORS = (
    (131, "#4b2415"),
    (121, "#6b241b"),
    (116, "#9b2a2f"),
    (111, "#c43a3a"),
    (106, "#df5b2f"),
    (102, "#ee7f2d"),
    (97, "#f49b2f"),
    (92, "#dca52e"),
    (80, "#d89c27"),
    (74, "#84af25"),
    (57, "#2f9e44"),
    (48, "#00a1a7"),
    (36, "#3182bd"),
    (24, "#6a3d9a"),
)

FIG_BG = "white"
PANEL_BG = "white"
PANEL_GRID = "#e3e7ee"
FRAME_LW = 1.45
LINE_EDGE = "white"
LINE_EDGE_EXTRA = 1.20
FIG5_YLABEL_X = -0.175
FIG6_YLABEL_X = -0.165  # 2026-08-13: a bit more air from the panel (was -0.145)
FIG6_Z_TICKS = (5, 6, 7, 8, 10, 12, 15)
FIG6_GYR_TICKS = (0.3, 0.5, 0.7, 1.0, 1.3)
LUMINA_ESC_COLOR = "#ffffff"
LUMINA_ESC_EDGE = "#111111"
THESAN_ESC_COLOR = "#111111"
QHII_COLOR = "#d62728"
# Completeness shading, 2026-08-11: matched to Fig. 8
# (plot_mstar_halo_number_density.py). Was charcoal #303237 on a PowerNorm
# ramp at alpha 0.56; Fig. 8 uses pure black on a linear norm at full
# opacity, and the two figures shade the same quantity, so they now share
# one convention. The split-zorder layering below comes from there as well.
COMPLETENESS_FOG = "#000000"
COMPLETENESS_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "lumina_completeness_charcoal",
    [COMPLETENESS_FOG, PANEL_BG],
)
COMPLETENESS_NORM = mcolors.Normalize(vmin=0.0, vmax=1.0)
COMPLETENESS_ALPHA = 1.0
COMPLETENESS_ZORDER_BEHIND = 0.05
# Above this figure's curves, which sit at 3.0 -- Fig. 8 uses 2.6 because its
# own curves are lower. Copying 2.6 here put the front layer UNDER the curves
# and the split silently did nothing. The stub and its label go above both.
COMPLETENESS_ZORDER_FRONT = 3.4
COMPLETENESS_ZORDER_STUB = 4.0


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.labelsize": 10.7,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
            "axes.linewidth": FRAME_LW,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def line_outline(lw: float, extra: float = LINE_EDGE_EXTRA, foreground: str = LINE_EDGE) -> list[pe.AbstractPathEffect]:
    return [
        pe.Stroke(linewidth=float(lw) + float(extra), foreground=foreground),
        pe.Normal(),
    ]


def redshift_time_x(z: np.ndarray | float) -> np.ndarray:
    return -cosmic_time_gyr(z)


def catalog_path(snap: int) -> Path:
    # 2026-08-22: switched dtm -> dustfree. Section~2 of the paper: "Unless a
    # figure or number is explicitly labeled otherwise, all escape fractions
    # and photon budgets quoted in this paper are taken from the dust-free
    # configuration." Neither this figure's caption nor Fig. 10's carries such
    # a label, so this was reading the wrong variant -- missed during the
    # 2026-07-25 dust-free migration, the same kind of miss as
    # plot_muv_budget_truncation.py's (see that script's own history). The
    # effect grows toward low z: the escaped budget this cache reports at
    # z = 4.75 was 17% below the dust-free value (dtm/dustfree = 0.831),
    # negligible above z ~ 9.
    return CATALOG_DIR / f"ion_{snap:03d}_dustfree.hdf5"


def volume_cmpc3(handle: h5py.File) -> float:
    box = float(handle.attrs.get("BoxSize", 500_000.0))
    h = float(handle.attrs.get("HubbleParam", 1.0))
    side = box / 1000.0 / h
    if not np.isfinite(side) or side <= 0:
        side = 500.0
    return float(side**3)


def weighted_quantile_from_hist(edges: np.ndarray, weights: np.ndarray, q: np.ndarray = Q) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(weights) & (weights > 0)
    if not np.any(ok) or np.sum(weights[ok]) <= 0:
        return np.full(q.size, np.nan)

    centers = 0.5 * (edges[:-1] + edges[1:])
    w = np.where(ok, weights, 0.0)
    cdf = np.cumsum(w) / np.sum(w)
    return np.interp(q, cdf, centers)


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(CACHE_SNAPS, dtype=np.int32),
        "logm_edges": LOGM_EDGES,
        "logm_centers": LOGM_CENTERS,
        "q": Q,
        "q_logmhalo_edges": Q_LOGMHALO_EDGES,
        "q_logmstar_edges": Q_LOGMSTAR_EDGES,
        "q_logndot_edges": Q_LOGNDOT_EDGES,
        "q_logsfr_edges": Q_LOGSFR_EDGES,
    }

    for old_cache in (() if force else (CACHE, *LEGACY_CACHES)):
        if not old_cache.exists():
            continue
        with np.load(old_cache, allow_pickle=False) as data:
            for key in data.files:
                if key == "snaps":
                    continue
                payload.setdefault(key, data[key])

    for snap in CACHE_SNAPS:
        required_keys = [
            f"snap{snap:03d}_z",
            f"snap{snap:03d}_volume",
            f"snap{snap:03d}_mass_int",
            f"snap{snap:03d}_mass_esc",
            f"snap{snap:03d}_mhalo_q_int",
            f"snap{snap:03d}_mstar_q_int",
            f"snap{snap:03d}_ndot_q_int",
            f"snap{snap:03d}_sfr_q_esc",
        ]
        if snap in FULL_HIST_SNAPS:
            required_keys += [
                f"snap{snap:03d}_mhalo_hist_int",
                f"snap{snap:03d}_mhalo_hist_esc",
                f"snap{snap:03d}_mstar_hist_int",
                f"snap{snap:03d}_mstar_hist_esc",
                f"snap{snap:03d}_ndot_hist_int",
                f"snap{snap:03d}_ndot_hist_esc",
                f"snap{snap:03d}_sfr_hist_esc",
            ]
        if all(key in payload for key in required_keys):
            print(f"[cache] reuse snap{snap:03d}", flush=True)
            continue

        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            continue

        hist_mass_int = np.zeros(LOGM_CENTERS.size, dtype=np.float64)
        hist_mass_esc = np.zeros_like(hist_mass_int)
        qh_int = [np.zeros(edges.size - 1, dtype=np.float64) for edges in Q_EDGES]
        qh_esc = [np.zeros(edges.size - 1, dtype=np.float64) for edges in Q_EDGES]

        print(f"[read] snap{snap:03d} {path}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            volume = volume_cmpc3(handle)
            n_total = int(handle["Ndot_int"].shape[0])

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                ndot_inside = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
                fesc_catalog = np.clip(np.asarray(handle["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
                if "Ndot_outside" in handle:
                    ndot_outside = np.clip(np.asarray(handle["Ndot_outside"][start:stop], dtype=np.float64), 0.0, None)
                    ndot = ndot_inside + ndot_outside
                    esc = F_ESC_CLOUD * (fesc_catalog * ndot_inside + ndot_outside)
                else:
                    ndot = ndot_inside
                    esc = F_ESC_CLOUD * fesc_catalog * ndot_inside
                mhalo = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * mass_unit
                mstar = np.asarray(handle["M_stars"][start:stop], dtype=np.float64) * mass_unit
                sfr = np.asarray(handle["SFR_200"][start:stop], dtype=np.float64)

                base = np.isfinite(ndot) & (ndot > 0) & np.isfinite(esc) & np.isfinite(mhalo) & (mhalo > 0)
                if not np.any(base):
                    continue

                ndot = ndot[base]
                esc = np.clip(esc[base], 0.0, None)
                mhalo = mhalo[base]
                mstar = mstar[base]
                sfr = sfr[base]
                log_mhalo = np.log10(mhalo)

                hist_mass_int += np.histogram(log_mhalo, bins=LOGM_EDGES, weights=ndot)[0]
                hist_mass_esc += np.histogram(log_mhalo, bins=LOGM_EDGES, weights=esc)[0]

                variables = [
                    (log_mhalo, np.ones_like(log_mhalo, dtype=bool)),
                    (np.log10(np.clip(mstar, 1.0e-300, None)), np.isfinite(mstar) & (mstar > 0)),
                    (np.log10(ndot), np.ones_like(log_mhalo, dtype=bool)),
                    (np.log10(np.clip(sfr, 1.0e-300, None)), np.isfinite(sfr) & (sfr > 0)),
                ]
                for i, (values, keep) in enumerate(variables):
                    if not np.any(keep):
                        continue
                    qh_int[i] += np.histogram(values[keep], bins=Q_EDGES[i], weights=ndot[keep])[0]
                    qh_esc[i] += np.histogram(values[keep], bins=Q_EDGES[i], weights=esc[keep])[0]

            # 2026-08-22: halos whose stars ALL lie beyond R_200 were missing.
            # The Ndot_outside term above only reaches halos that also have
            # stars inside R_200; this group is stored separately and Section 2
            # says it belongs in the budget too ("Halos with no stars inside
            # R_200 but with outside sources are included through the same
            # expression with Ndot_int^in = 0"). It is 0.5% of the escaped
            # budget at z = 4.75 but 12.6% at z = 15, so leaving it out tilted
            # the whole redshift trend. Ndot_esc_corr already carries the
            # f_esc^ISM factor (its ratio to Ndot_outside is exactly 0.18 on
            # every row), so it is added as is.
            # These halos have no resolved RT solution and therefore no
            # f_esc to report, which is why only the photon-rate accumulators
            # see them. SFR_200 is not stored for the group, so the SFR row
            # keeps the uncorrected sample.
            if "outside_only" in handle:
                g = handle["outside_only"]
                n_oo = int(g["Ndot_esc_corr"].shape[0])
                for start in range(0, n_oo, CHUNK_SIZE):
                    stop = min(start + CHUNK_SIZE, n_oo)
                    oo_esc = np.asarray(g["Ndot_esc_corr"][start:stop], dtype=np.float64)
                    oo_int = np.asarray(g["Ndot_outside"][start:stop], dtype=np.float64)
                    oo_mh = np.asarray(g["M_200"][start:stop], dtype=np.float64) * mass_unit
                    oo_ms = np.asarray(g["M_stars"][start:stop], dtype=np.float64) * mass_unit
                    ok = (np.isfinite(oo_esc) & np.isfinite(oo_int) & (oo_int > 0)
                          & np.isfinite(oo_mh) & (oo_mh > 0))
                    if not np.any(ok):
                        continue
                    oo_esc, oo_int = oo_esc[ok], oo_int[ok]
                    oo_mh, oo_ms = oo_mh[ok], oo_ms[ok]
                    oo_logmh = np.log10(oo_mh)
                    hist_mass_int += np.histogram(oo_logmh, bins=LOGM_EDGES, weights=oo_int)[0]
                    hist_mass_esc += np.histogram(oo_logmh, bins=LOGM_EDGES, weights=oo_esc)[0]
                    oo_vars = [
                        (oo_logmh, np.ones_like(oo_logmh, dtype=bool)),
                        (np.log10(np.clip(oo_ms, 1.0e-300, None)),
                         np.isfinite(oo_ms) & (oo_ms > 0)),
                        (np.log10(oo_int), np.ones_like(oo_logmh, dtype=bool)),
                    ]
                    for i, (values, keep) in enumerate(oo_vars):
                        if not np.any(keep):
                            continue
                        qh_int[i] += np.histogram(
                            values[keep], bins=Q_EDGES[i], weights=oo_int[keep])[0]
                        qh_esc[i] += np.histogram(
                            values[keep], bins=Q_EDGES[i], weights=oo_esc[keep])[0]

        payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)
        payload[f"snap{snap:03d}_volume"] = np.asarray(volume, dtype=np.float64)
        payload[f"snap{snap:03d}_mass_int"] = hist_mass_int
        payload[f"snap{snap:03d}_mass_esc"] = hist_mass_esc
        for i, name in enumerate(("mhalo", "mstar", "ndot", "sfr")):
            payload[f"snap{snap:03d}_{name}_q_int"] = weighted_quantile_from_hist(Q_EDGES[i], qh_int[i])
            payload[f"snap{snap:03d}_{name}_q_esc"] = weighted_quantile_from_hist(Q_EDGES[i], qh_esc[i])
            if snap in FULL_HIST_SNAPS:
                payload[f"snap{snap:03d}_{name}_hist_int"] = qh_int[i]
                payload[f"snap{snap:03d}_{name}_hist_esc"] = qh_esc[i]

        np.savez_compressed(CACHE, **payload)
        print(f"[cache] updated through snap{snap:03d}", flush=True)

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def load_cache(force: bool = False) -> dict[str, np.ndarray]:
    expected = np.asarray(CACHE_SNAPS, dtype=np.int32)
    if not force and CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        if np.array_equal(np.asarray(payload.get("snaps", []), dtype=np.int32), expected):
            complete = (
                all(f"snap{snap:03d}_z" in payload for snap in CACHE_SNAPS)
                and all(
                    f"snap{snap:03d}_{name}_hist_int" in payload
                    for snap in FULL_HIST_SNAPS
                    for name in ("mhalo", "mstar", "ndot")
                )
                and all(f"snap{snap:03d}_sfr_q_esc" in payload for snap in CACHE_SNAPS)
                and all(f"snap{snap:03d}_sfr_hist_esc" in payload for snap in FULL_HIST_SNAPS)
            )
            if complete:
                print(f"[cache] loading {CACHE}", flush=True)
                return payload
    return build_cache(force=force)


def redshift_colormap(stats: dict[str, np.ndarray]) -> tuple[mcolors.Colormap, mcolors.Normalize, dict[int, float], np.ndarray]:
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap, REDSHIFT_TICKS


def positive_log_limits(arrays: list[np.ndarray], pad_dex: float = 0.2) -> tuple[float, float]:
    values = np.concatenate([np.ravel(np.asarray(a, dtype=float)) for a in arrays])
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return 1.0, 10.0
    lo = 10.0 ** np.floor(np.log10(values.min()) - pad_dex)
    hi = 10.0 ** np.ceil(np.log10(values.max()) + pad_dex)
    return float(lo), float(hi)


def apply_mass_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_xlim(1.0e8, 1.0e12)
    ax.set_xticks([1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12])
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())


def fof_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def runlist_path(snap: int) -> Path:
    # 2026-08-19: tables_newgc ONLY, deliberately with no fallback. gid is an
    # index into the group catalogue and hist_selected_runlist_mass() reads
    # Group_M_Crit200 at these gids from the current catalogue, so an
    # old-vintage runlist pairs old indices with new masses. Row counts cannot
    # catch it, they agree to a few parts in 10^6 while the gid sets differ.
    # A fallback would silently reintroduce exactly that.
    path = ROOT / "tables_newgc" / f"runlist_snap{snap:03d}.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Old tables/ runlists must not be substituted."
        )
    return path


def read_fof_cosmology_and_volume(snap: int) -> tuple[float, float, float, float, float]:
    path = fof_path(snap)
    with h5py.File(path, "r") as handle:
        header = handle["Header"].attrs
        params = handle["Parameters"].attrs if "Parameters" in handle else {}
        z = float(header.get("Redshift", np.nan))
        h = float(params.get("HubbleParam", 0.6766))
        omega_m = float(params.get("Omega0", 0.30964144))
        omega_b = float(params.get("OmegaBaryon", 0.04897468))
        box = float(header.get("BoxSize", params.get("BoxSize", 338300.0)))
    volume_hmpc3 = (box / 1000.0) ** 3
    return z, h, omega_m, omega_b, volume_hmpc3


def open_resolved_dataset(path: Path, dataset_name: str) -> tuple[h5py.Dataset, list[h5py.File]]:
    handles: list[h5py.File] = []
    master = h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024)
    handles.append(master)
    ds = master[dataset_name]
    if ds.is_virtual:
        sources = ds.virtual_sources()
        if len(sources) == 1:
            source_path = (path.parent / sources[0].file_name).resolve()
            source = h5py.File(source_path, "r", rdcc_nbytes=256 * 1024 * 1024)
            handles.append(source)
            ds = source[sources[0].dset_name]
    return ds, handles


def cumulative_completeness(selected: np.ndarray, total: np.ndarray) -> np.ndarray:
    num = np.cumsum(np.asarray(selected, dtype=np.float64)[::-1])[::-1]
    den = np.cumsum(np.asarray(total, dtype=np.float64)[::-1])[::-1]
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0.0)


def hist_selected_runlist_mass(snap: int, mass_edges: np.ndarray) -> tuple[np.ndarray, float, int]:
    gids = np.load(runlist_path(snap), mmap_mode="r")
    gids_arr = np.asarray(gids, dtype=np.int64)
    if gids_arr.size and np.any(gids_arr[1:] < gids_arr[:-1]):
        gids_arr = np.sort(gids_arr)

    path = fof_path(snap)
    mass_ds, handles = open_resolved_dataset(path, "Group/Group_M_Crit200")
    hist = np.zeros(mass_edges.size - 1, dtype=np.float64)
    try:
        header = handles[0]["Header"].attrs
        params = handles[0]["Parameters"].attrs if "Parameters" in handles[0] else {}
        z = float(header.get("Redshift", np.nan))
        h = float(params.get("HubbleParam", 0.6766))
        mass_unit = 1.0e10 / h
        n_total = int(mass_ds.shape[0])
        for start in range(0, n_total, COMPLETENESS_CHUNK):
            stop = min(start + COMPLETENESS_CHUNK, n_total)
            lo = int(np.searchsorted(gids_arr, start, side="left"))
            hi = int(np.searchsorted(gids_arr, stop, side="left"))
            if hi <= lo:
                continue
            local = gids_arr[lo:hi] - start
            mass = np.asarray(mass_ds[start:stop], dtype=np.float64)[local] * mass_unit
            valid = np.isfinite(mass) & (mass > 0.0)
            if np.any(valid):
                hist += np.histogram(np.log10(mass[valid]), bins=mass_edges)[0]
    finally:
        for handle in reversed(handles):
            handle.close()
    return hist, z, int(gids_arr.size)


def build_completeness_cache() -> dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not FOF_DENOMINATOR_CACHE.exists():
        raise FileNotFoundError(
            f"Missing denominator cache {FOF_DENOMINATOR_CACHE}; "
            "run plot_catalog_completeness_fused.py once to build all-FoF mass histograms."
        )
    with np.load(FOF_DENOMINATOR_CACHE, allow_pickle=False) as denom:
        mass_edges = np.asarray(denom["mass_edges"], dtype=np.float64)
        if not np.allclose(mass_edges, COMPLETENESS_MASS_EDGES):
            raise RuntimeError("Completeness denominator mass edges do not match Fig5 completeness edges.")

    payload: dict[str, np.ndarray] = {
        "mass_edges": mass_edges,
        "snaps": np.asarray(COMPLETENESS_SNAPS, dtype=np.int32),
        "mass_coordinate": np.asarray("lower_edges"),
        "definition": np.asarray(
            "FoF selection completeness: N(runlist-selected haloes above M) / N(all FoF groups above M)",
            dtype="U160",
        ),
    }
    with np.load(FOF_DENOMINATOR_CACHE, allow_pickle=False) as denom:
        for snap in np.asarray(payload["snaps"], dtype=int):
            print(f"[completeness] snap{snap:03d}: runlist-selected / all FoF", flush=True)
            hist_sel, z, n_selected = hist_selected_runlist_mass(snap, mass_edges)
            denominator_key = f"snap{snap:03d}_all_hist"
            if denominator_key in denom:
                hist_all = np.asarray(denom[denominator_key], dtype=np.float64)
            else:
                # The legacy denominator cache predates the completed z=8 output.
                from plot_catalog_completeness_fused import hist_all_halo_mass
                _, h, _, _, _ = read_fof_cosmology_and_volume(snap)
                hist_all = hist_all_halo_mass(snap, mass_edges, h)

            prefix = f"snap{snap:03d}"
            payload[f"{prefix}_z"] = np.asarray(z, dtype=np.float64)
            payload[f"{prefix}_n_selected"] = np.asarray(n_selected, dtype=np.int64)
            payload[f"{prefix}_selected_hist"] = hist_sel
            payload[f"{prefix}_all_hist"] = hist_all
            payload[f"{prefix}_cum_comp"] = cumulative_completeness(hist_sel, hist_all)
            print(f"  selected={n_selected:,}", flush=True)

    tmp = COMPLETENESS_CACHE.with_name(f"{COMPLETENESS_CACHE.stem}.tmp{COMPLETENESS_CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(COMPLETENESS_CACHE)
    print(f"[write] {COMPLETENESS_CACHE}", flush=True)
    return payload


def build_behroozi_completeness_cache() -> dict[str, np.ndarray]:
    try:
        from astropy.cosmology import FlatLambdaCDM
        from hmf import MassFunction
    except Exception as exc:
        raise RuntimeError(
            "Behroozi HMF completeness requires the Python package `hmf` "
            "(installed with `python -m pip install --user hmf`)."
        ) from exc

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not FOF_DENOMINATOR_CACHE.exists():
        raise FileNotFoundError(f"Missing all-FoF denominator cache: {FOF_DENOMINATOR_CACHE}")

    with np.load(FOF_DENOMINATOR_CACHE, allow_pickle=False) as denom:
        mass_edges = np.asarray(denom["mass_edges"], dtype=np.float64)
        centers_msun = 10.0 ** (0.5 * (mass_edges[:-1] + mass_edges[1:]))
        payload: dict[str, np.ndarray] = {
            "mass_edges": mass_edges,
            "snaps": np.asarray([snap for snap in COMPLETENESS_SNAPS if f"snap{snap:03d}_all_hist" in denom], dtype=np.int32),
            "definition": np.asarray(
                "FoF abundance completeness: N(all FoF groups above M) / N_Behroozi_HMF(expected above M)",
                dtype="U140",
            ),
        }

        for snap in np.asarray(payload["snaps"], dtype=int):
            z, h, omega_m, omega_b, volume_hmpc3 = read_fof_cosmology_and_volume(snap)
            logm_h = np.log10(centers_msun * h)
            cosmo = FlatLambdaCDM(H0=100.0 * h, Om0=omega_m, Ob0=omega_b, Tcmb0=2.7255)
            mf = MassFunction(
                z=z,
                Mmin=float(np.nanmin(logm_h) - 0.25),
                Mmax=float(np.nanmax(logm_h) + 0.35),
                dlog10m=0.025,
                hmf_model="Behroozi",
                transfer_model="EH",
                cosmo_model=cosmo,
            )
            expected_cum = np.interp(
                logm_h,
                np.log10(np.asarray(mf.m, dtype=np.float64)),
                np.asarray(mf.ngtm, dtype=np.float64),
                left=np.nan,
                right=np.nan,
            ) * volume_hmpc3
            all_hist = np.asarray(denom[f"snap{snap:03d}_all_hist"], dtype=np.float64)
            fof_cum = np.cumsum(all_hist[::-1])[::-1]
            comp = np.divide(
                fof_cum,
                expected_cum,
                out=np.full_like(fof_cum, np.nan, dtype=np.float64),
                where=np.isfinite(expected_cum) & (expected_cum > 0.0),
            )
            prefix = f"snap{snap:03d}"
            payload[f"{prefix}_z"] = np.asarray(z, dtype=np.float64)
            payload[f"{prefix}_fof_cum"] = fof_cum
            payload[f"{prefix}_behroozi_cum"] = expected_cum
            payload[f"{prefix}_cum_comp"] = np.clip(comp, 0.0, 1.0)
            print(
                f"[behroozi completeness] snap{snap:03d} z={z:.2f} "
                f"C(>1e8)={np.interp(8.0, np.log10(centers_msun), np.clip(comp, 0, 1)):.3f}",
                flush=True,
            )

    tmp = BEHROOZI_COMPLETENESS_CACHE.with_name(
        f"{BEHROOZI_COMPLETENESS_CACHE.stem}.tmp{BEHROOZI_COMPLETENESS_CACHE.suffix}"
    )
    np.savez_compressed(tmp, **payload)
    tmp.replace(BEHROOZI_COMPLETENESS_CACHE)
    print(f"[write] {BEHROOZI_COMPLETENESS_CACHE}", flush=True)
    return payload


def load_completeness_background() -> tuple[np.ndarray, np.ndarray, float] | None:
    return load_completeness_curve(COMPLETENESS_CACHE, build_completeness_cache)


def load_behroozi_completeness_background() -> tuple[np.ndarray, np.ndarray, float] | None:
    return load_completeness_curve(
        BEHROOZI_COMPLETENESS_CACHE, build_behroozi_completeness_cache,
        cumulative_at_lower_edges=False,
    )


def add_completeness_shade(ax: plt.Axes, background: tuple[np.ndarray, np.ndarray, float] | None) -> None:
    """Shade the panel by completeness, in front of the curves where incomplete.

    2026-08-11: same two-layer construction as Fig. 8. One ramp split at the
    COMPLETENESS_LEVEL mass the stub marks, drawn behind the curves above it
    and over them below it, so the unreliable low-mass end sits under the
    shading. The front layer fades by opacity rather than towards the panel
    colour, otherwise a constant alpha would dim the curves as hard at
    C = 0.9 as at C = 0 and leave a step at the split.
    """
    if background is None:
        return
    edges_log, comp, m_level = background
    x_edges = 10.0**edges_log
    ymin, ymax = ax.get_ylim()
    y_edges = np.asarray([ymin, ymax], dtype=np.float64)
    shade = np.ma.masked_invalid(comp[np.newaxis, :])

    centers_log = 0.5 * (edges_log[:-1] + edges_log[1:])
    incomplete = centers_log < (np.log10(m_level) if np.isfinite(m_level) else -np.inf)
    layers = (
        (
            np.ma.masked_where(incomplete[np.newaxis, :], shade),
            COMPLETENESS_CMAP,
            COMPLETENESS_ALPHA,
            COMPLETENESS_ZORDER_BEHIND,
        ),
        (
            np.ma.masked_where(~incomplete[np.newaxis, :], shade),
            alpha_ramp_cmap(COMPLETENESS_FOG, COMPLETENESS_ALPHA),
            None,
            COMPLETENESS_ZORDER_FRONT,
        ),
    )
    for data, cmap, alpha, zorder in layers:
        ax.pcolormesh(
            x_edges,
            y_edges,
            data,
            cmap=cmap,
            norm=COMPLETENESS_NORM,
            shading="flat",
            alpha=alpha,
            rasterized=True,
            zorder=zorder,
        )
    ax.set_ylim(ymin, ymax)


def add_completeness_stub(ax: plt.Axes, background: tuple[np.ndarray, np.ndarray, float] | None, y_top: float) -> None:
    """Short tick at the foot of one panel marking the COMPLETENESS_LEVEL mass.

    Mirrors the stub convention in plot_mstar_halo_number_density.py (Fig. 8):
    a full-height rule across all three panels reads as data, not an
    annotation, so the threshold is called out with a short mark confined to
    a single panel instead.
    """
    if background is None or not np.isfinite(background[2]):
        return
    m_level = background[2]
    ymin, _ = ax.get_ylim()
    ax.plot(
        [m_level, m_level],
        [ymin, y_top],
        color="#1a1a1a",
        lw=1.8,
        alpha=0.92,
        solid_capstyle="butt",
        zorder=COMPLETENESS_ZORDER_STUB,
        path_effects=[pe.Stroke(linewidth=2.0, foreground=PANEL_BG), pe.Normal()],
    )
    # 2026-08-11: sized and sided to match Fig. 8. Left of the stub rather than
    # right, which also keeps it clear of the completeness colorbar sitting in
    # the right half of this panel.
    # 2026-08-22: label styling (bold, light grey, no white stroke) matches
    # Fig. 8's add_completeness_marker() -- see
    # plot_mstar_halo_number_density.py. STIXGeneral has no weight heavier
    # than "bold", so a same-colour stroke thickens the glyph strokes further
    # (faux extra-bold). Plain text rather than mathtext -- mathtext's stix
    # fontset renders \mathrm{} noticeably thinner than plain-text bold, which
    # is why this used to look less bold than Fig. 8's plain-text label.
    label = ax.annotate(
        f"{COMPLETENESS_LEVEL:.0%} complete",
        xy=(m_level, y_top),
        xytext=(-12.0, 0.0),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color="#d8d8d8",
        zorder=COMPLETENESS_ZORDER_STUB,
    )
    label.set_path_effects([pe.Stroke(linewidth=0.6, foreground="#d8d8d8"), pe.Normal()])


def add_completeness_colorbar(fig: plt.Figure, ax: plt.Axes) -> None:
    paper_completeness_colorbar(fig, ax, right=0.80, bottom=0.073)


def load_thesan_fig6_digitized() -> list[dict[str, object]]:
    if not THESAN_FIG6_DIGITIZED.exists():
        print(f"[digitize] missing {THESAN_FIG6_DIGITIZED}; running extractor", flush=True)
        subprocess.run([sys.executable, str(THESAN_FIG6_EXTRACTOR)], check=True)
    curves: list[dict[str, object]] = []
    with np.load(THESAN_FIG6_DIGITIZED, allow_pickle=False) as data:
        for i in range(int(data["n_curves"])):
            curves.append(
                {
                    "panel": str(data[f"curve_{i}_panel"]),
                    "quantity": str(data[f"curve_{i}_quantity"]),
                    "kind": str(data[f"curve_{i}_kind"]),
                    "z": np.asarray(data[f"curve_{i}_z"], dtype=np.float64),
                    "value": np.asarray(data[f"curve_{i}_value"], dtype=np.float64),
                }
            )
    return curves


def overlay_thesan_fig6(ax: plt.Axes, curves: list[dict[str, object]], panel: str) -> None:
    color_by_quantity = {"escaped": THESAN_ESC_COLOR}
    for curve in curves:
        if curve["panel"] != panel:
            continue
        quantity = str(curve["quantity"])
        kind = str(curve["kind"])
        if quantity not in color_by_quantity:
            continue
        z = np.asarray(curve["z"], dtype=np.float64)
        value = np.asarray(curve["value"], dtype=np.float64)
        ok = np.isfinite(z) & np.isfinite(value) & (value > 0)
        if np.count_nonzero(ok) < 2:
            continue
        x = redshift_time_x(z[ok])
        order = np.argsort(x)
        ls = "-" if kind == "median" else (0, (3.0, 2.0))
        # matches fig01c's solid/dashed-line weights
        lw = 3.05 if kind == "median" else 2.75
        is_escaped = quantity == "escaped"
        ax.plot(
            x[order],
            value[ok][order],
            color=color_by_quantity[quantity],
            lw=lw,
            ls=ls,
            alpha=0.92 if is_escaped else 0.78,
            zorder=2.35 if is_escaped else 1.55,
        )


def plot_fig5(stats: dict[str, np.ndarray], completeness_mode: str = "selection") -> Path:
    # 2026-08-11: scoped override matching Fig. 8's rendered type size. Fig. 8
    # asks for 12.1pt into a 238.7pt-wide PDF, i.e. 12.39pt once LaTeX scales
    # it to \columnwidth; this figure's natural PDF is wider, so it needs
    # proportionally larger rcParams to land on the same rendered size. The
    # ratios between the five entries are Fig. 8's. plot_fig6() overrides all
    # five again for itself, so nothing leaks between the two figures.
    plt.rcParams.update(
        {
            "font.size": 12.83,
            "axes.labelsize": 13.71,
            "xtick.labelsize": 11.79,
            "ytick.labelsize": 11.79,
            "legend.fontsize": 11.04,
        }
    )
    cmap, norm, z_by_snap, z_ticks = redshift_colormap(stats)
    snaps = sorted((snap for snap in FIG5_SNAPS if snap in z_by_snap), key=lambda snap: z_by_snap[snap])
    if completeness_mode == "selection":
        completeness_background = load_completeness_background()
        out_fig5 = OUT_FIG5
    elif completeness_mode == "behroozi":
        completeness_background = load_behroozi_completeness_background()
        out_fig5 = OUT_FIG5_BEHROOZI
    else:
        raise ValueError(f"Unknown completeness_mode={completeness_mode!r}")
    if completeness_background is not None and np.isfinite(completeness_background[2]):
        print(
            f"[completeness] vertical line at C = {COMPLETENESS_LEVEL:.2f}: "
            f"M = 10^{np.log10(completeness_background[2]):.2f} Msun",
            flush=True,
        )

    # Taller than the original 6.70in: at the Fig. 8-matched type size the two
    # emissivity ylabels carry a full unit string each and no longer fit inside
    # one panel's height, so they ran into each other across the panel border.
    fig = plt.figure(figsize=(3.45, 7.75))
    fig.patch.set_facecolor(FIG_BG)
    gs = fig.add_gridspec(4, 1, height_ratios=[0.060, 1.0, 1.0, 1.0], hspace=0.0)
    cax = fig.add_subplot(gs[0])
    axes = [fig.add_subplot(gs[i]) for i in range(1, 4)]

    all_int: list[np.ndarray] = []
    all_esc: list[np.ndarray] = []
    all_fesc: list[np.ndarray] = []
    for snap in snaps:
        color = cmap(norm(z_by_snap[snap]))
        volume = float(stats[f"snap{snap:03d}_volume"])
        hist_int = np.asarray(stats[f"snap{snap:03d}_mass_int"], dtype=np.float64)
        hist_esc = np.asarray(stats[f"snap{snap:03d}_mass_esc"], dtype=np.float64)

        rho_int = hist_int / (volume * DEX_M)
        rho_esc = hist_esc / (volume * DEX_M)
        # Match Yeh Fig. 5: sum per-dex bin values without a bin-width factor.
        cum_int = np.cumsum(rho_int[::-1])[::-1]
        cum_esc = np.cumsum(rho_esc[::-1])[::-1]
        fesc = np.divide(hist_esc, hist_int, out=np.full_like(hist_esc, np.nan), where=hist_int > 0)

        all_int.extend([rho_int, cum_int])
        all_esc.extend([rho_esc, cum_esc])
        all_fesc.append(fesc)

        ok = hist_int > 0
        main_lw = 2.25
        cum_lw = 2.05
        fesc_lw = 2.35
        axes[0].plot(
            M_CENTERS[ok],
            rho_int[ok],
            color=color,
            lw=main_lw,
            path_effects=line_outline(main_lw, extra=1.25),
            zorder=3.0,
        )
        axes[0].plot(
            M_CENTERS[cum_int > 0],
            cum_int[cum_int > 0],
            color=color,
            lw=cum_lw,
            ls="--",
            alpha=0.96,
            path_effects=line_outline(cum_lw, extra=1.10),
            zorder=3.0,
        )
        axes[1].plot(
            M_CENTERS[hist_esc > 0],
            rho_esc[hist_esc > 0],
            color=color,
            lw=main_lw,
            path_effects=line_outline(main_lw, extra=1.25),
            zorder=3.0,
        )
        axes[1].plot(
            M_CENTERS[cum_esc > 0],
            cum_esc[cum_esc > 0],
            color=color,
            lw=cum_lw,
            ls="--",
            alpha=0.96,
            path_effects=line_outline(cum_lw, extra=1.10),
            zorder=3.0,
        )
        axes[2].plot(
            M_CENTERS[np.isfinite(fesc) & ok],
            fesc[np.isfinite(fesc) & ok],
            color=color,
            lw=fesc_lw,
            path_effects=line_outline(fesc_lw, extra=1.25),
            zorder=3.0,
        )

    for ax in axes:
        ax.set_facecolor(PANEL_BG)
        ax.set_axisbelow(True)
        apply_mass_axis(ax)
        ax.tick_params(which="both", direction="in", top=False, right=False, color="black", labelcolor="black")
        ax.tick_params(which="major", length=5.0, width=1.10)
        ax.tick_params(which="minor", length=2.7, width=0.78)
        # set_axisbelow(True) above drops the tick/gridline container to
        # zorder 0.5, below the data lines (zorder 2), so ticks were being
        # painted over. Raise the containers back above the lines; see the
        # matching note on the heatmap branch further down this file.
        ax.xaxis.set_zorder(10)
        ax.yaxis.set_zorder(10)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LW)
    for ax in axes[:2]:
        ax.set_yscale("log")

    axes[0].set_ylim(5.0e47, 8.0e52)
    axes[1].set_ylim(5.0e46, 9.0e51)
    # Upper bound trimmed to the F_ESC_CLOUD ceiling: data tops out at 0.1800
    # (the physical cap), so 2.2e-1 left a dead strip of blank panel above it.
    # 2026-08-22: tried on a linear scale instead of log, at the user's
    # request, to see whether it reads more clearly than the log version.
    axes[2].set_ylim(3.0e-2, 1.86e-1)
    axes[2].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[2].yaxis.set_minor_locator(AutoMinorLocator(5))

    for ax in axes:
        add_completeness_shade(ax, completeness_background)
    add_completeness_stub(axes[2], completeness_background, y_top=4.0e-2)

    axes[0].set_ylabel(r"$\rho_{\rm int}\ [\mathrm{s^{-1}\ cMpc^{-3}\ dex^{-1}}]$")
    axes[1].set_ylabel(r"$\rho_{\rm esc}\ [\mathrm{s^{-1}\ cMpc^{-3}\ dex^{-1}}]$")
    axes[2].set_ylabel(r"$\mathrm{Binned\ Escape\ Fraction}$")
    for ax in axes:
        ax.yaxis.set_label_coords(FIG5_YLABEL_X, 0.5)
    axes[2].set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    plt.setp(axes[0].get_xticklabels(), visible=False)
    plt.setp(axes[1].get_xticklabels(), visible=False)
    # Hide the redundant doubled spine at each shared boundary, but keep the
    # tick marks themselves so the boundary still reads as an axis rather
    # than a plain gap between panels.
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(which="both", bottom=True, labelbottom=False)
    for ax in axes[1:]:
        ax.tick_params(which="both", top=True, labeltop=False)

    legend_lw = 2.45
    legend_cum_lw = 2.25
    axes[0].legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="#2b2b2b",
                lw=legend_lw,
                label=r"$\rho_{\rm int}$",
                path_effects=line_outline(legend_lw, extra=1.25),
            ),
            Line2D(
                [0],
                [0],
                color="#2b2b2b",
                lw=legend_cum_lw,
                ls="--",
                label=r"$\rho_{\rm int}(>)$",
                path_effects=line_outline(legend_cum_lw, extra=1.10),
            ),
        ],
        loc="lower left",
        handlelength=2.5,
        borderpad=0.12,
        labelspacing=0.28,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.72,
    )
    axes[1].legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="#2b2b2b",
                lw=legend_lw,
                label=r"$\rho_{\rm esc}$",
                path_effects=line_outline(legend_lw, extra=1.25),
            ),
            Line2D(
                [0],
                [0],
                color="#2b2b2b",
                lw=legend_cum_lw,
                ls="--",
                label=r"$\rho_{\rm esc}(>)$",
                path_effects=line_outline(legend_cum_lw, extra=1.10),
            ),
        ],
        loc="lower left",
        handlelength=2.5,
        borderpad=0.12,
        labelspacing=0.28,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.72,
    )

    fig.subplots_adjust(left=0.205, right=0.975, bottom=0.09, top=0.925)
    if completeness_background is not None:
        add_completeness_colorbar(fig, axes[2])
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    export_bbox = redshift_figure_bbox(fig, cbar)
    fig.savefig(out_fig5, bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
    fig.savefig(out_fig5.with_suffix(".pdf"), bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
    print(f"[write] {out_fig5}", flush=True)
    return out_fig5


HEATMAP_REBIN_FACTOR = 4  # 261/321/361 fine (0.025 dex) bins -> ~0.1 dex bins
HEATMAP_CMAP_NAME = "magma_r"
HEATMAP_TIME_SUPERSAMPLE = 8  # linear upsample between the 9 snapshot epochs, display-only


def coarsen_hist(hist: np.ndarray, edges: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum groups of `factor` adjacent fine bins into coarse ones.

    Any remainder at the top of the range (a partial group) is dropped; that
    tail is the sparsely populated high-mass/high-Ndot end where the drop is
    a handful of near-empty fine bins, not a resolution loss that matters.
    """
    n = (len(hist) // factor) * factor
    coarse_hist = hist[:n].reshape(-1, factor).sum(axis=1)
    coarse_edges = edges[: n + 1 : factor]
    return coarse_hist, coarse_edges


def supersample_time(x: np.ndarray, grid: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly upsample the per-snapshot heatmap along the time axis.

    Only 9 snapshots back this heatmap, which renders as 9 wide flat columns
    under plain pcolormesh -- a display artifact of the sampling, not a
    statement about the data's real time resolution. Interpolating between
    the true epochs for display (no new physics added) turns those blocks
    into the smooth field the underlying quantity actually is.
    """
    n_fine = (len(x) - 1) * factor + 1
    x_fine = np.linspace(x[0], x[-1], n_fine)
    grid_fine = np.empty((n_fine, grid.shape[1]), dtype=np.float64)
    for j in range(grid.shape[1]):
        grid_fine[:, j] = np.interp(x_fine, x, grid[:, j])
    return x_fine, grid_fine


def time_cell_edges(x: np.ndarray) -> np.ndarray:
    """pcolormesh cell edges bracketing the (assumed sorted) sample points x."""
    xe = np.empty(len(x) + 1)
    xe[1:-1] = 0.5 * (x[:-1] + x[1:])
    xe[0] = x[0] - 0.5 * (x[1] - x[0])
    xe[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return xe


def escaped_budget_heatmap(
    stats: dict[str, np.ndarray], snaps: list[int], name: str, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-epoch escaped-budget share per dex of `name`, peak-normalised at
    each epoch (fig06a_budget_handover_map.pdf panel-a convention: the color
    tracks *where* the budget sits, not how concentrated it is). Returns
    (coarse_log_edges, heatmap[n_snap, n_ybins]), or None if any snap is
    missing the full histogram (older cache, not yet rebuilt).
    """
    keys = [f"snap{snap:03d}_{name}_hist_esc" for snap in snaps]
    if not all(key in stats for key in keys):
        return None
    coarse_edges = None
    rows = []
    for key in keys:
        hist = np.asarray(stats[key], dtype=np.float64)
        coarse_hist, coarse_edges = coarsen_hist(hist, edges, HEATMAP_REBIN_FACTOR)
        width = float(coarse_edges[1] - coarse_edges[0])
        total = float(coarse_hist.sum())
        share = coarse_hist / total / width if total > 0 else np.zeros_like(coarse_hist)
        peak = float(share.max()) if share.size else 0.0
        rows.append(share / peak if peak > 0 else np.zeros_like(share))
    return coarse_edges, np.asarray(rows, dtype=np.float64)


def plot_fig6(stats: dict[str, np.ndarray]) -> Path:
    # 2026-08-11: scoped override, not a change to setup_style() itself --
    # plot_fig5() already ran and saved its output by the time main() calls
    # this function, so bumping the shared rcParams here cannot affect fig5.
    # Sized so the rendered text matches fig06c/fig19 (12.39pt effective)
    # once LaTeX scales this PDF to \columnwidth. The right-side Q_HII axis
    # added below widens the tight bbox by ~14% versus the pre-Q_HII layout,
    # so these are re-iterated from that older, narrower-bbox baseline.
    plt.rcParams.update(
        {
            "font.size": 10.99,
            "axes.labelsize": 11.76,
            "xtick.labelsize": 10.11,
            "ytick.labelsize": 10.11,
            "legend.fontsize": 9.46,
        }
    )
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in FIG6_SNAPS
        if f"snap{int(snap):03d}_z" in stats
    }
    snaps = sorted(z_by_snap, key=lambda snap: z_by_snap[snap])
    z = np.asarray([z_by_snap[snap] for snap in snaps], dtype=np.float64)
    x = redshift_time_x(z)

    # 2026-08-11 (Aaron): "is the spread related to normal structure growth
    # or a hint of reionization-quenching backreaction on low-mass halos?"
    # Global volume-weighted Q_HII(z).
    #
    # 2026-08-12: measured from Lumina's own RT rather than integrated from
    # the Shull+12 one-zone model behind fig15. The paper itself
    # (Section reionization_budget) states that the homogeneous
    # approximation fails at the end of reionization, and the two disagree
    # badly in exactly that regime: at z = 5.99 the analytic history gives
    # 0.974 while the simulation's own field gives 0.828, and the analytic
    # one pins to 1.000 from z = 5.7 down while the measured one only
    # reaches 0.997 by z = 4.75 (residual neutral islands). The source is
    # the mean of the ren_320 HII_Fraction cube, which is a uniform
    # Cartesian grid, so a plain mean is the volume-weighted fraction.
    # Built by _build_qhii_volume_weighted.py over all 429 outputs.
    q_cache = (ROOT / "figures" / "_intermediate_cache"
               / "modern_astrophysics_series" / "qhii_volume_weighted_ren320.npz")
    with np.load(q_cache, allow_pickle=False) as qd:
        qhii_z = np.asarray(qd["redshift"], dtype=np.float64)
        qhii_q = np.asarray(qd["q_hii_volume"], dtype=np.float64)
    q_order = np.argsort(qhii_z)
    qhii_z = qhii_z[q_order]
    qhii_q = qhii_q[q_order]
    qhii_x = redshift_time_x(qhii_z)

    # 2026-08-11 (Aaron): reordered by narrative -- Mhalo has a well-defined
    # handover, SFR keeps some tail, Mstar is limited by discrete SF history,
    # and Ndot lags because the budget is defined by young stars.
    rows = [
        ("mhalo", r"$M_{\rm halo}\ [{\rm M}_\odot]$", (1.0e8, 1.0e12)),
        ("sfr", r"$\mathrm{Halo\ \ SFR}\ [{\rm M}_\odot\,{\rm yr}^{-1}]$", (5.0e-3, 3.0e2)),
        ("mstar", r"$M_{\star}\ [{\rm M}_\odot]$", (5.0e5, 3.0e10)),
        ("ndot", r"$\mathrm{Halo}\ \ \dot{N}_{\rm int}\ [\mathrm{photons\ s^{-1}}]$", (1.0e52, 3.0e55)),
    ]
    q_edges_by_name = {
        "mhalo": Q_LOGMHALO_EDGES,
        "mstar": Q_LOGMSTAR_EDGES,
        "ndot": Q_LOGNDOT_EDGES,
        "sfr": Q_LOGSFR_EDGES,
    }
    thesan_curves = load_thesan_fig6_digitized()

    fig, axes = plt.subplots(len(rows), 1, figsize=(3.65, 6.15), sharex=True, gridspec_kw={"hspace": 0.0})
    fig.patch.set_facecolor(FIG_BG)
    heatmap_cmap = plt.get_cmap(HEATMAP_CMAP_NAME).copy()
    heatmap_cmap.set_bad(PANEL_BG)
    x_lo = float(redshift_time_x(np.nanmin(z) - 0.15))
    x_hi = float(redshift_time_x(np.nanmax(z) + 0.20))
    heatmap_im = None
    for ax, (name, ylabel, ylim) in zip(axes, rows):
        q_edges = q_edges_by_name[name]
        heatmap = escaped_budget_heatmap(stats, snaps, name, q_edges)
        if heatmap is not None:
            y_log_edges, grid = heatmap
            x_fine, grid_fine = supersample_time(x, grid, HEATMAP_TIME_SUPERSAMPLE)
            x_edges_fine = time_cell_edges(x_fine)
            # The axis xlim pads slightly past the outermost snapshots (see
            # the matching x_lo/x_hi used below); stretch the outermost cells
            # out to that same boundary so the heatmap covers the full axis
            # instead of leaving a blank sliver at the low-z edge.
            x_edges_fine[0] = min(x_edges_fine[0], x_lo)
            x_edges_fine[-1] = max(x_edges_fine[-1], x_hi)
            masked = np.ma.masked_less_equal(grid_fine, 0.0)
            heatmap_im = ax.pcolormesh(
                x_edges_fine,
                10.0**y_log_edges,
                masked.T,
                cmap=heatmap_cmap,
                vmin=0.0,
                vmax=1.0,
                rasterized=True,
                zorder=1.0,
            )

        overlay_thesan_fig6(ax, thesan_curves, name)

        q_esc = np.asarray([stats[f"snap{snap:03d}_{name}_q_esc"] for snap in snaps], dtype=np.float64)
        y_esc = 10.0**q_esc

        median_lw = 3.05  # matches fig01c's solid-line weight
        band_lw = 2.75  # matches fig01c's dashed-line weight
        # White fill (was near-black): the median often rides the heatmap's
        # dark peak, where a black line reads poorly even with a white
        # outline. A dark outline instead keeps it visible against the
        # light/cream background too.
        ax.plot(
            x,
            y_esc[:, 1],
            color=LUMINA_ESC_COLOR,
            lw=median_lw,
            label="Escaped",
            zorder=4.0,
        )
        ax.plot(
            x,
            y_esc[:, 0],
            color=LUMINA_ESC_COLOR,
            lw=band_lw,
            ls="--",
            zorder=3.9,
        )
        ax.plot(
            x,
            y_esc[:, 2],
            color=LUMINA_ESC_COLOR,
            lw=band_lw,
            ls="--",
            zorder=3.9,
        )

        ax.set_facecolor(PANEL_BG)
        ax.set_axisbelow(True)
        if heatmap is None:
            ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.55, alpha=0.92)
        else:
            # set_axisbelow(True) drops the axis containers to zorder 0.5,
            # i.e. underneath the heatmap (zorder 1.0), so the inward ticks
            # were being painted over by it. Only the gridlines want to be
            # below, and there are none in the heatmap case, so raise the
            # containers back above both the heatmap and the curves. Note
            # tick_params(zorder=...) does NOT work for this: Axes.draw()
            # paints each axis as one unit at the container's zorder.
            ax.xaxis.set_zorder(10)
            ax.yaxis.set_zorder(10)
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_label_coords(FIG6_YLABEL_X, 0.5)
        ax.tick_params(which="both", direction="in", top=False, right=False, color="black", labelcolor="black")
        ax.tick_params(which="major", length=5.0, width=1.10)
        ax.tick_params(which="minor", length=2.7, width=0.78)
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LW)

        # Q_HII(z) overlay (Aaron): drawn on every row so the spread in each
        # property can be checked against reionization progress at the same
        # x-position. 2026-08-13: every panel now carries its own 0/0.5/1
        # ticks (Aaron asked to stop hiding them on the bottom three), and
        # the shared axis label moves out of the per-panel loop -- it is
        # placed once, centred on the boundary between the two middle
        # panels, after the panel positions are finalised below.
        # 2026-08-20 (Aaron): the ionized-fraction curve reads as background
        # context, not as a third data series, so it goes solid, underneath
        # every other curve, and without the white outline the foreground
        # curves need. The right-hand axis it used to carry is gone as well,
        # since four panels of 0/0.5/1 ticks plus an axis label cost more
        # width than the figure can spare. A legend entry in the second panel
        # names the range instead, and the caption states that the scaling is
        # linear over [0, 1].
        # Drawn on ax itself rather than on a twinx, with y in axes-fraction
        # coordinates so [0, 1] still spans the panel. A twin Axes cannot be
        # layered against the curves at all: the figure draws Axes sorted by
        # their own zorder and twinx() leaves the twin at the default, so the
        # whole twin paints after the parent and the zorder handed to its
        # Line2D only orders artists within the twin, where this is the only
        # one. A blended transform keeps the [0, 1] scaling and makes the
        # curve an ordinary artist of ax, so it can sit just above the
        # heatmap (1.0) and below the THESAN overlay (1.55) and the Lumina
        # percentiles (3.9, 4.0).
        ax.plot(
            qhii_x,
            qhii_q,
            color=QHII_COLOR,
            lw=1.9,
            alpha=0.85,
            zorder=1.2,
            transform=blended_transform_factory(ax.transData, ax.transAxes),
        )
        ax.set_ylim(*ylim)

    # 2026-08-20 (Aaron): every panel carries redshift ticks along its bottom
    # edge and Time ticks along its top edge. Only the marks repeat, the
    # labels stay on the outer edges of the stack. The bottom spine stays
    # hidden on the inner panels because hspace=0 makes it coincide with the
    # next panel's top spine, and drawing both doubles the line weight.
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(which="both", bottom=True, labelbottom=False)
    for ax in axes[1:]:
        ax.tick_params(which="both", top=True, labeltop=False)

    legend_main_lw = 3.05  # matches fig01c's solid-line weight
    legend_band_lw = 2.75  # matches fig01c's dashed-line weight
    thesan_legend_lw = 3.05  # matches fig01c's solid-line weight
    fig6_legend = axes[0].legend(
        handles=[
            # Legend swatches keep the outline even though the in-panel
            # curves lost theirs: this box has a plain white background
            # (facecolor="white"), and a white line without an edge is
            # invisible against it (confirmed -- removing it made both
            # swatches disappear).
            Line2D(
                [0],
                [0],
                color=LUMINA_ESC_COLOR,
                lw=legend_main_lw,
                label="Median",
                path_effects=line_outline(legend_main_lw, extra=1.25, foreground=LUMINA_ESC_EDGE),
            ),
            Line2D(
                [0],
                [0],
                color=LUMINA_ESC_COLOR,
                lw=legend_band_lw,
                ls="--",
                label=r"$\pm1\sigma$",
                path_effects=line_outline(legend_band_lw, extra=1.10, foreground=LUMINA_ESC_EDGE),
            ),
            Line2D(
                [0],
                [0],
                color=THESAN_ESC_COLOR,
                lw=thesan_legend_lw,
                alpha=0.92,
                label="THESAN",
            ),
        ],
        loc="lower left",
        ncol=1,
        handlelength=2.0,
        columnspacing=0.9,
        labelspacing=0.22,
        borderpad=0.35,
        fontsize=7.68,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.72,
    )
    for text in fig6_legend.get_texts():
        text.set_path_effects(line_outline(0.0, extra=1.6))

    # 2026-08-20 (Aaron): the ionized-fraction curve is named here instead of
    # by a right-hand axis. Its range is stated in the entry and the caption
    # says the scaling is linear over [0, 1].
    qhii_legend = axes[1].legend(
        handles=[Line2D([0], [0], color=QHII_COLOR, lw=1.9,
                        label=r"$\langle x_{\rm HII}\rangle_V \in [0,1]$")],
        loc="upper right", handlelength=1.6, borderpad=0.35,
        fontsize=7.68, frameon=True, facecolor="white",
        edgecolor="none", framealpha=0.72,
    )
    for text in qhii_legend.get_texts():
        text.set_color(QHII_COLOR)
        text.set_path_effects(line_outline(0.0, extra=1.6))

    axes[-1].set_xlabel("Redshift")
    # 2026-08-11: dropped invert_xaxis() to match fig01b/fig01c's convention
    # (low z left, high z right, i.e. time increasing left to right). x_lo/x_hi
    # already come out in that order since redshift_time_x = -cosmic_time_gyr.
    axes[-1].set_xlim(x_lo, x_hi)
    z_ticks = np.asarray(FIG6_Z_TICKS, dtype=float)
    axes[-1].xaxis.set_major_locator(FixedLocator(list(redshift_time_x(z_ticks))))
    axes[-1].set_xticklabels([f"{int(zt)}" for zt in z_ticks])
    axes[-1].xaxis.set_minor_locator(FixedLocator([]))
    # Time ticks on the top edge of every panel. secondary_xaxis returns a
    # child Axes that the parent draws by zorder, and it defaults to 0, i.e.
    # underneath the heatmap, so its inward ticks would be painted over.
    for _ax in axes[1:]:
        _t = _ax.secondary_xaxis("top", functions=(lambda xx: -xx, lambda tt: -tt))
        _t.set_zorder(11)
        _t.patch.set_visible(False)
        _t.set_xticks(list(FIG6_GYR_TICKS))
        _t.set_xticklabels([])
        _t.tick_params(which="major", direction="in", color="black",
                       length=5.0, width=1.10)
        _t.tick_params(which="minor", direction="in", color="black",
                       length=2.7, width=0.78)
        _t.spines["top"].set_visible(False)

    time_ax = axes[0].secondary_xaxis("top", functions=(lambda xx: -xx, lambda tt: -tt))
    time_ax.set_zorder(11)
    time_ax.patch.set_visible(False)
    time_ax.set_xticks(list(FIG6_GYR_TICKS))
    time_ax.set_xticklabels([f"{tt:g}" for tt in FIG6_GYR_TICKS])
    time_ax.set_xlabel(r"Time  [Gyr]", labelpad=4.5)
    time_ax.tick_params(
        which="major",
        direction="in",
        color="black",
        labelcolor="black",
        labelsize=8.84,
        length=5.0,
        width=1.10,
    )
    time_ax.tick_params(which="minor", direction="in", color="black", length=2.7, width=0.78)
    time_ax.spines["top"].set_color("black")
    time_ax.spines["top"].set_linewidth(FRAME_LW)

    # 2026-08-13: right margin pulled in from 0.975. Every panel now shows
    # its own 0/0.5/1 tick labels (previously only the top one did), and the
    # shared Q_HII label placed below needs clearance beyond those.
    right_margin = 0.865
    if heatmap_im is not None:
        # 2026-08-11: moved inside the top panel (was a strip attached to its
        # outside-right edge) as an inset with its own white backing box, the
        # same treatment used for fig01c/fig14b's legends this session.
        fig.subplots_adjust(left=0.225, right=right_margin, bottom=0.105, top=0.98)
        # x/y in axes-fraction of the Mhalo panel itself. Placement solved
        # against the measured obstacle profile (highest of the Lumina p84
        # and the THESAN escaped curves) rather than by eye: beyond
        # x-fraction 0.45 nothing rises above y-fraction 0.844, and beyond
        # 0.55 nothing above 0.679. The label is wider than the bar and
        # overhangs it on both sides, so the bar is centred under the label
        # (both on x-fraction ~0.714) and sits low enough that the label,
        # which extends to y-fraction ~0.98, still clears the curves.
        cax = axes[0].inset_axes([0.604, 0.795, 0.22, 0.05])
        cax.set_facecolor("white")
        cbar = fig.colorbar(heatmap_im, cax=cax, orientation="horizontal")
        cbar.ax.xaxis.set_label_position("top")
        cbar.set_label(r"$\mathrm{Relative\ Escaped\ Budget}$", fontsize=7.23, labelpad=3.5)
        cbar.ax.xaxis.label.set_path_effects(line_outline(0.0, extra=1.4))
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.ax.xaxis.set_ticks_position("bottom")
        cbar.outline.set_edgecolor("black")
        cbar.outline.set_linewidth(FRAME_LW)
        cbar.ax.tick_params(direction="in", color="black", labelcolor="black", labelsize=6.09, length=3.0, width=0.9)
        for tick_label in cbar.ax.get_xticklabels():
            tick_label.set_path_effects(line_outline(0.0, extra=1.2))
    else:
        fig.subplots_adjust(left=0.225, right=right_margin, bottom=0.105, top=0.98)

    fig.savefig(OUT_FIG6, bbox_inches="tight", pad_inches=0.025, facecolor=fig.get_facecolor())
    fig.savefig(OUT_FIG6.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025, facecolor=fig.get_facecolor())
    print(f"[write] {OUT_FIG6}", flush=True)
    return OUT_FIG6


def copy_to_text_fig(paths: list[Path]) -> None:
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in paths:
        for src in (path, path.with_suffix(".pdf")):
            if src.exists():
                dst = TEXT_FIG_DIR / src.name
                dst.write_bytes(src.read_bytes())
                print(f"[copy] {dst}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Recompute every snapshot without reusing current or legacy statistics.")
    parser.add_argument(
        "--fig5-completeness-mode",
        choices=("selection", "behroozi"),
        default="selection",
        help="Completeness shade in Fig. 5: LyC selection/all FoF or all FoF/Behroozi HMF.",
    )
    parser.add_argument(
        "--fig5-only",
        action="store_true",
        help="Only draw Fig. 5, useful for completeness-shade trials.",
    )
    args = parser.parse_args()

    setup_style()
    stats = load_cache(force=args.force)
    fig5 = plot_fig5(stats, completeness_mode=args.fig5_completeness_mode)
    paths = [fig5]
    if not args.fig5_only:
        paths.append(plot_fig6(stats))
    copy_to_text_fig(paths)


if __name__ == "__main__":
    main()
