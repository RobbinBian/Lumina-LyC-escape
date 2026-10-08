#!/usr/bin/env python3
"""
Yeh-style property grid plus escaped-photon sweep curves.

Columns are halo mass, stellar mass, and SFR. Rows show median halo photon
rates, halo escape fractions, and the cumulative escaped-photon share above a
moving property threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

from lyc_plot_style import redshift_cmap_norm
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox
from matplotlib.transforms import Bbox
from lyc_completeness import (
    load_selection_completeness, add_selection_shade, add_selection_marker,
    paper_completeness_colorbar,
)


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
# v3: SNAPS changed (074/111 out, 086/102/106 in), so v2 is not reusable.
# Written to a NEW name rather than overwriting v2 -- the old cache stays on
# disk so the previous figure remains reproducible.
# v4 (2026-08-22): the outside-star correction of Section 2 was missing from
# the photon-rate accumulators, so v3 carried only 84-88% of the escaped
# budget while Figs. 9-12 carried all of it. Same reason for a new name.
CACHE = CACHE_DIR / "property_escape_sweep_grid_mstar_masked_dustfree_v4_outcorr_all15.npz"
DUSTFREE_FESC_CACHE = CACHE_DIR / "property_escape_sweep_grid_dustfree_fesc_clean_mstar_no126_131_v1_all15.npz"

# Stable merged catalogs.
# 2026-07-29: 074 and 111 dropped, 086/102/106 added.
#   - 074, 111: group-catalogue vintage CROSSED. Halo masses come from the
#     re-run SUBFIND catalogue but f_esc was computed against the pre-swap one.
#     25.31% (074) and 34.98% (111) of their Ndot_int>0 rows sit on haloes with
#     GroupLenType[:,4]==0 in the current catalogue -- a halo with no star
#     particles cannot emit, so those pairings are provably wrong, and the rest
#     is unverifiable because the old catalogue is gone from disk. 074 also
#     carries 20.8% of its ionizing-photon budget on such rows.
#   - 086, 102, 106: verified CLEAN by the same test (0.00%). The old "102/106
#     mid full-recompute, no current catalog on disk" note is stale -- both have
#     been merged since (16.2M and 16.6M rows).
# Diagnostic: code/analysis/_diag_runtime_vintage_all.py (SLURM job 19190618).
# 2026-08-14: 074 and 111 added here too. This is the DATA list the cache is
# built from; PLOT_SNAPS below is the display list. Reinstating them only in
# PLOT_SNAPS raised KeyError: 'snap074_mhalo_hist_int', because the cache had
# never been asked to compute them. The vintage crossing that kept them out is
# fixed (see the PLOT_SNAPS note).
# 2026-08-19: 126/136 removed. catalogs_newgc holds only 024-121, and the
# imposed-UVB continuation outputs are not part of this sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)  # 131/141/146 excluded: not merged
# 2026-07-23: 74/111 used to be excluded from the Mstar panel ("many rows
# have M_stars = 0"), but that's true of every snapshot (~44% M_stars<=0 for
# 74, 111, 92, and 121 alike -- verified, not a 74/111-specific defect), so
# there's nothing to exclude them for. Kept as an empty hook in case a real
# per-snapshot Mstar defect turns up later.
MSTAR_EXCLUDED_SNAPS: set[int] = set()

F_ESC_CLOUD = 0.18
CHUNK_SIZE = 900_000
MIN_COUNT = 50
SHOW_DUSTFREE_FESC = False
SHOW_DTM_MEAN_FESC = True
# Curated reference epochs (house style). See the SNAPS note above for why
# 074/111 are out and 086/102/106 are in.
#
# 126 dropped 2026-07-29: below z = 4.75 the run switches to a uniform UV
# background, so the ionizing field driving f_esc is imposed rather than
# predicted -- the official caveats page states "the radiation-field strength
# is no longer a simulation prediction". Two independent breaks at the
# boundary: (1) measured effective Gamma_HI falls 1.37e-12 -> 2.90e-13 s^-1
# with the 16-84% spread collapsing from a factor 2 to +/-5% (the signature of
# an imposed uniform background); (2) the radiation field drops from six
# frequency bins to one -- PartType0/PhotonDensity is (N,6) at snap 121 and
# (N,) at 126/136. Snapshot 136 reproduces 126's signature exactly, so this is
# the tree boundary, not one bad output. Reionization is over by z ~ 5.5, so
# nothing in the escape analysis is lost.
# 2026-08-14: 074 and 111 REINSTATED. They were out for group-catalogue
# vintage crossing, which the newgc rebuild fixed -- _diag_runtime_vintage_all.py
# re-run against the promoted production catalogs returns 0 crossed rows and
# 0.00% of budget for 74/86/97/102/106/111/116 alike, and both now carry the
# full `_corr` field family.
PLOT_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)

# Snapshots deliberately kept out of the figure, newest rationale in SNAPS.
# The output filename is DERIVED from this tuple -- see figure_stem(). The
# previous hand-written name claimed "no074_102_106_111" while PLOT_SNAPS
# actually contained 074 and 111 and omitted 102/106, i.e. it asserted the
# exact opposite of the truth. Never hand-write the suffix again.
# 2026-08-19: 136 added. Like 126 it comes from the imposed-UVB
# continuation run below z=4.75, so it is not part of this sequence.
EXCLUDED_SNAPS = (126, 136)
FIG_BG = "white"
PANEL_BG = "white"
PANEL_GRID = "#e3e7ee"
LINE_EDGE = "white"
LINE_EDGE_EXTRA = 0.75

LOGN_EDGES = np.arange(42.0, 56.4, 0.08)
LOGN_CENTERS = 0.5 * (LOGN_EDGES[:-1] + LOGN_EDGES[1:])
FESC_EDGES = np.linspace(0.0, F_ESC_CLOUD, 181)
FESC_CENTERS = 0.5 * (FESC_EDGES[:-1] + FESC_EDGES[1:])


@dataclass(frozen=True)
class PropertySpec:
    key: str
    dataset: str
    kind: str
    edges: np.ndarray
    xlabel: str
    sweep_label: str


PROPERTIES = (
    PropertySpec(
        "mhalo",
        "M_200",
        "mass",
        np.arange(8.0, 13.05, 0.18),
        r"$M_{\rm halo}\ [{\rm M}_\odot]$",
        r"$>M_{\rm halo}$",
    ),
    PropertySpec(
        "mstar",
        "M_stars",
        "mass",
        np.arange(5.5, 11.45, 0.18),
        r"$M_{\star}\ [{\rm M}_\odot]$",
        r"$>M_{\star}$",
    ),
    PropertySpec(
        "sfr",
        "SFR_200",
        "linear_positive",
        np.arange(-4.0, 2.25, 0.18),
        r"${\rm SFR}\ [{\rm M}_\odot\,{\rm yr}^{-1}]$",
        r"$>{\rm SFR}$",
    ),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 12.5,
            "axes.labelsize": 13.5,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.minor.size": 2.6,
            "ytick.minor.size": 2.6,
            "xtick.minor.width": 0.65,
            "ytick.minor.width": 0.65,
            "legend.fontsize": 10.5,
            "axes.linewidth": 1.45,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "figure.dpi": 160,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def line_outline(lw: float, extra: float = LINE_EDGE_EXTRA) -> list[pe.AbstractPathEffect]:
    return [
        pe.Stroke(linewidth=float(lw) + float(extra), foreground=LINE_EDGE),
        pe.Normal(),
    ]


def catalog_path(snap: int, variant: str = "dtm") -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def build_star_minit_lookup(handle: h5py.File, snap: int) -> tuple[np.ndarray, np.ndarray] | None:
    required = ("stars/gid", "stars/offset", "stars/m_init_star")
    if not all(key in handle for key in required):
        return None

    print(f"[snap {snap:03d}] building stars/m_init fallback lookup", flush=True)
    star_gid = np.asarray(handle["stars/gid"][:], dtype=np.int64)
    offset = np.asarray(handle["stars/offset"][:], dtype=np.int64)
    if star_gid.size == 0 or offset.size != star_gid.size + 1:
        return None

    m_init = np.asarray(handle["stars/m_init_star"][:], dtype=np.float64)
    lengths = np.diff(offset)
    mass = np.zeros(star_gid.size, dtype=np.float64)
    nonempty = lengths > 0
    if np.any(nonempty):
        mass[nonempty] = np.add.reduceat(m_init, offset[:-1][nonempty])[: np.count_nonzero(nonempty)]

    order = np.argsort(star_gid)
    return star_gid[order], mass[order]


def read_star_minit_msun(lookup: tuple[np.ndarray, np.ndarray] | None, gids: np.ndarray) -> np.ndarray:
    gids = np.asarray(gids, dtype=np.int64)
    out = np.zeros(gids.size, dtype=np.float64)
    if lookup is None or gids.size == 0:
        return out

    star_gid, star_mass = lookup
    pos = np.searchsorted(star_gid, gids)
    in_range = pos < star_gid.size
    found = np.zeros(gids.size, dtype=bool)
    found[in_range] = star_gid[pos[in_range]] == gids[in_range]
    if np.any(found):
        out[found] = star_mass[pos[found]]
    return out


def property_values_msun_or_linear(
    handle: h5py.File,
    prop: PropertySpec,
    snap: int,
    start: int,
    stop: int,
    base: np.ndarray,
    mass_unit: float,
    star_minit_lookup: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None, int]:
    raw = np.asarray(handle[prop.dataset][start:stop], dtype=np.float64)[base]
    if prop.kind != "mass":
        return raw, star_minit_lookup, 0

    x = raw * mass_unit
    return x, star_minit_lookup, 0


def init_accumulators() -> dict[str, dict[str, np.ndarray]]:
    acc: dict[str, dict[str, np.ndarray]] = {}
    for prop in PROPERTIES:
        n_x = len(prop.edges) - 1
        acc[prop.key] = {
            "hist_int": np.zeros((n_x, len(LOGN_CENTERS)), dtype=np.float64),
            "hist_esc": np.zeros((n_x, len(LOGN_CENTERS)), dtype=np.float64),
            "hist_fesc": np.zeros((n_x, len(FESC_CENTERS)), dtype=np.float64),
            "sum_fesc": np.zeros(n_x, dtype=np.float64),
            "sum_esc": np.zeros(n_x, dtype=np.float64),
            "count": np.zeros(n_x, dtype=np.float64),
        }
    return acc


def init_fesc_accumulators() -> dict[str, dict[str, np.ndarray]]:
    acc: dict[str, dict[str, np.ndarray]] = {}
    for prop in PROPERTIES:
        n_x = len(prop.edges) - 1
        acc[prop.key] = {
            "hist_fesc": np.zeros((n_x, len(FESC_CENTERS)), dtype=np.float64),
            "count": np.zeros(n_x, dtype=np.float64),
        }
    return acc


def median_from_hist(centers: np.ndarray, hist: np.ndarray, min_count: int = MIN_COUNT) -> np.ndarray:
    out = np.full(hist.shape[0], np.nan, dtype=float)
    centers = np.asarray(centers, dtype=float)
    for i, row in enumerate(np.asarray(hist, dtype=float)):
        ok = np.isfinite(row) & (row > 0.0)
        total = float(np.sum(row[ok]))
        if total < min_count:
            continue
        x = centers[ok]
        w = row[ok]
        cdf = np.cumsum(w) / total
        out[i] = np.interp(0.5, cdf, x)
    return out


def build_cache() -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logn_edges": LOGN_EDGES,
        "fesc_edges": FESC_EDGES,
    }
    for prop in PROPERTIES:
        payload[f"{prop.key}_edges"] = prop.edges
        payload[f"{prop.key}_centers"] = 10.0 ** (0.5 * (prop.edges[:-1] + prop.edges[1:]))

    # NOTE: previously this copied per-snapshot stats from a month-old
    # legacy/supplement cache whenever the required keys happened to be
    # present, with no staleness check -- silently serving stale data for
    # any snapshot re-merged since. Every snapshot is now read fresh.
    for snap in SNAPS:
        # Paper-wide default is dust-free (2026-07-25 switch); this script
        # was missed in that migration and stayed on dtm until 2026-07-29.
        path = catalog_path(snap, "dustfree")
        print(f"[read] snap{snap:03d}: {path}", flush=True)
        acc = init_accumulators()
        n_mstar_repaired_stars = 0
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(handle["Ndot_int"].shape[0])
            star_minit_lookup = None

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                # 2026-08-22: the outside-star correction of Section 2 was
                # missing here, so this cache carried only 84-88 per cent of
                # the escaped budget while Figs. 9-12 carried all of it. The
                # paper's rule is that mass-binned global quantities use the
                # corrected photon RATES,
                #   Ndot_int^tot = Ndot_int^in + Ndot_out
                #   Ndot_esc^tot = f_esc^ISM (Ndot_int^in f_esc + Ndot_out)
                # while an unadorned f_esc stays f_esc^ISM * f_esc^resolved.
                # So `ndot` and `nesc` gain the outside term and `fesc`, which
                # is what the middle panel reports, deliberately does not.
                ndot_in = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
                fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                if "Ndot_outside" in handle:
                    ndot_out = np.clip(
                        np.asarray(handle["Ndot_outside"][start:stop], dtype=np.float64),
                        0.0, None)
                else:
                    ndot_out = np.zeros_like(ndot_in)
                base = np.isfinite(ndot_in) & (ndot_in > 0.0) & np.isfinite(fesc) & (fesc >= 0.0)
                if not np.any(base):
                    continue
                ndot_in = ndot_in[base]
                ndot_out = ndot_out[base]
                fesc = np.clip(fesc[base], 0.0, F_ESC_CLOUD)
                ndot = ndot_in + ndot_out
                nesc = ndot_in * fesc + F_ESC_CLOUD * ndot_out
                log_int = np.log10(ndot)
                pos_esc = nesc > 0.0

                for prop in PROPERTIES:
                    x, star_minit_lookup, n_repaired = property_values_msun_or_linear(
                        handle, prop, snap, start, stop, base, mass_unit, star_minit_lookup
                    )
                    n_mstar_repaired_stars += n_repaired
                    ok_x = np.isfinite(x) & (x > 0.0)
                    if not np.any(ok_x):
                        continue

                    xlog = np.log10(x[ok_x])
                    in_range = (xlog >= prop.edges[0]) & (xlog < prop.edges[-1])
                    if not np.any(in_range):
                        continue
                    xlog = xlog[in_range]
                    ndot_i = ndot[ok_x][in_range]
                    fesc_i = fesc[ok_x][in_range]
                    nesc_i = nesc[ok_x][in_range]
                    log_int_i = log_int[ok_x][in_range]

                    a = acc[prop.key]
                    a["hist_int"] += np.histogram2d(xlog, log_int_i, bins=[prop.edges, LOGN_EDGES])[0]
                    positive = nesc_i > 0.0
                    if np.any(positive):
                        a["hist_esc"] += np.histogram2d(
                            xlog[positive], np.log10(nesc_i[positive]), bins=[prop.edges, LOGN_EDGES]
                        )[0]
                    a["hist_fesc"] += np.histogram2d(xlog, fesc_i, bins=[prop.edges, FESC_EDGES])[0]
                    a["sum_fesc"] += np.histogram(xlog, bins=prop.edges, weights=fesc_i)[0]
                    a["sum_esc"] += np.histogram(xlog, bins=prop.edges, weights=nesc_i)[0]
                    a["count"] += np.histogram(xlog, bins=prop.edges)[0]

            # Halos whose stars all lie beyond R_200. Section 2: "Halos with
            # no stars inside R_200 but with outside sources are included
            # through the same expression with Ndot_int^in = 0." They carry
            # 0.5-12.6 per cent of the escaped budget, most of it at high z.
            # They enter the photon-rate accumulators only. They have no
            # resolved RT solution, so there is no f_esc to report for them
            # and they must stay out of hist_fesc/sum_fesc/count, which back
            # the middle panel and its MIN_COUNT mask.
            if "outside_only" in handle:
                g = handle["outside_only"]
                n_oo = int(g["Ndot_esc_corr"].shape[0])
                for start in range(0, n_oo, CHUNK_SIZE):
                    stop = min(start + CHUNK_SIZE, n_oo)
                    oo_esc = np.asarray(g["Ndot_esc_corr"][start:stop], dtype=np.float64)
                    oo_int = np.asarray(g["Ndot_outside"][start:stop], dtype=np.float64)
                    oo_ok = np.isfinite(oo_esc) & np.isfinite(oo_int) & (oo_int > 0.0)
                    if not np.any(oo_ok):
                        continue
                    for prop in PROPERTIES:
                        if prop.dataset not in g:
                            # SFR_200 is not carried for this group, so the
                            # SFR column keeps the uncorrected sample. Only
                            # the mhalo column reaches the paper.
                            continue
                        raw = np.asarray(g[prop.dataset][start:stop], dtype=np.float64)
                        x = raw * mass_unit if prop.kind == "mass" else raw
                        ok_x = oo_ok & np.isfinite(x) & (x > 0.0)
                        if not np.any(ok_x):
                            continue
                        xlog = np.log10(x[ok_x])
                        keep = (xlog >= prop.edges[0]) & (xlog < prop.edges[-1])
                        if not np.any(keep):
                            continue
                        xlog = xlog[keep]
                        e_i = oo_esc[ok_x][keep]
                        i_i = oo_int[ok_x][keep]
                        a = acc[prop.key]
                        a["hist_int"] += np.histogram2d(
                            xlog, np.log10(i_i), bins=[prop.edges, LOGN_EDGES])[0]
                        pos = e_i > 0.0
                        if np.any(pos):
                            a["hist_esc"] += np.histogram2d(
                                xlog[pos], np.log10(e_i[pos]), bins=[prop.edges, LOGN_EDGES])[0]
                        a["sum_esc"] += np.histogram(xlog, bins=prop.edges, weights=e_i)[0]

        prefix = f"snap{snap:03d}"
        payload[f"{prefix}_z"] = np.asarray(z, dtype=np.float64)
        payload[f"{prefix}_mstar_n_repaired_stars"] = np.asarray(n_mstar_repaired_stars, dtype=np.int64)
        for prop in PROPERTIES:
            for key, value in acc[prop.key].items():
                payload[f"{prefix}_{prop.key}_{key}"] = value
        if n_mstar_repaired_stars:
            print(f"[snap {snap:03d}] repaired M_stars from stars/m_init_star: {n_mstar_repaired_stars:,}", flush=True)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def build_dustfree_fesc_cache() -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "fesc_edges": FESC_EDGES,
    }
    for prop in PROPERTIES:
        payload[f"{prop.key}_edges"] = prop.edges

    for snap in SNAPS:
        path = catalog_path(snap, "dustfree")
        if not path.exists():
            print(f"[skip] snap{snap:03d}: missing {path}", flush=True)
            continue
        print(f"[read] snap{snap:03d} dustfree fesc: {path}", flush=True)
        acc = init_fesc_accumulators()
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            h = float(handle.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(handle["f_esc"].shape[0])
            star_minit_lookup = None

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                base = np.isfinite(fesc) & (fesc >= 0.0)
                if not np.any(base):
                    continue
                fesc = np.clip(fesc[base], 0.0, F_ESC_CLOUD)

                for prop in PROPERTIES:
                    x, star_minit_lookup, _n_repaired = property_values_msun_or_linear(
                        handle, prop, snap, start, stop, base, mass_unit, star_minit_lookup
                    )
                    ok_x = np.isfinite(x) & (x > 0.0)
                    if not np.any(ok_x):
                        continue

                    xlog = np.log10(x[ok_x])
                    in_range = (xlog >= prop.edges[0]) & (xlog < prop.edges[-1])
                    if not np.any(in_range):
                        continue
                    xlog = xlog[in_range]
                    fesc_i = fesc[ok_x][in_range]

                    a = acc[prop.key]
                    a["hist_fesc"] += np.histogram2d(xlog, fesc_i, bins=[prop.edges, FESC_EDGES])[0]
                    a["count"] += np.histogram(xlog, bins=prop.edges)[0]

        prefix = f"snap{snap:03d}_dustfree"
        for prop in PROPERTIES:
            for key, value in acc[prop.key].items():
                payload[f"{prefix}_{prop.key}_{key}"] = value

    DUSTFREE_FESC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DUSTFREE_FESC_CACHE, **payload)
    print(f"[write] {DUSTFREE_FESC_CACHE}", flush=True)
    return payload


def load_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE.exists():
        return build_cache()
    with np.load(CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
        return build_cache()
    return payload


def load_dustfree_fesc_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not DUSTFREE_FESC_CACHE.exists():
        return build_dustfree_fesc_cache()
    with np.load(DUSTFREE_FESC_CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
        return build_dustfree_fesc_cache()
    return payload


def redshift_colormap(stats: dict[str, np.ndarray]) -> tuple[mcolors.Colormap, mcolors.Normalize, dict[int, float]]:
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if int(snap) in SNAPS and f"snap{int(snap):03d}_z" in stats
    }
    if not z_by_snap:
        raise ValueError("No redshift values available for the selected snapshots")
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap


def figure_stem(variant: str | None = None, exclusions: bool = True) -> str:
    """Output basename, derived from EXCLUDED_SNAPS so it can never disagree
    with what is actually drawn. Also asserts the two tuples are consistent.

    With exclusions=False the "_noXXX" suffix is dropped, giving the stable
    name main.tex cites. Every EXCLUDED_SNAPS edit renames the suffixed file
    and silently breaks \\includegraphics, so the suffixed name is kept as the
    self-documenting archival copy and the stable one is rewritten alongside
    it on every run (see the copy in plot()).
    """
    overlap = sorted(set(EXCLUDED_SNAPS) & set(PLOT_SNAPS))
    if overlap:
        raise ValueError(
            f"EXCLUDED_SNAPS and PLOT_SNAPS both contain {overlap} -- the "
            "filename would claim an exclusion the figure does not honour."
        )
    missing = sorted(set(PLOT_SNAPS) - set(SNAPS))
    if missing:
        raise ValueError(f"PLOT_SNAPS entries absent from SNAPS (no cached stats): {missing}")
    base = "fig06c_property_escape_sweep_grid"
    if variant:
        base = f"{base}_{variant}"
    if not exclusions or not EXCLUDED_SNAPS:
        return base
    return base + "_no" + "_".join(f"{s:03d}" for s in sorted(EXCLUDED_SNAPS))


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(0.045, 0.92, label, transform=ax.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold")


def add_snap_colorbar(
    fig: plt.Figure,
    grid_left: float,
    grid_right: float,
    grid_top: float,
    cmap: mcolors.Colormap,
    norm: mcolors.Normalize,
):
    """Shared top redshift colorbar, aligned with the data columns."""
    cax = fig.add_axes([grid_left, grid_top, grid_right - grid_left, 0.020])
    return paper_redshift_colorbar(fig, cax, cmap, norm)


def log_limits(arrays: list[np.ndarray], pad_dex: float = 0.12) -> tuple[float, float]:
    values = np.concatenate([np.ravel(a) for a in arrays])
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size == 0:
        return 1.0, 10.0
    # Round out to whole decades, but add the padding INSIDE the rounding
    # rather than before it. Padding first means a value that sits just under
    # a decade boundary is pushed over it and costs a whole empty decade:
    # the outside-star correction moved the largest median from 10^55.89 to
    # 10^55.94, and `ceil(55.94 + 0.10)` handed the top panel a ylim of 10^57
    # with nothing above 10^56 in it. A decade is only added when the data
    # would otherwise sit within EDGE_GAP_DEX of the frame.
    EDGE_GAP_DEX = 0.04
    lo_log = np.log10(np.nanmin(values))
    hi_log = np.log10(np.nanmax(values))
    lo_dec = np.floor(lo_log)
    hi_dec = np.ceil(hi_log)
    if lo_log - lo_dec < EDGE_GAP_DEX:
        lo_dec -= 1.0
    if hi_dec - hi_log < EDGE_GAP_DEX:
        hi_dec += 1.0
    return 10.0**lo_dec, 10.0**hi_dec


def plot(
    force: bool = False,
    properties: tuple[PropertySpec, ...] = PROPERTIES,
    variant: str | None = None,
) -> None:
    setup_style()
    stats = load_stats(force=force)
    dustfree_stats = load_dustfree_fesc_stats(force=force) if SHOW_DUSTFREE_FESC else {}
    cmap, norm, z_by_snap = redshift_colormap(stats)

    ncols = len(properties)
    # Keep the full grid's square main panels; compress the halo-only figure.
    left, right, bottom, top = 0.086, 0.965, 0.086, 0.925
    fig_width_in = 9.2 * ncols / 3.0
    col_width_in = fig_width_in * (right - left) / ncols
    halo_only = ncols == 1 and properties[0].key == "mhalo"
    main_row_ratio = 0.85 if halo_only else 1.0
    height_ratios = (main_row_ratio, main_row_ratio, 0.33 / 0.95)
    axes_height_in = col_width_in * sum(height_ratios)
    fig_height_in = axes_height_in / (top - bottom)

    fig = plt.figure(figsize=(fig_width_in, fig_height_in))
    fig.patch.set_facecolor(FIG_BG)
    grid = fig.add_gridspec(
        3,
        ncols,
        height_ratios=height_ratios,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        wspace=0.0,
        hspace=0.0,
    )
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(ncols)] for i in range(3)])

    top_values: list[np.ndarray] = []
    for snap in PLOT_SNAPS:
        for prop in properties:
            if prop.key == "mstar" and snap in MSTAR_EXCLUDED_SNAPS:
                continue
            prefix = f"snap{snap:03d}_{prop.key}"
            top_values.append(10.0 ** median_from_hist(LOGN_CENTERS, stats[f"{prefix}_hist_int"]))
            top_values.append(10.0 ** median_from_hist(LOGN_CENTERS, stats[f"{prefix}_hist_esc"]))
    ydot_lim = log_limits(top_values, pad_dex=0.10)

    fesc_values: list[np.ndarray] = []
    for snap in PLOT_SNAPS:
        for prop in properties:
            if prop.key == "mstar" and snap in MSTAR_EXCLUDED_SNAPS:
                continue
            prefix = f"snap{snap:03d}_{prop.key}"
            count = np.asarray(stats[f"{prefix}_count"], dtype=float)
            ok = count >= MIN_COUNT
            fesc_values.append(median_from_hist(FESC_CENTERS, stats[f"{prefix}_hist_fesc"])[ok])
    fesc_finite = np.concatenate(fesc_values)
    fesc_finite = fesc_finite[np.isfinite(fesc_finite)]
    fesc_lo = max(0.0, float(np.min(fesc_finite)) - 0.012) if fesc_finite.size else 0.0
    fesc_hi = F_ESC_CLOUD * 1.05

    for j, prop in enumerate(properties):
        x = np.asarray(stats[f"{prop.key}_centers"], dtype=float)
        for snap in PLOT_SNAPS:
            if prop.key == "mstar" and snap in MSTAR_EXCLUDED_SNAPS:
                continue
            # 2026-08-22: dropped the special-cased black reference curve for
            # BLACK_SNAP (the lowest-z epoch). Matches fig19_budget_
            # concentration.pdf's convention instead: every curve, including
            # the lowest z, gets its colour from the same continuous
            # redshift_cmap_norm() used everywhere else. That colormap's
            # anchors already reach down to z = 4.0 (a dark maroon, not pure
            # black), so z = 4.75 does not need singling out to stay legible.
            color = cmap(norm(z_by_snap[snap]))
            prefix = f"snap{snap:03d}_{prop.key}"
            count = np.asarray(stats[f"{prefix}_count"], dtype=float)
            ok = count >= MIN_COUNT
            if np.count_nonzero(ok) < 2:
                continue

            med_int = 10.0 ** median_from_hist(LOGN_CENTERS, stats[f"{prefix}_hist_int"])
            med_esc = 10.0 ** median_from_hist(LOGN_CENTERS, stats[f"{prefix}_hist_esc"])
            med_fesc = median_from_hist(FESC_CENTERS, stats[f"{prefix}_hist_fesc"])
            mean_fesc = np.divide(
                stats[f"{prefix}_sum_fesc"],
                count,
                out=np.full_like(count, np.nan, dtype=float),
                where=count > 0.0,
            )
            esc = np.asarray(stats[f"{prefix}_sum_esc"], dtype=float)
            total_esc = float(np.nansum(esc))
            cum_share = np.cumsum(esc[::-1])[::-1] / total_esc if total_esc > 0.0 else np.full_like(esc, np.nan)

            esc_lw = 2.65
            int_lw = 2.35
            fesc_lw = 2.65
            share_lw = 2.65
            axes[0, j].plot(
                x[ok],
                med_esc[ok],
                color=color,
                lw=esc_lw,
                path_effects=line_outline(esc_lw, extra=0.8),
            )
            axes[0, j].plot(
                x[ok],
                med_int[ok],
                color=color,
                lw=int_lw,
                ls="--",
                alpha=0.94,
                path_effects=line_outline(int_lw, extra=0.75),
            )
            axes[1, j].plot(
                x[ok],
                med_fesc[ok],
                color=color,
                lw=fesc_lw,
                path_effects=line_outline(fesc_lw, extra=0.8),
            )
            if SHOW_DTM_MEAN_FESC:
                mean_lw = 1.55
                axes[1, j].plot(
                    x[ok],
                    mean_fesc[ok],
                    color=color,
                    lw=mean_lw,
                    ls=":",
                    alpha=0.92,
                    path_effects=line_outline(mean_lw, extra=0.55),
                )
            df_prefix = f"snap{snap:03d}_dustfree_{prop.key}"
            if SHOW_DUSTFREE_FESC and f"{df_prefix}_hist_fesc" in dustfree_stats:
                count_df = np.asarray(dustfree_stats[f"{df_prefix}_count"], dtype=float)
                ok_df = count_df >= MIN_COUNT
                med_fesc_df = median_from_hist(FESC_CENTERS, dustfree_stats[f"{df_prefix}_hist_fesc"])
                if np.count_nonzero(ok_df & np.isfinite(med_fesc_df)) >= 2:
                    df_lw = 1.45
                    axes[1, j].plot(
                        x[ok_df],
                        med_fesc_df[ok_df],
                        color=color,
                        lw=df_lw,
                        ls="--",
                        alpha=0.62,
                        path_effects=line_outline(df_lw, extra=0.5),
                    )
            axes[2, j].plot(
                x[ok],
                cum_share[ok],
                color=color,
                lw=share_lw,
                path_effects=line_outline(share_lw, extra=0.8),
            )

        for i in range(3):
            axes[i, j].set_facecolor(PANEL_BG)
            # set_axisbelow(True) would put the ticks under the curves along
            # with the gridlines, and the two cannot be split while both live
            # on the axis container (Axes.draw paints each axis as one unit
            # at the container's zorder). Ticks are raised above the curves
            # here; the gridlines are re-created by hand at low zorder once
            # the locators and limits are final, further below.
            axes[i, j].xaxis.set_zorder(10)
            axes[i, j].yaxis.set_zorder(10)
            axes[i, j].set_xscale("log")
            axes[i, j].xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
            axes[i, j].xaxis.set_minor_locator(
                mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=40)
            )
            axes[i, j].tick_params(
                direction="in",
                which="both",
                top=False,
                right=False,
                bottom=True,
                left=True,
                color="black",
                labelcolor="black",
            )
            axes[i, j].tick_params(which="major", length=5.0, width=1.10)
            axes[i, j].tick_params(which="minor", length=2.7, width=0.78)
            axes[i, j].xaxis.set_minor_formatter(mticker.NullFormatter())
            for spine in axes[i, j].spines.values():
                spine.set_color("black")
                spine.set_linewidth(1.45)
        axes[0, j].set_yscale("log")
        axes[0, j].yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
        axes[0, j].yaxis.set_minor_locator(
            mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=80)
        )
        axes[0, j].set_ylim(*ydot_lim)
        axes[1, j].set_ylim(fesc_lo, fesc_hi)
        axes[1, j].yaxis.set_major_locator(mticker.FixedLocator([0.05, 0.10, 0.15]))
        axes[1, j].yaxis.set_major_formatter(mticker.FixedFormatter(["", "0.10", "0.15"]))
        axes[1, j].yaxis.set_minor_locator(mticker.MultipleLocator(0.025))
        axes[2, j].set_ylim(0.0, 1.02)
        axes[2, j].yaxis.set_major_locator(mticker.FixedLocator([0.0, 0.25, 0.50, 0.75, 1.00]))
        axes[2, j].yaxis.set_major_formatter(mticker.FixedFormatter(["0.00", "0.25", "0.50", "0.75", ""]))
        axes[2, j].yaxis.set_minor_locator(mticker.MultipleLocator(0.125))
        axes[2, j].set_xlabel(prop.xlabel)
        # Checked against the cache: the true range where any snapshot's bins
        # clear MIN_COUNT is [1.23e8, 3.89e12] for mhalo, [3.89e5, 2.24e11]
        # for mstar, and [4.27e-4, 107.2] for sfr, all narrower than the
        # PROPERTIES edges (mhalo/sfr in particular carry close to half a dex
        # of unused axis past the real data). These bounds pad the true range
        # by roughly 0.1-0.2 dex on each side rather than leaving it to
        # autoscale's default margin.
        xlim = {"mhalo": (1.0e8, 6.0e12), "mstar": (3.0e5, 3.0e11), "sfr": (3.0e-4, 1.3e2)}[prop.key]
        for ax in axes[:, j]:
            ax.set_xlim(*xlim)
            # Hand-drawn replacement for yaxis.grid(), at a zorder below the
            # curves (which sit at 2-3) while the ticks stay above them.
            lo, hi = ax.get_ylim()
            for y in ax.yaxis.get_majorticklocs():
                if lo < y < hi:
                    ax.axhline(y, color=PANEL_GRID, lw=0.50, alpha=0.92, zorder=0.4)

    if any(prop.key == "mhalo" for prop in properties):
        background = load_selection_completeness()
        for j, prop in enumerate(properties):
            if prop.key != "mhalo":
                continue
            for ax in axes[:, j]:
                add_selection_shade(ax, background)
            if background is not None:
                add_selection_marker(axes[2, j], background)
                paper_completeness_colorbar(fig, axes[0, j], right=0.56, bottom=0.83)

    for ax in axes[0, :]:
        ax.tick_params(labelbottom=False)
    for ax in axes[1, :]:
        ax.tick_params(labelbottom=False)

    for row in range(3):
        for ax in axes[row, 1:]:
            plt.setp(ax.get_yticklabels(), visible=False)

    # Shared edges are still real axes, but hiding their tick combs makes the
    # 3x3 matrix read as one tight instrument rather than nine separate plots.
    for ax in axes[:, :-1].ravel():
        ax.spines["right"].set_visible(False)
        ax.tick_params(which="both", right=False)
    for ax in axes[:, 1:].ravel():
        ax.tick_params(which="both", left=False)
    for ax in axes[:-1, :].ravel():
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(which="both", bottom=False)
    for ax in axes[1:, :].ravel():
        ax.tick_params(which="both", top=False)

    axes[0, 0].set_ylabel(r"$\mathrm{Halo}\ \ \dot N\ [\mathrm{photons\ s^{-1}}]$")
    axes[1, 0].set_ylabel(r"$\mathrm{Halo}\ \ f_{\rm esc}$")
    # Words rather than the symbol: F_esc against f_esc carried the whole
    # difference between "cumulative budget share" and "escape fraction" on
    # one letter case. Deliberately not called a CDF of anything: the panel
    # accumulates Ndot_esc (f_esc never enters the numerator or denominator
    # here) and runs over M_halo, so neither "f_esc CDF" (that is fig09c,
    # P(>f_esc)) nor "Ndot_esc CDF" is right, the latter naming the weight as
    # if it were the abscissa. "(>M_halo)" is dropped as redundant with the x
    # axis, and "photon" because the row above already says [photons s^-1]
    # and the label is set vertically in a panel only ~150 pt tall.
    axes[2, 0].set_ylabel(r"$\mathrm{Escape\ Share}$")

    legend_main_lw = 2.65
    legend_sub_lw = 2.35
    legend_col = 1 if ncols > 1 else 0
    axes[0, legend_col].legend(
        handles=[
            Line2D(
                [],
                [],
                color="0.18",
                lw=legend_main_lw,
                ls="-",
                label="Escaped",
                path_effects=line_outline(legend_main_lw, extra=0.8),
            ),
            Line2D(
                [],
                [],
                color="0.18",
                lw=legend_sub_lw,
                ls="--",
                label="Intrinsic",
                path_effects=line_outline(legend_sub_lw, extra=0.75),
            ),
        ],
        loc="lower right",
    )
    if SHOW_DTM_MEAN_FESC:
        legend_mean_lw = 1.8
        axes[1, 0].legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color="0.18",
                    lw=legend_main_lw,
                    ls="-",
                    label="Median",
                    path_effects=line_outline(legend_main_lw, extra=0.8),
                ),
                Line2D(
                    [],
                    [],
                    color="0.18",
                    lw=legend_mean_lw,
                    ls=":",
                    label="Mean",
                    path_effects=line_outline(legend_mean_lw, extra=0.6),
                ),
            ],
            loc="lower right",
        )
    cbar = add_snap_colorbar(fig, left, right, top, cmap, norm)
    if halo_only:
        cbar.ax.get_xticklabels()[-1].set_horizontalalignment("right")
    export_bbox = redshift_figure_bbox(fig, cbar)
    if halo_only:
        # Match fig01c's tight horizontal padding without moving the panels.
        tight = fig.get_tightbbox(fig.canvas.get_renderer())
        export_bbox = Bbox.from_extents(tight.x0 - 0.025, export_bbox.y0,
                                        tight.x1 + 0.025, export_bbox.y1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = figure_stem(variant=variant)
    stable_stem = figure_stem(variant=variant, exclusions=False)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
        print(f"[write] {out}", flush=True)
        text_dir = ROOT / "text" / "fig"
        text_dir.mkdir(parents=True, exist_ok=True)
        # Both names, always: the suffixed one records which snapshots were
        # dropped, the stable one is what main.tex cites so an EXCLUDED_SNAPS
        # edit can no longer leave the paper pointing at a stale render.
        for name in dict.fromkeys((f"{stem}.{ext}", f"{stable_stem}.{ext}")):
            text_out = text_dir / name
            fig.savefig(text_out, bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
            print(f"[write] {text_out}", flush=True)
    plt.close(fig)


PROPERTIES_BY_KEY = {prop.key: prop for prop in PROPERTIES}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the stats cache")
    parser.add_argument(
        "--only",
        choices=sorted(PROPERTIES_BY_KEY),
        action="append",
        help="restrict the grid to these property columns (repeatable); default is all three",
    )
    args = parser.parse_args()
    if args.only:
        selected = tuple(PROPERTIES_BY_KEY[key] for key in args.only)
        variant = "_".join(args.only) + "_only"
    else:
        selected = PROPERTIES
        variant = None
    plot(force=args.force, properties=selected, variant=variant)


if __name__ == "__main__":
    main()
