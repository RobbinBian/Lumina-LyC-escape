#!/usr/bin/env python3
"""
Follow-up diagnostics for the SPHINX-style Lumina LyC Figure 7.

These plots turn the intrinsic- and escaped-photon weighted distributions into
more direct escape diagnostics:

* bin-integrated <f_esc>(X) = sum Ndot_esc / sum Ndot_int
* escaped/intrinsic PDF ratios
* z~6 two-dimensional phase-space maps of <f_esc>
* z~6 cumulative photon contribution by halo mass
* z~6 property distributions split by f_esc class
"""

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
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

import plot_sphinx_style_diagnostics as sphinx
import smith_plot_style as smith
from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm


TARGET_Z = 6.0
PHASE_SPACE_CACHE = sphinx.CACHE_DIR / "sphinx_style_phase_space_z6_v2.npz"
ESCAPE_SELECTION_CACHE = sphinx.CACHE_DIR / "escape_selection_phase_space_z6_v1.npz"
BRIGHT_LEAKER_CACHE = sphinx.CACHE_DIR / "bright_producer_leaker_phase_space_snap097_v1.npz"
MIN_1D_COUNT = sphinx.MIN_BIN_COUNT
MIN_PHASE_COUNT = 20
MIN_SELECTION_COUNT = 35
FESC_FLOOR = 1.0e-4
FESC_MAP_VMIN = 0.04
FESC_VMAX = sphinx.F_ESC_CLOUD
BRIGHT_LEAKER_SNAP = 97
BRIGHT_PRODUCER_FRACTION = 0.10
LEAKER_LOW_QUANTILE = 0.25
LEAKER_HIGH_QUANTILE = 0.75
MAX_CLASS_POINTS = 30_000
GATE_MIN_COUNT = 100
MATCH_BIN_WIDTH = 0.15
MATCH_MIN_PER_BIN = 2
CHANNEL_N_PAIRS = 3


def paper_redshift_colormap(stats: dict[str, np.ndarray]):
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap, REDSHIFT_TICKS
PHASE_BIN_WIDTH = 0.05


@dataclass(frozen=True)
class PhasePair:
    x_key: str
    y_key: str
    label: str

    @property
    def cache_key(self) -> str:
        return f"{self.x_key}__{self.y_key}"


FOLLOWUP_PROPERTY_KEYS = (
    "mhalo",
    "mstar",
    "sfr",
    "sigma_gas_vir",
    "ngas_mean",
    "zstar_lyc",
)

PHASE_PAIRS = (
    PhasePair("mhalo", "sfr", r"$M_{\rm halo}$--SFR"),
    PhasePair("mstar", "ssfr200", r"$M_\star$--sSFR"),
    PhasePair("mhalo", "ngas_mean", r"$M_{\rm halo}$--$\langle n_{\rm gas}\rangle_V$"),
    PhasePair("mstar", "sigma_gas_vir", r"$M_\star$--$\Sigma_{\rm gas}$"),
)

BRIGHT_LEAKER_PAIRS = (
    PhasePair("mhalo", "sfr", r"$M_{\rm halo}$--SFR"),
    PhasePair("mhalo", "ngas_mean", r"$M_{\rm halo}$--$\langle n_{\rm gas}\rangle_V$"),
    PhasePair("mstar", "sigma_gas_vir", r"$M_\star$--$\Sigma_{\rm gas}$"),
    PhasePair("ssfr200", "sigma_gas_vir", r"sSFR--$\Sigma_{\rm gas}$"),
)

GATE_PAIRS = (
    PhasePair("sfr", "ngas_mean", r"SFR--$\langle n_{\rm gas}\rangle_V$"),
    PhasePair("ssfr200", "ngas_mean", r"sSFR--$\langle n_{\rm gas}\rangle_V$"),
    PhasePair("sfr", "sigma_gas_vir", r"SFR--$\Sigma_{\rm gas}$"),
    PhasePair("ssfr200", "sigma_gas_vir", r"sSFR--$\Sigma_{\rm gas}$"),
)

FESC_GROUPS = (
    (-np.inf, np.log10(0.01), r"$f_{\rm esc}<1\%$", "#5b6770"),
    (np.log10(0.01), np.log10(0.10), r"$1\%-10\%$", "#d28b26"),
    (np.log10(0.10), np.inf, r"$>10\%$", "#c73e4e"),
)


def prop_by_key(key: str) -> sphinx.PropertySpec:
    for prop in sphinx.PROPERTIES:
        if prop.key == key:
            return prop
    raise KeyError(key)


def followup_props() -> tuple[sphinx.PropertySpec, ...]:
    return tuple(prop_by_key(key) for key in FOLLOWUP_PROPERTY_KEYS)


def phase_edges(prop: sphinx.PropertySpec) -> np.ndarray:
    n = int(np.ceil((prop.edges[-1] - prop.edges[0]) / PHASE_BIN_WIDTH))
    return prop.edges[0] + PHASE_BIN_WIDTH * np.arange(n + 1, dtype=np.float64)


def select_snap_nearest_z(stats: dict[str, np.ndarray], target_z: float = TARGET_Z) -> int:
    rows = []
    for snap in np.asarray(stats["snaps"], dtype=int):
        key = f"snap{snap:03d}_z"
        if key in stats:
            rows.append((abs(float(stats[key]) - target_z), int(snap)))
    if not rows:
        raise RuntimeError("No snapshots with redshift metadata found in stats cache")
    return min(rows)[1]


def save_figure(fig: plt.Figure, stem: str) -> Path:
    sphinx.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = sphinx.OUT_DIR / f"{stem}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    text_fig_dir = sphinx.ROOT / "text" / "fig"
    text_fig_dir.mkdir(parents=True, exist_ok=True)
    for src in (out, out.with_suffix(".pdf")):
        shutil.copy2(src, text_fig_dir / src.name)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def finite_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0.0,
    )


def plot_binned_fesc_relations(stats: dict[str, np.ndarray]) -> Path:
    sphinx.setup_style()
    props = followup_props()
    cmap, norm, z_by_snap, z_ticks = paper_redshift_colormap(stats)
    snaps = sorted(z_by_snap, key=lambda snap: z_by_snap[snap], reverse=True)

    fig, axes = plt.subplots(3, 2, figsize=(7.05, 8.55), sharey=True)
    axes = axes.ravel()

    for i, (ax, prop) in enumerate(zip(axes, props)):
        centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
        x = 10.0**centers
        xlim_log = sphinx.PLOT_XLIM_LOG.get(prop.key, (prop.edges[0], prop.edges[-1]))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10.0**xlim_log[0], 10.0**xlim_log[1])
        ax.set_ylim(FESC_FLOOR, 0.24)
        ax.grid(True, which="major", color="0.84", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(prop.label)
        if i % 2 == 0:
            ax.set_ylabel(r"$\langle f_{\rm esc}\rangle_{\dot N_{\rm int}}$")
        else:
            ax.tick_params(labelleft=False)
        ax.text(
            0.055,
            0.90,
            prop.cache_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 1.0},
        )

        for snap in snaps:
            int_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_int_hist"], dtype=float)
            esc_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_esc_hist"], dtype=float)
            count = np.asarray(stats[f"snap{snap:03d}_{prop.key}_count"], dtype=float)
            mean_fesc = finite_ratio(esc_hist, int_hist)
            ok = (count >= MIN_1D_COUNT) & np.isfinite(mean_fesc) & (mean_fesc > 0.0)
            if np.count_nonzero(ok) < 2:
                continue
            ax.plot(x[ok], mean_fesc[ok], color=cmap(norm(z_by_snap[snap])), lw=1.05, alpha=0.90)

    axes[0].legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="0.20",
                lw=1.25,
                label=r"$\sum\dot N_{\rm esc}/\sum\dot N_{\rm int}$ in each bin",
            )
        ],
        loc="lower left",
        handlelength=2.2,
        fontsize=6.8,
    )

    cax = fig.add_axes([0.895, 0.075, 0.018, 0.875])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=4)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.065, top=0.970, hspace=0.0, wspace=0.0)
    return save_figure(fig, "fig07h_binned_fesc_vs_properties")


MAIN_RATIO_KEYS = ("mhalo", "mstar", "sfr", "sigma_star_vir", "ngas_mean", "zstar_lyc")


def _budget_quantiles(edges: np.ndarray, hist: np.ndarray, qs=(0.16, 0.5, 0.84)) -> np.ndarray:
    """Property values enclosing fractions `qs` of a photon-weighted histogram."""
    total = float(np.sum(hist))
    if total <= 0.0:
        return np.full(len(qs), np.nan)
    cum = np.concatenate([[0.0], np.cumsum(hist)]) / total
    return np.interp(qs, cum, edges)


def plot_budget_property_brackets(stats: dict[str, np.ndarray]) -> Path:
    """Host-property brackets of the escaped and intrinsic LyC budgets vs z.

    Same statistic as fig. 6 of Yeh et al. (2023) — the property value below
    which {16, 50, 84} per cent of the global photon rates are produced —
    presented in the house style: escaped as a solid curve with a same-color
    16-84 band, intrinsic as a dark dashed median with dotted brackets.
    """
    smith.setup_style()
    props = [p for p in sphinx.PROPERTIES if p.key in MAIN_RATIO_KEYS]
    _, _, z_by_snap, _ = paper_redshift_colormap(stats)
    snaps = sorted(z_by_snap, key=lambda snap: z_by_snap[snap])  # low z first
    zs = np.array([z_by_snap[s] for s in snaps])

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.6), sharex=True)
    axes = np.asarray(axes).ravel()

    for i, (ax, prop) in enumerate(zip(axes, props)):
        q_esc = np.full((len(snaps), 3), np.nan)
        q_int = np.full((len(snaps), 3), np.nan)
        for j, snap in enumerate(snaps):
            int_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_int_hist"], dtype=float)
            esc_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_esc_hist"], dtype=float)
            q_int[j] = _budget_quantiles(prop.edges, int_hist)
            q_esc[j] = _budget_quantiles(prop.edges, esc_hist)

        smith.band(
            ax, zs, 10.0 ** q_esc[:, 1], 10.0 ** q_esc[:, 0], 10.0 ** q_esc[:, 2],
            color=smith.PALETTE["steel"],
        )
        ax.plot(zs, 10.0 ** q_int[:, 1], color=smith.PALETTE["slate"], lw=2.0, ls="--")
        for q in (0, 2):
            ax.plot(zs, 10.0 ** q_int[:, q], color=smith.PALETTE["slate"], lw=1.2, ls=":")

        ax.set_yscale("log")
        ax.set_xlim(4.5, 15.4)
        ax.xaxis.set_major_locator(mticker.FixedLocator([5, 7, 9, 11, 13, 15]))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(1.0))
        ax.set_ylabel(prop.label)
        smith.corner_tag(ax, prop.cache_label)
        if i >= 3:
            ax.set_xlabel("Redshift")

    axes[0].legend(
        handles=[
            Line2D([0], [0], color=smith.PALETTE["steel"], lw=2.2, label="Escaped"),
            Line2D([0], [0], color=smith.PALETTE["slate"], lw=2.0, ls="--", label="Intrinsic"),
            Line2D([0], [0], color=smith.PALETTE["slate"], lw=1.2, ls=":", label=r"$16\!-\!84\%$"),
        ],
        loc="lower left",
    )

    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.095, top=0.975, hspace=0.05, wspace=0.30)
    return save_figure(fig, "fig07j_budget_property_brackets")
# Reference epochs used by the atlas figures: z = 11.9, 8.9, 7.0, 4.8.
RATIO_EPOCH_SNAPS = (36, 57, 80, 121)
RATIO_EPOCH_COLORS = {36: "#5e4fa2", 57: "#00a1a7", 80: "#e8a33d", 121: "#8b1a1a"}
# Stricter bin-count floor than MIN_1D_COUNT: the ratio is a tail-sensitive
# statistic and low-count bins produce spurious spikes.
RATIO_MIN_COUNT = 150


def plot_escaped_intrinsic_pdf_ratio(stats: dict[str, np.ndarray]) -> Path:
    sphinx.setup_style()
    # Main-text version keeps only the properties with significant
    # escaped-vs-intrinsic reweighting; the flat panels (sSFR, Sigma_gas,
    # R_vir, R_eff) remain in the appendix PDF/CDF figure.  Only the four
    # reference epochs are shown to keep the evolution readable.
    props = [p for p in sphinx.PROPERTIES if p.key in MAIN_RATIO_KEYS]
    _, _, z_by_snap, _ = paper_redshift_colormap(stats)

    fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.35), sharey=True)
    axes = np.asarray(axes).ravel()

    for i, (ax, prop) in enumerate(zip(axes, props)):
        centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
        x = 10.0**centers
        xlim_log = sphinx.PLOT_XLIM_LOG.get(prop.key, (prop.edges[0], prop.edges[-1]))

        ax.set_xscale("log")
        ax.set_xlim(10.0**xlim_log[0], 10.0**xlim_log[1])
        ax.set_ylim(-0.48, 0.28)
        ax.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
        ax.axhspan(-0.02, 0.02, color="0.88", lw=0)
        ax.axhline(0.0, color="0.35", lw=0.7)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(prop.label, fontsize=7.8)
        if i % 3 == 0:
            ax.set_ylabel(r"$\log_{10}(P_{\rm esc}/P_{\rm int})$")
        else:
            ax.tick_params(labelleft=False)
        ax.text(
            0.05,
            0.93,
            prop.cache_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 1.0},
        )

        for snap in RATIO_EPOCH_SNAPS:
            if snap not in z_by_snap:
                continue
            int_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_int_hist"], dtype=float)
            esc_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_esc_hist"], dtype=float)
            count = np.asarray(stats[f"snap{snap:03d}_{prop.key}_count"], dtype=float)
            int_total = float(np.sum(int_hist))
            esc_total = float(np.sum(esc_hist))
            if int_total <= 0.0 or esc_total <= 0.0:
                continue
            ratio = finite_ratio(esc_hist / esc_total, int_hist / int_total)
            log_ratio = np.full_like(ratio, np.nan)
            ok = (count >= RATIO_MIN_COUNT) & np.isfinite(ratio) & (ratio > 0.0)
            log_ratio[ok] = np.log10(ratio[ok])
            if np.count_nonzero(ok) < 2:
                continue
            ax.plot(
                x,
                log_ratio,
                color=RATIO_EPOCH_COLORS[snap],
                lw=1.6,
                label=rf"$z={z_by_snap[snap]:.1f}$",
            )

    axes[0].legend(loc="lower right", fontsize=6.9, handlelength=1.7, labelspacing=0.3)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.105, top=0.975, hspace=0.42, wspace=0.10)
    return save_figure(fig, "fig07i_escaped_intrinsic_pdf_ratio")


def initialize_phase_payload(snap: int, z: float) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "pairs": np.asarray([pair.cache_key for pair in PHASE_PAIRS]),
    }
    for pair in PHASE_PAIRS:
        x_prop = prop_by_key(pair.x_key)
        y_prop = prop_by_key(pair.y_key)
        x_edges = phase_edges(x_prop)
        y_edges = phase_edges(y_prop)
        key = pair.cache_key
        shape = (len(x_edges) - 1, len(y_edges) - 1)
        payload[f"{key}_x_edges"] = x_edges
        payload[f"{key}_y_edges"] = y_edges
        payload[f"{key}_int_hist"] = np.zeros(shape, dtype=np.float64)
        payload[f"{key}_esc_hist"] = np.zeros(shape, dtype=np.float64)
        payload[f"{key}_count"] = np.zeros(shape, dtype=np.float64)
    return payload


def add_phase_histogram(
    payload: dict[str, np.ndarray],
    pair: PhasePair,
    logs: dict[str, np.ndarray],
    ndot: np.ndarray,
    escaped: np.ndarray,
    valid: np.ndarray,
) -> None:
    x_prop = prop_by_key(pair.x_key)
    y_prop = prop_by_key(pair.y_key)
    x_edges = phase_edges(x_prop)
    y_edges = phase_edges(y_prop)
    x = logs[pair.x_key]
    y = logs[pair.y_key]
    ok = valid & np.isfinite(x) & np.isfinite(y)
    ok &= (x >= x_edges[0]) & (x <= x_edges[-1])
    ok &= (y >= y_edges[0]) & (y <= y_edges[-1])
    if not np.any(ok):
        return

    key = pair.cache_key
    payload[f"{key}_int_hist"] += np.histogram2d(
        x[ok], y[ok], bins=(x_edges, y_edges), weights=ndot[ok]
    )[0]
    payload[f"{key}_esc_hist"] += np.histogram2d(
        x[ok], y[ok], bins=(x_edges, y_edges), weights=escaped[ok]
    )[0]
    payload[f"{key}_count"] += np.histogram2d(x[ok], y[ok], bins=(x_edges, y_edges))[0]


def build_phase_space_cache(snap: int) -> dict[str, np.ndarray]:
    path = sphinx.catalog_path(snap)
    if not path.exists():
        raise FileNotFoundError(path)

    print(f"[read phase-space] snap{snap:03d} {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        z = float(f.attrs["Redshift"])
        h = float(f.attrs["HubbleParam"])
        n_total = int(f["Ndot_int"].shape[0])
        payload = initialize_phase_payload(snap, z)

        needed_keys = sorted({key for pair in PHASE_PAIRS for key in (pair.x_key, pair.y_key)})
        for start in range(0, n_total, sphinx.CHUNK_SIZE):
            stop = min(start + sphinx.CHUNK_SIZE, n_total)
            if start and start % (sphinx.CHUNK_SIZE * 2) == 0:
                print(f"  phase-space snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
            fesc = sphinx.F_ESC_CLOUD * np.asarray(f["f_esc"][start:stop], dtype=np.float64)
            valid = np.isfinite(ndot) & (ndot > 0.0) & np.isfinite(fesc) & (fesc >= 0.0)
            if not np.any(valid):
                continue

            logs_all = sphinx.read_property_logs(f, start, stop, h, z)
            logs = {key: logs_all[key] for key in needed_keys}
            escaped = ndot * np.clip(fesc, 0.0, None)
            for pair in PHASE_PAIRS:
                add_phase_histogram(payload, pair, logs, ndot, escaped, valid)

    tmp = PHASE_SPACE_CACHE.with_name(f"{PHASE_SPACE_CACHE.stem}.tmp{PHASE_SPACE_CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(PHASE_SPACE_CACHE)
    print(f"[write] {PHASE_SPACE_CACHE}", flush=True)
    return payload


def load_phase_space_cache(snap: int, force: bool = False) -> dict[str, np.ndarray]:
    if not force and PHASE_SPACE_CACHE.exists():
        with np.load(PHASE_SPACE_CACHE, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        if int(payload.get("snap", -1)) == snap:
            return payload
    return build_phase_space_cache(snap)


def build_escape_selection_cache(snap: int) -> dict[str, np.ndarray]:
    old_cache = PHASE_SPACE_CACHE
    try:
        globals()["PHASE_SPACE_CACHE"] = ESCAPE_SELECTION_CACHE
        return build_phase_space_cache(snap)
    finally:
        globals()["PHASE_SPACE_CACHE"] = old_cache


def load_escape_selection_cache(snap: int, force: bool = False) -> dict[str, np.ndarray]:
    if not force and ESCAPE_SELECTION_CACHE.exists():
        with np.load(ESCAPE_SELECTION_CACHE, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        expected_pairs = tuple(pair.cache_key for pair in PHASE_PAIRS)
        cached_pairs = tuple(str(x) for x in np.asarray(payload.get("pairs", [])))
        if int(payload.get("snap", -1)) == snap and cached_pairs == expected_pairs:
            return payload
    return build_escape_selection_cache(snap)


def weighted_median_y(y_centers: np.ndarray, hist: np.ndarray, min_total: float = 0.0) -> np.ndarray:
    out = np.full(hist.shape[0], np.nan, dtype=np.float64)
    for i, row in enumerate(hist):
        total = float(np.nansum(row))
        if total <= min_total:
            continue
        cdf = np.cumsum(row, dtype=np.float64) / total
        good = np.isfinite(cdf)
        if np.count_nonzero(good) >= 2:
            out[i] = float(np.interp(0.5, cdf[good], y_centers[good]))
    return out


def escape_selection_axis_label(key: str) -> str:
    labels = {
        "mhalo": r"$M_{\rm halo}$ [$M_\odot$]",
        "mstar": r"$M_\star$ [$M_\odot$]",
        "sfr": r"SFR [$M_\odot\,{\rm yr}^{-1}$]",
        "ssfr200": r"sSFR [Gyr$^{-1}$]",
        "ngas_mean": r"$\langle n_{\rm gas}\rangle_V$ [cm$^{-3}$]",
    }
    return labels.get(key, prop_by_key(key).label)


def finite_positive_levels(values: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite) & (finite > 0.0)]
    if finite.size < 10:
        return np.asarray([])
    levels = np.unique(np.nanquantile(finite, quantiles))
    return levels[np.isfinite(levels) & (levels > 0.0)]


def plot_escape_selection_phase_space(stats: dict[str, np.ndarray], force: bool = False) -> Path:
    sphinx.setup_style()
    snap = select_snap_nearest_z(stats)
    phase = load_escape_selection_cache(snap, force=force)
    z = float(phase["z"])

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.05, 5.85),
        sharex=False,
        sharey=False,
        gridspec_kw={"hspace": 0.0, "wspace": 0.0},
    )
    axes = axes.ravel()
    mesh = None

    for i, (ax, pair) in enumerate(zip(axes, PHASE_PAIRS)):
        x_prop = prop_by_key(pair.x_key)
        y_prop = prop_by_key(pair.y_key)
        key = pair.cache_key
        x_edges = np.asarray(phase[f"{key}_x_edges"], dtype=float)
        y_edges = np.asarray(phase[f"{key}_y_edges"], dtype=float)
        x_centers_log = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centers_log = 0.5 * (y_edges[:-1] + y_edges[1:])
        x_centers = 10.0**x_centers_log
        y_centers = 10.0**y_centers_log

        int_hist = np.asarray(phase[f"{key}_int_hist"], dtype=float)
        esc_hist = np.asarray(phase[f"{key}_esc_hist"], dtype=float)
        count = np.asarray(phase[f"{key}_count"], dtype=float)
        fesc_map = finite_ratio(esc_hist, int_hist)
        fesc_map = np.where((count >= MIN_SELECTION_COUNT) & np.isfinite(fesc_map), fesc_map, np.nan)

        mesh = ax.pcolormesh(
            10.0**x_edges,
            10.0**y_edges,
            fesc_map.T,
            cmap="magma",
            norm=Normalize(vmin=FESC_MAP_VMIN, vmax=FESC_VMAX),
            shading="auto",
        )

        int_for_contour = np.where(int_hist > 0.0, int_hist, np.nan)
        levels = finite_positive_levels(int_for_contour, (0.72, 0.88, 0.96))
        if levels.size >= 2:
            ax.contour(
                x_centers,
                y_centers,
                int_for_contour.T,
                levels=levels,
                colors="white",
                linewidths=0.70,
                alpha=0.72,
            )
            ax.contour(
                x_centers,
                y_centers,
                int_for_contour.T,
                levels=levels[-1:],
                colors="0.15",
                linewidths=0.55,
                alpha=0.80,
            )

        int_med = weighted_median_y(y_centers_log, int_hist, min_total=0.0)
        esc_med = weighted_median_y(y_centers_log, esc_hist, min_total=0.0)
        ok_int = np.isfinite(int_med)
        ok_esc = np.isfinite(esc_med)
        ax.plot(x_centers[ok_int], 10.0**int_med[ok_int], color="white", lw=1.20, ls="--", label="Intrinsic median")
        ax.plot(x_centers[ok_esc], 10.0**esc_med[ok_esc], color="0.05", lw=1.35, label="Escaped median")

        ax.set_xscale("log")
        ax.set_yscale("log")
        xlim_log = sphinx.PLOT_XLIM_LOG.get(pair.x_key, (x_prop.edges[0], x_prop.edges[-1]))
        ylim_log = sphinx.PLOT_XLIM_LOG.get(pair.y_key, (y_prop.edges[0], y_prop.edges[-1]))
        ax.set_xlim(10.0**xlim_log[0], 10.0**xlim_log[1])
        ax.set_ylim(10.0**ylim_log[0], 10.0**ylim_log[1])
        ax.set_xlabel(escape_selection_axis_label(pair.x_key))
        ax.set_ylabel(escape_selection_axis_label(pair.y_key))
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.text(
            0.045,
            0.925,
            pair.label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )
        if i in (1, 3):
            ax.tick_params(labelleft=False)
            ax.set_ylabel("")
        if i in (0, 1):
            ax.tick_params(labelbottom=False)
            ax.set_xlabel("")

    axes[0].legend(
        handles=[
            Line2D([0], [0], color="0.05", lw=1.35, label="Escaped median"),
            Line2D([0], [0], color="white", lw=1.20, ls="--", label="Intrinsic median"),
            Line2D([0], [0], color="white", lw=0.70, label="Intrinsic contours"),
        ],
        loc="lower right",
        fontsize=6.1,
        handlelength=1.9,
    )

    if mesh is not None:
        cax = fig.add_axes([0.905, 0.105, 0.022, 0.835])
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_ticks([0.04, 0.08, 0.12, 0.16, 0.18])
        cbar.set_label(r"$\langle f_{\rm esc}\rangle_{\dot N_{\rm int}}$", labelpad=3)
    fig.text(0.095, 0.965, rf"$z={z:.2f}$", ha="left", va="top", fontsize=8.8)
    def hide_right_edge_formatter(xmax: float):
        base = matplotlib.ticker.LogFormatterMathtext(base=10)
        def _fmt(value, pos=None):
            if np.isclose(np.log10(value), np.log10(xmax), atol=0.02):
                return ""
            return base(value)
        return FuncFormatter(_fmt)

    axes[2].xaxis.set_major_formatter(hide_right_edge_formatter(axes[2].get_xlim()[1]))
    fig.subplots_adjust(left=0.095, right=0.890, bottom=0.085, top=0.940, hspace=0.0, wspace=0.015)
    return save_figure(fig, "fig07_escape_selection_phase_space")


def plot_phase_space_maps(stats: dict[str, np.ndarray], force: bool = False) -> Path:
    sphinx.setup_style()
    snap = select_snap_nearest_z(stats)
    phase = load_phase_space_cache(snap, force=force)
    z = float(phase["z"])

    fig, axes = plt.subplots(2, 2, figsize=(7.05, 6.35))
    axes = axes.ravel()
    mesh = None

    for ax, pair in zip(axes, PHASE_PAIRS):
        x_prop = prop_by_key(pair.x_key)
        y_prop = prop_by_key(pair.y_key)
        key = pair.cache_key
        x_edges = np.asarray(phase[f"{key}_x_edges"], dtype=float)
        y_edges = np.asarray(phase[f"{key}_y_edges"], dtype=float)
        int_hist = np.asarray(phase[f"{key}_int_hist"], dtype=float)
        esc_hist = np.asarray(phase[f"{key}_esc_hist"], dtype=float)
        count = np.asarray(phase[f"{key}_count"], dtype=float)
        fesc_map = finite_ratio(esc_hist, int_hist)
        fesc_map = np.where((count >= MIN_PHASE_COUNT) & (fesc_map > 0.0), fesc_map, np.nan)

        mesh = ax.pcolormesh(
            10.0**x_edges,
            10.0**y_edges,
            fesc_map.T,
            cmap="magma",
            norm=Normalize(vmin=FESC_MAP_VMIN, vmax=FESC_VMAX),
            shading="auto",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        xlim_log = sphinx.PLOT_XLIM_LOG.get(pair.x_key, (x_prop.edges[0], x_prop.edges[-1]))
        ylim_log = sphinx.PLOT_XLIM_LOG.get(pair.y_key, (y_prop.edges[0], y_prop.edges[-1]))
        ax.set_xlim(10.0**xlim_log[0], 10.0**xlim_log[1])
        ax.set_ylim(10.0**ylim_log[0], 10.0**ylim_log[1])
        ax.set_xlabel(x_prop.label)
        ax.set_ylabel(y_prop.label)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.text(
            0.055,
            0.90,
            pair.label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 1.0},
        )

    if mesh is not None:
        cax = fig.add_axes([0.890, 0.115, 0.030, 0.785])
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_ticks([0.06, 0.09, 0.12, 0.15, 0.18])
        cbar.set_label(r"$\langle f_{\rm esc}\rangle_{\dot N_{\rm int}}$", labelpad=4)
    fig.text(0.095, 0.965, rf"$z={z:.2f}$", ha="left", va="top", fontsize=8.8)
    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.085, top=0.940, hspace=0.0, wspace=0.0)
    return save_figure(fig, "fig07j_phase_space_fesc_maps_z6")


def quantile_mass_from_hist(log_centers: np.ndarray, hist: np.ndarray, q: float) -> float:
    total = float(np.sum(hist))
    if total <= 0.0:
        return np.nan
    cdf = np.cumsum(hist) / total
    good = np.isfinite(cdf)
    if np.count_nonzero(good) < 2:
        return np.nan
    return 10.0 ** float(np.interp(q, cdf[good], log_centers[good]))


def sci_latex(value: float) -> str:
    if not np.isfinite(value) or value <= 0.0:
        return r"\mathrm{nan}"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10.0**exponent
    return rf"{mantissa:.2f}\times10^{{{exponent:d}}}"


def plot_cumulative_mhalo_contribution(stats: dict[str, np.ndarray]) -> Path:
    sphinx.setup_style()
    snap = select_snap_nearest_z(stats)
    z = float(stats[f"snap{snap:03d}_z"])
    prop = prop_by_key("mhalo")
    log_centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
    x = 10.0**log_centers
    int_hist = np.asarray(stats[f"snap{snap:03d}_mhalo_int_hist"], dtype=float)
    esc_hist = np.asarray(stats[f"snap{snap:03d}_mhalo_esc_hist"], dtype=float)
    int_total = float(np.sum(int_hist))
    esc_total = float(np.sum(esc_hist))
    cdf_int = np.cumsum(int_hist) / int_total
    cdf_esc = np.cumsum(esc_hist) / esc_total

    quantiles = (0.50, 0.80, 0.90)
    int_q = {q: quantile_mass_from_hist(log_centers, int_hist, q) for q in quantiles}
    esc_q = {q: quantile_mass_from_hist(log_centers, esc_hist, q) for q in quantiles}

    fig, ax = plt.subplots(figsize=(4.95, 3.75))
    ax.set_xscale("log")
    ax.set_xlim(10.0**8.0, 10.0**13.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, which="major", color="0.84", lw=0.42)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_xlabel(prop.label)
    ax.set_ylabel(r"$F(<M_{\rm halo})$")
    ax.plot(x, cdf_int, color="0.25", lw=1.7, label=r"intrinsic")
    ax.plot(x, cdf_esc, color=sphinx.RED, lw=1.7, label=r"escaped")

    for q in quantiles:
        ax.axhline(q, color="0.78", lw=0.60, ls=":")
        ax.axvline(int_q[q], color="0.35", lw=0.75, ls=":", alpha=0.85)
        ax.axvline(esc_q[q], color=sphinx.RED, lw=0.75, ls=":", alpha=0.85)

    text = "\n".join(
        [
            rf"$z={z:.2f}$",
            rf"$M_{{50,esc}}={sci_latex(esc_q[0.50])}\,M_\odot$",
            rf"$M_{{80,esc}}={sci_latex(esc_q[0.80])}\,M_\odot$",
            rf"$M_{{90,esc}}={sci_latex(esc_q[0.90])}\,M_\odot$",
        ]
    )
    ax.text(
        0.04,
        0.94,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
    )
    ax.legend(loc="lower right", handlelength=2.2)

    summary_lines = [
        f"snap {snap:03d}",
        f"z {z:.8f}",
        "quantile intrinsic_Mhalo_Msun escaped_Mhalo_Msun",
    ]
    for q in quantiles:
        summary_lines.append(f"{q:.2f} {int_q[q]:.8e} {esc_q[q]:.8e}")
    summary = sphinx.OUT_DIR / "fig07k_cumulative_mhalo_contribution_z6_summary.txt"
    summary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[write] {summary}", flush=True)

    fig.subplots_adjust(left=0.125, right=0.965, bottom=0.145, top=0.965)
    return save_figure(fig, "fig07k_cumulative_mhalo_contribution_z6")


def plot_property_distributions_by_fesc(stats: dict[str, np.ndarray]) -> Path:
    sphinx.setup_style()
    props = followup_props()
    snap = select_snap_nearest_z(stats)
    z = float(stats[f"snap{snap:03d}_z"])
    logf = np.asarray(stats["logf_centers"], dtype=float)

    fig, axes = plt.subplots(3, 2, figsize=(7.05, 8.20))
    axes = axes.ravel()

    for i, (ax, prop) in enumerate(zip(axes, props)):
        centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
        x = 10.0**centers
        dlogx = float(np.median(np.diff(prop.edges)))
        xlim_log = sphinx.PLOT_XLIM_LOG.get(prop.key, (prop.edges[0], prop.edges[-1]))
        hist2d = np.asarray(stats[f"snap{snap:03d}_{prop.key}_fesc_hist"], dtype=float)
        pdf_max = 0.0

        ax.set_xscale("log")
        ax.set_xlim(10.0**xlim_log[0], 10.0**xlim_log[1])
        ax.grid(True, which="major", color="0.84", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(prop.label)
        if i % 2 == 0:
            ax.set_ylabel("PDF")
        else:
            ax.tick_params(labelleft=False)

        for lo, hi, label, color in FESC_GROUPS:
            mask = (logf >= lo) & (logf < hi)
            hist = np.sum(hist2d[:, mask], axis=1)
            total = float(np.sum(hist))
            if total <= 0.0:
                continue
            pdf = hist / total / dlogx
            ok = pdf > 0.0
            pdf_max = max(pdf_max, float(np.max(pdf[ok])) if np.any(ok) else 0.0)
            ax.plot(x[ok], pdf[ok], color=color, lw=1.35, label=label)

        if pdf_max > 0.0:
            ax.set_ylim(0.0, pdf_max * 1.08)

    axes[0].legend(loc="upper right", handlelength=2.0, fontsize=6.8)
    fig.text(0.095, 0.965, rf"$z={z:.2f}$", ha="left", va="top", fontsize=8.8)
    fig.subplots_adjust(left=0.095, right=0.965, bottom=0.065, top=0.940, hspace=0.0, wspace=0.0)
    return save_figure(fig, "fig07l_property_distributions_by_fesc_z6")


def build_bright_leaker_cache(snap: int = BRIGHT_LEAKER_SNAP) -> dict[str, np.ndarray]:
    path = sphinx.catalog_path(snap)
    if not path.exists():
        raise FileNotFoundError(path)

    print(f"[read bright producers] snap{snap:03d} {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        z = float(f.attrs["Redshift"])
        h = float(f.attrs["HubbleParam"])
        ndot_all = np.asarray(f["Ndot_int"], dtype=np.float64)
        ok_ndot = np.isfinite(ndot_all) & (ndot_all > 0.0)
        if np.count_nonzero(ok_ndot) == 0:
            raise RuntimeError(f"snap{snap:03d} has no positive Ndot_int values")
        ndot_threshold = float(np.nanquantile(ndot_all[ok_ndot], 1.0 - BRIGHT_PRODUCER_FRACTION))
        del ndot_all

        needed_keys = sorted({key for pair in BRIGHT_LEAKER_PAIRS for key in (pair.x_key, pair.y_key)})
        values: dict[str, list[np.ndarray]] = {key: [] for key in needed_keys}
        ndot_parts: list[np.ndarray] = []
        fesc_parts: list[np.ndarray] = []
        n_total = int(f["Ndot_int"].shape[0])

        for start in range(0, n_total, sphinx.CHUNK_SIZE):
            stop = min(start + sphinx.CHUNK_SIZE, n_total)
            if start and start % (sphinx.CHUNK_SIZE * 2) == 0:
                print(f"  bright snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
            fesc_catalog = np.asarray(f["f_esc"][start:stop], dtype=np.float64)
            fesc = sphinx.F_ESC_CLOUD * np.clip(fesc_catalog, 0.0, 1.0)
            bright = (
                np.isfinite(ndot)
                & (ndot >= ndot_threshold)
                & np.isfinite(fesc)
                & (fesc >= 0.0)
            )
            if not np.any(bright):
                continue

            logs_all = sphinx.read_property_logs(f, start, stop, h, z)
            for key in needed_keys:
                values[key].append(logs_all[key][bright])
            ndot_parts.append(ndot[bright])
            fesc_parts.append(fesc[bright])

    arrays = {key: np.concatenate(parts) for key, parts in values.items()}
    arrays["ndot_int"] = np.concatenate(ndot_parts)
    arrays["fesc"] = np.concatenate(fesc_parts)
    finite_fesc = arrays["fesc"][np.isfinite(arrays["fesc"])]
    low_cut = float(np.nanquantile(finite_fesc, LEAKER_LOW_QUANTILE))
    high_cut = float(np.nanquantile(finite_fesc, LEAKER_HIGH_QUANTILE))
    payload: dict[str, np.ndarray] = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "bright_fraction": np.asarray(BRIGHT_PRODUCER_FRACTION, dtype=np.float64),
        "ndot_threshold": np.asarray(ndot_threshold, dtype=np.float64),
        "fesc_low_cut": np.asarray(low_cut, dtype=np.float64),
        "fesc_high_cut": np.asarray(high_cut, dtype=np.float64),
        "property_keys": np.asarray(list(arrays.keys())),
    }
    payload.update(arrays)

    sphinx.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = BRIGHT_LEAKER_CACHE.with_name(f"{BRIGHT_LEAKER_CACHE.stem}.tmp{BRIGHT_LEAKER_CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(BRIGHT_LEAKER_CACHE)
    print(f"[write] {BRIGHT_LEAKER_CACHE}", flush=True)
    print(
        "[bright leakers] "
        f"snap{snap:03d} z={z:.3f}, "
        f"Nbright={arrays['fesc'].size:,}, "
        f"log10 Ndot_int threshold={np.log10(ndot_threshold):.3f}, "
        f"low/high fesc cuts={low_cut:.4f}/{high_cut:.4f}",
        flush=True,
    )
    return payload


def load_bright_leaker_cache(snap: int = BRIGHT_LEAKER_SNAP, force: bool = False) -> dict[str, np.ndarray]:
    if not force and BRIGHT_LEAKER_CACHE.exists():
        with np.load(BRIGHT_LEAKER_CACHE, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        if int(payload.get("snap", -1)) == snap:
            print(
                "[bright leakers cache] "
                f"snap{snap:03d} z={float(payload['z']):.3f}, "
                f"Nbright={np.asarray(payload['fesc']).size:,}, "
                f"log10 Ndot_int threshold={np.log10(float(payload['ndot_threshold'])):.3f}, "
                f"low/high fesc cuts={float(payload['fesc_low_cut']):.4f}/"
                f"{float(payload['fesc_high_cut']):.4f}",
                flush=True,
            )
            return payload
    return build_bright_leaker_cache(snap)


def density_levels_from_log_hist(hist: np.ndarray, fractions: tuple[float, ...]) -> np.ndarray:
    finite = hist[np.isfinite(hist) & (hist > 0.0)]
    if finite.size < 10:
        return np.asarray([])
    levels = np.unique(np.nanquantile(finite, fractions))
    return levels[np.isfinite(levels) & (levels > 0.0)]


def class_point_sample(
    rng: np.random.Generator,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    max_points: int = MAX_CLASS_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(mask & np.isfinite(x) & np.isfinite(y))
    if idx.size > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)
    return x[idx], y[idx]


def edge_log_formatter(ax: plt.Axes, axis: str, hide_low: bool = False, hide_high: bool = False) -> FuncFormatter:
    base = matplotlib.ticker.LogFormatterMathtext(base=10)

    def _fmt(value: float, pos: int | None = None) -> str:
        lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
        log_value = np.log10(value)
        if hide_low and np.isclose(log_value, np.log10(lo), atol=0.025):
            return ""
        if hide_high and np.isclose(log_value, np.log10(hi), atol=0.025):
            return ""
        return base(value)

    return FuncFormatter(_fmt)


def plot_bright_producer_leaker_phase_space(force: bool = False) -> Path:
    sphinx.setup_style()
    data = load_bright_leaker_cache(BRIGHT_LEAKER_SNAP, force=force)
    z = float(data["z"])
    fesc = np.asarray(data["fesc"], dtype=float)
    low_cut = float(data["fesc_low_cut"])
    high_cut = float(data["fesc_high_cut"])
    low_mask = fesc <= low_cut
    high_mask = fesc >= high_cut

    print(
        "[bright leakers plot] "
        f"Nbright={fesc.size:,}, Nlow={np.count_nonzero(low_mask):,}, "
        f"Nhigh={np.count_nonzero(high_mask):,}",
        flush=True,
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.05, 5.45),
        gridspec_kw={"hspace": 0.0, "wspace": 0.0},
    )
    axes = axes.ravel()
    rng = np.random.default_rng(20260627)
    low_color = "#2b6cb0"
    high_color = "#d9483b"

    for i, (ax, pair) in enumerate(zip(axes, BRIGHT_LEAKER_PAIRS)):
        x_prop = prop_by_key(pair.x_key)
        y_prop = prop_by_key(pair.y_key)
        x = np.asarray(data[pair.x_key], dtype=float)
        y = np.asarray(data[pair.y_key], dtype=float)
        xlim = sphinx.PLOT_XLIM_LOG.get(pair.x_key, (x_prop.edges[0], x_prop.edges[-1]))
        ylim = sphinx.PLOT_XLIM_LOG.get(pair.y_key, (y_prop.edges[0], y_prop.edges[-1]))
        x_edges = np.linspace(xlim[0], xlim[1], 65)
        y_edges = np.linspace(ylim[0], ylim[1], 65)
        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= x_edges[0])
            & (x <= x_edges[-1])
            & (y >= y_edges[0])
            & (y <= y_edges[-1])
        )

        all_hist = np.histogram2d(x[valid], y[valid], bins=(x_edges, y_edges))[0]
        all_plot = np.where(all_hist > 0.0, all_hist, np.nan)
        vmax = float(np.nanmax(all_plot)) if np.any(np.isfinite(all_plot)) else 1.0
        ax.pcolormesh(
            10.0**x_edges,
            10.0**y_edges,
            all_plot.T,
            cmap="Greys",
            norm=LogNorm(vmin=1.0, vmax=max(vmax, 2.0)),
            shading="auto",
            alpha=0.62,
        )

        for mask, color, lw in ((low_mask, low_color, 1.25), (high_mask, high_color, 1.35)):
            class_valid = valid & mask
            hx = np.histogram2d(x[class_valid], y[class_valid], bins=(x_edges, y_edges))[0]
            levels = density_levels_from_log_hist(hx, (0.70, 0.86, 0.95))
            x_cent = 10.0 ** (0.5 * (x_edges[:-1] + x_edges[1:]))
            y_cent = 10.0 ** (0.5 * (y_edges[:-1] + y_edges[1:]))
            if levels.size >= 2:
                ax.contour(
                    x_cent,
                    y_cent,
                    hx.T,
                    levels=levels,
                    colors=color,
                    linewidths=lw,
                    alpha=0.96,
                )
            sx, sy = class_point_sample(rng, x, y, class_valid)
            ax.scatter(
                10.0**sx,
                10.0**sy,
                s=1.5,
                color=color,
                alpha=0.10,
                linewidths=0.0,
                rasterized=True,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10.0**xlim[0], 10.0**xlim[1])
        ax.set_ylim(10.0**ylim[0], 10.0**ylim[1])
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_ylabel(escape_selection_axis_label(pair.y_key))
        ax.set_xlabel(escape_selection_axis_label(pair.x_key))
        if i == 0:
            ax.text(
                0.045,
                0.985,
                rf"$z={z:.2f}$; top {BRIGHT_PRODUCER_FRACTION:.0%} producers",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
            )
        ax.text(
            0.045,
            0.875 if i == 0 else 0.925,
            pair.label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )
        if i in (0, 1):
            ax.tick_params(labeltop=True, labelbottom=False)
            ax.set_xlabel("")
        if i in (1, 3):
            ax.yaxis.set_label_position("right")
            ax.tick_params(labelright=True, labelleft=False)
        if i in (0, 2):
            ax.xaxis.set_major_formatter(edge_log_formatter(ax, "x", hide_high=True))
        if i in (1, 3):
            ax.xaxis.set_major_formatter(edge_log_formatter(ax, "x", hide_low=True))

    handles = [
        Line2D([0], [0], color="0.45", lw=4.0, alpha=0.55, label="bright producers"),
        Line2D([0], [0], color=low_color, lw=1.45, label="low leakers"),
        Line2D([0], [0], color=high_color, lw=1.45, label="high leakers"),
    ]
    axes[0].legend(handles=handles, loc="lower right", fontsize=6.6, handlelength=2.1)
    fig.subplots_adjust(left=0.100, right=0.900, bottom=0.085, top=0.915, hspace=0.0, wspace=0.0)
    return save_figure(fig, "fig07_bright_producer_leaker_phase_space")


def plot_bright_producer_gate_probability(force: bool = False) -> Path:
    sphinx.setup_style()
    data = load_bright_leaker_cache(BRIGHT_LEAKER_SNAP, force=force)
    z = float(data["z"])
    fesc = np.asarray(data["fesc"], dtype=float)
    high_mask = fesc >= float(data["fesc_high_cut"])

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.05, 5.25),
        gridspec_kw={"hspace": 0.0, "wspace": 0.0},
    )
    axes = axes.ravel()
    mesh = None

    for i, (ax, pair) in enumerate(zip(axes, GATE_PAIRS)):
        x_prop = prop_by_key(pair.x_key)
        y_prop = prop_by_key(pair.y_key)
        xlim = sphinx.PLOT_XLIM_LOG.get(pair.x_key, (x_prop.edges[0], x_prop.edges[-1]))
        ylim = sphinx.PLOT_XLIM_LOG.get(pair.y_key, (y_prop.edges[0], y_prop.edges[-1]))
        x_edges = np.linspace(xlim[0], xlim[1], 58)
        y_edges = np.linspace(ylim[0], ylim[1], 58)
        x = np.asarray(data[pair.x_key], dtype=float)
        y = np.asarray(data[pair.y_key], dtype=float)
        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= x_edges[0])
            & (x <= x_edges[-1])
            & (y >= y_edges[0])
            & (y <= y_edges[-1])
        )

        count = np.histogram2d(x[valid], y[valid], bins=(x_edges, y_edges))[0]
        high_count = np.histogram2d(x[valid & high_mask], y[valid & high_mask], bins=(x_edges, y_edges))[0]
        prob = finite_ratio(high_count, count)
        prob = np.where(count >= GATE_MIN_COUNT, prob, np.nan)

        mesh = ax.pcolormesh(
            10.0**x_edges,
            10.0**y_edges,
            prob.T,
            cmap="magma",
            norm=Normalize(vmin=0.05, vmax=0.50),
            shading="auto",
        )
        x_cent = 10.0 ** (0.5 * (x_edges[:-1] + x_edges[1:]))
        y_cent = 10.0 ** (0.5 * (y_edges[:-1] + y_edges[1:]))
        count_levels = density_levels_from_log_hist(count, (0.55, 0.78, 0.92, 0.98))
        if count_levels.size >= 2:
            ax.contour(
                x_cent,
                y_cent,
                count.T,
                levels=count_levels,
                colors="0.35",
                linewidths=0.65,
                alpha=0.72,
            )
        if np.count_nonzero(np.isfinite(prob)) >= 10:
            try:
                ax.contour(
                    x_cent,
                    y_cent,
                    prob.T,
                    levels=[1.0 - LEAKER_HIGH_QUANTILE],
                    colors="white",
                    linewidths=1.05,
                    alpha=0.95,
                )
            except ValueError:
                pass

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10.0**xlim[0], 10.0**xlim[1])
        ax.set_ylim(10.0**ylim[0], 10.0**ylim[1])
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(escape_selection_axis_label(pair.x_key))
        ax.set_ylabel(escape_selection_axis_label(pair.y_key))
        ax.text(
            0.045,
            0.925,
            pair.label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )
        if i == 0:
            ax.text(
                0.045,
                0.825,
                rf"$z={z:.2f}$; top {BRIGHT_PRODUCER_FRACTION:.0%} producers",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.3,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
            )
        if i in (0, 1):
            ax.tick_params(labelbottom=False)
            ax.set_xlabel("")
        if i in (1, 3):
            ax.tick_params(labelleft=False)
            ax.set_ylabel("")
        if i in (0, 2):
            ax.xaxis.set_major_formatter(edge_log_formatter(ax, "x", hide_high=True))
        if i in (1, 3):
            ax.xaxis.set_major_formatter(edge_log_formatter(ax, "x", hide_low=True))

    if mesh is not None:
        cax = fig.add_axes([0.908, 0.085, 0.020, 0.830])
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label(r"$P({\rm high\ leaker}\mid X,Y)$", labelpad=3)
        cbar.set_ticks([0.05, 0.15, 0.25, 0.35, 0.45, 0.50])
    fig.subplots_adjust(left=0.100, right=0.895, bottom=0.085, top=0.915, hspace=0.0, wspace=0.0)
    return save_figure(fig, "fig07a_bright_producer_gate_probability")


def matched_high_low_indices(
    data: dict[str, np.ndarray],
    rng_seed: int = 20260627,
) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(rng_seed)
    fesc = np.asarray(data["fesc"], dtype=float)
    log_mhalo = np.asarray(data["mhalo"], dtype=float)
    log_ndot = np.log10(np.asarray(data["ndot_int"], dtype=float))
    high = fesc >= float(data["fesc_high_cut"])
    low = fesc <= float(data["fesc_low_cut"])
    valid = np.isfinite(log_mhalo) & np.isfinite(log_ndot)

    m0 = np.floor(np.nanmin(log_mhalo[valid]) / MATCH_BIN_WIDTH) * MATCH_BIN_WIDTH
    n0 = np.floor(np.nanmin(log_ndot[valid]) / MATCH_BIN_WIDTH) * MATCH_BIN_WIDTH
    m_bin = np.floor((log_mhalo - m0) / MATCH_BIN_WIDTH).astype(np.int64)
    n_bin = np.floor((log_ndot - n0) / MATCH_BIN_WIDTH).astype(np.int64)
    combo = m_bin * 10000 + n_bin

    low_take: list[np.ndarray] = []
    high_take: list[np.ndarray] = []
    matched_bins = 0
    for key in np.unique(combo[valid & (high | low)]):
        low_idx = np.flatnonzero(valid & low & (combo == key))
        high_idx = np.flatnonzero(valid & high & (combo == key))
        take = min(low_idx.size, high_idx.size)
        if take < MATCH_MIN_PER_BIN:
            continue
        matched_bins += 1
        low_take.append(rng.choice(low_idx, size=take, replace=False))
        high_take.append(rng.choice(high_idx, size=take, replace=False))

    if not low_take:
        return np.asarray([], dtype=int), np.asarray([], dtype=int), 0
    return np.concatenate(low_take), np.concatenate(high_take), matched_bins


def draw_distribution_column(
    ax: plt.Axes,
    values: np.ndarray,
    xpos: float,
    color: str,
    width: float = 0.25,
) -> tuple[float, float, float]:
    vals = values[np.isfinite(values)]
    p01, p99 = np.nanpercentile(vals, [1.0, 99.0])
    pad = 0.08 * max(p99 - p01, 1.0e-6)
    hist, edges = np.histogram(vals, bins=46, range=(p01 - pad, p99 + pad))
    centers = 0.5 * (edges[:-1] + edges[1:])
    scale = width * hist / max(float(np.max(hist)), 1.0)
    ax.fill_betweenx(centers, xpos - scale, xpos + scale, color=color, alpha=0.23, lw=0)
    p16, med, p84 = np.nanpercentile(vals, [16.0, 50.0, 84.0])
    ax.plot([xpos, xpos], [p16, p84], color=color, lw=1.8)
    ax.plot(xpos, med, marker="o", ms=3.5, color=color, mec="white", mew=0.35)
    return float(p16), float(med), float(p84)


def plot_matched_high_low_leaker_controls(force: bool = False) -> Path:
    sphinx.setup_style()
    data = load_bright_leaker_cache(BRIGHT_LEAKER_SNAP, force=force)
    low_idx, high_idx, matched_bins = matched_high_low_indices(data)
    print(
        "[matched controls] "
        f"matched_bins={matched_bins:,}, Nlow={low_idx.size:,}, Nhigh={high_idx.size:,}, "
        f"bin_width={MATCH_BIN_WIDTH:.2f} dex",
        flush=True,
    )

    diagnostics = (
        ("ngas_mean", r"$\log_{10}\,\langle n_{\rm gas}\rangle_V$ [cm$^{-3}$]"),
        ("sigma_gas_vir", r"$\log_{10}\,\Sigma_{\rm gas}$ [$M_\odot\,{\rm pkpc}^{-2}$]"),
        ("ssfr200", r"$\log_{10}\,{\rm sSFR}$ [Gyr$^{-1}$]"),
        ("sfr", r"$\log_{10}\,{\rm SFR}$ [$M_\odot\,{\rm yr}^{-1}$]"),
        ("mstar", r"$\log_{10}\,M_\star$ [$M_\odot$]"),
    )
    low_color = "#2b6cb0"
    high_color = "#d9483b"
    fig, axes = plt.subplots(len(diagnostics), 1, figsize=(3.55, 6.45), sharex=True)
    for ax, (key, ylabel) in zip(axes, diagnostics):
        arr = np.asarray(data[key], dtype=float)
        low_vals = arr[low_idx]
        high_vals = arr[high_idx]
        draw_distribution_column(ax, low_vals, 0.86, low_color)
        draw_distribution_column(ax, high_vals, 1.14, high_color)
        both = np.concatenate([low_vals[np.isfinite(low_vals)], high_vals[np.isfinite(high_vals)]])
        ylo, yhi = np.nanpercentile(both, [0.5, 99.5])
        pad = 0.12 * (yhi - ylo)
        ax.set_ylim(ylo - pad, yhi + pad)
        ax.set_xlim(0.52, 1.48)
        ax.set_xticks([0.86, 1.14])
        ax.set_xticklabels(["low", "high"], rotation=0)
        ax.set_ylabel(ylabel)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.grid(axis="y", color="0.88", lw=0.45)

    axes[0].text(
        0.05,
        0.96,
        rf"$z={float(data['z']):.2f}$" + "\n" + rf"matched in $M_{{\rm halo}}$ and $\dot N_{{\rm int}}$",
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
    )
    axes[-1].legend(
        handles=[
            Line2D([0], [0], color=low_color, lw=1.8, marker="o", ms=3.5, label="matched low leakers"),
            Line2D([0], [0], color=high_color, lw=1.8, marker="o", ms=3.5, label="matched high leakers"),
        ],
        loc="lower right",
        fontsize=6.2,
        handlelength=1.5,
    )
    fig.subplots_adjust(left=0.235, right=0.985, bottom=0.070, top=0.975, hspace=0.0)
    return save_figure(fig, "fig07b_matched_high_low_leaker_controls")


def ring_pixel_centers(nside: int = 10) -> tuple[np.ndarray, np.ndarray]:
    lon: list[float] = []
    lat: list[float] = []
    npix = 12 * nside**2
    ncap = 2 * nside * (nside - 1)
    for ipix in range(1, npix + 1):
        if ipix <= ncap:
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ipix)))
            iphi = ipix - 2 * iring * (iring - 1)
            z = 1.0 - iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        elif ipix <= npix - ncap:
            ip = ipix - ncap - 1
            iring = ip // (4 * nside) + nside
            iphi = ip % (4 * nside) + 1
            z = (2 * nside - iring) * 2.0 / (3.0 * nside)
            shift = 0.5 if ((iring + nside) % 2 == 0) else 0.0
            phi = (iphi - shift) * np.pi / (2.0 * nside)
        else:
            ip = npix - ipix + 1
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ip)))
            iphi = ip - 2 * iring * (iring - 1)
            z = -1.0 + iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        lon.append(((phi + np.pi) % (2.0 * np.pi)) - np.pi)
        lat.append(np.arcsin(np.clip(z, -1.0, 1.0)))
    return np.asarray(lon), np.asarray(lat)


def map_gini(arr: np.ndarray) -> float:
    sorted_arr = np.sort(np.asarray(arr, dtype=float))
    total = float(np.sum(sorted_arr))
    if total <= 0:
        return np.nan
    n = sorted_arr.size
    ii = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(ii * sorted_arr) / (n * total)) - (n + 1) / n)


def map_half_flux_area(arr: np.ndarray) -> float:
    values = np.sort(np.asarray(arr, dtype=float))[::-1]
    total = float(np.sum(values))
    if total <= 0:
        return np.nan
    return float((np.searchsorted(np.cumsum(values), 0.5 * total) + 1) / values.size)


def map_top_fraction(arr: np.ndarray, frac: float = 0.10) -> float:
    values = np.asarray(arr, dtype=float)
    total = float(np.sum(values))
    if total <= 0:
        return np.nan
    n_top = max(1, int(round(frac * values.size)))
    return float(np.sum(np.partition(values, -n_top)[-n_top:]) / total)


def fold_mu_profile(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    south = mu[:50]
    north = mu[99:49:-1]
    folded = 0.5 * (south + north)
    prof = folded[::-1]
    mean = float(np.nanmean(prof))
    x = np.linspace(0.01, 0.99, 50)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where((prof > 0) & (mean > 0), np.log10(prof / mean), np.nan)
    return x, y


def load_snap097_map_sample(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    p_dtm = sphinx.catalog_path(BRIGHT_LEAKER_SNAP)
    p_df = sphinx.CATALOG_DIR / f"ion_{BRIGHT_LEAKER_SNAP:03d}_dustfree.hdf5"
    with h5py.File(p_dtm, "r", rdcc_nbytes=256 * 1024 * 1024) as fd, h5py.File(p_df, "r", rdcc_nbytes=256 * 1024 * 1024) as ff:
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        mg_d = np.asarray(fd["massive_gid"], dtype=np.int64)
        mg_f = np.asarray(ff["massive_gid"], dtype=np.int64)
        common, idx_d, idx_f = np.intersect1d(mg_d, mg_f, return_indices=True)
        gid_all = np.asarray(fd["gid"], dtype=np.int64)
        main = np.searchsorted(gid_all, common)
        ok = (main < gid_all.size) & (gid_all[main] == common)
        common = common[ok]
        idx_d = idx_d[ok]
        idx_f = idx_f[ok]
        main = main[ok]
        mhalo = np.asarray(fd["M_200"][main], dtype=float) * mass_unit
        ndot = np.asarray(fd["Ndot_int"][main], dtype=float)
        fesc = sphinx.F_ESC_CLOUD * np.clip(np.asarray(fd["f_esc"][main], dtype=float), 0.0, 1.0)
        map_dtm = np.asarray(fd["map"][idx_d], dtype=np.float32) * sphinx.F_ESC_CLOUD
        map_df = np.asarray(ff["map"][idx_f], dtype=np.float32) * sphinx.F_ESC_CLOUD
        mu_dtm = np.asarray(fd["mu"][idx_d], dtype=np.float32) * sphinx.F_ESC_CLOUD

    bright = (
        np.isfinite(ndot)
        & (ndot >= float(data["ndot_threshold"]))
        & np.isfinite(mhalo)
        & (mhalo > 0)
        & np.isfinite(fesc)
    )
    return {
        "gid": common[bright],
        "log_mhalo": np.log10(mhalo[bright]),
        "log_ndot": np.log10(ndot[bright]),
        "fesc": fesc[bright],
        "map_dtm": map_dtm[bright],
        "map_df": map_df[bright],
        "mu_dtm": mu_dtm[bright],
    }


def select_channel_pairs(sample: dict[str, np.ndarray], data: dict[str, np.ndarray]) -> list[tuple[int, int]]:
    log_m = sample["log_mhalo"]
    log_n = sample["log_ndot"]
    fesc = sample["fesc"]
    high = fesc >= float(data["fesc_high_cut"])
    low = fesc <= float(data["fesc_low_cut"])
    valid = np.isfinite(log_m) & np.isfinite(log_n)
    m0 = np.floor(np.nanmin(log_m[valid]) / MATCH_BIN_WIDTH) * MATCH_BIN_WIDTH
    n0 = np.floor(np.nanmin(log_n[valid]) / MATCH_BIN_WIDTH) * MATCH_BIN_WIDTH
    combo = (
        np.floor((log_m - m0) / MATCH_BIN_WIDTH).astype(np.int64) * 10000
        + np.floor((log_n - n0) / MATCH_BIN_WIDTH).astype(np.int64)
    )
    candidates: list[tuple[float, int, int]] = []
    for key in np.unique(combo[valid & (high | low)]):
        hi = np.flatnonzero(valid & high & (combo == key))
        lo = np.flatnonzero(valid & low & (combo == key))
        if hi.size == 0 or lo.size == 0:
            continue
        hi_idx = int(hi[np.nanargmax(fesc[hi])])
        lo_idx = int(lo[np.nanargmin(fesc[lo])])
        score = min(log_n[hi_idx], log_n[lo_idx]) + 0.25 * min(log_m[hi_idx], log_m[lo_idx])
        candidates.append((float(score), hi_idx, lo_idx))
    candidates.sort(reverse=True)
    return [(hi, lo) for _score, hi, lo in candidates[:CHANNEL_N_PAIRS]]


def plot_matched_channel_confirmation(force: bool = False) -> Path:
    sphinx.setup_style()
    data = load_bright_leaker_cache(BRIGHT_LEAKER_SNAP, force=force)
    sample = load_snap097_map_sample(data)
    pairs = select_channel_pairs(sample, data)
    if not pairs:
        raise RuntimeError("No matched high/low map pairs found for channel confirmation")

    print("[channel pairs]", flush=True)
    for i, (hi, lo) in enumerate(pairs, start=1):
        for label, idx in (("high", hi), ("low", lo)):
            print(
                f"  pair={i} {label:4s} snap{BRIGHT_LEAKER_SNAP:03d} "
                f"gid={int(sample['gid'][idx])} logM={sample['log_mhalo'][idx]:.3f} "
                f"logNdot={sample['log_ndot'][idx]:.3f} fesc={sample['fesc'][idx]:.4f}",
                flush=True,
            )

    pix_lon, pix_lat = ring_pixel_centers(10)
    nrows = len(pairs)
    fig = plt.figure(figsize=(9.2, 2.05 * nrows + 0.45))
    gs = fig.add_gridspec(nrows, 6, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.18, 0.78], hspace=0.05, wspace=0.045)
    low_color = "#2b6cb0"
    high_color = "#d9483b"
    fesc_norm = Normalize(vmin=0.0, vmax=0.18)
    supp_norm = Normalize(vmin=0.0, vmax=1.0)

    for row, (hi, lo) in enumerate(pairs):
        row_items = [
            ("high", hi, "map"),
            ("low", lo, "map"),
            ("high", hi, "supp"),
            ("low", lo, "supp"),
        ]
        for col, (label, idx, mode) in enumerate(row_items):
            ax = fig.add_subplot(gs[row, col], projection="mollweide")
            if mode == "map":
                values = sample["map_dtm"][idx]
                cmap = "magma"
                norm = fesc_norm
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    values = 1.0 - np.divide(
                        sample["map_dtm"][idx],
                        sample["map_df"][idx],
                        out=np.full_like(sample["map_dtm"][idx], np.nan),
                        where=sample["map_df"][idx] > 0,
                    )
                values = np.clip(values, 0.0, 1.0)
                cmap = "viridis"
                norm = supp_norm
            ax.scatter(pix_lon, pix_lat, c=values, s=4.6, marker="s", cmap=cmap, norm=norm, linewidths=0, rasterized=True)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.grid(False)
            if row == 0:
                titles = ["high DTM", "low DTM", "high dust", "low dust"]
                ax.set_title(titles[col], fontsize=7.8, pad=2)
            if col == 0:
                ax.text(0.04, 0.50, f"pair {row + 1}", transform=ax.transAxes, ha="left", va="center", fontsize=7.2)

        axp = fig.add_subplot(gs[row, 4])
        for label, idx, color in (("high", hi, high_color), ("low", lo, low_color)):
            x, y = fold_mu_profile(sample["mu_dtm"][idx])
            axp.plot(x, y, color=color, lw=1.35, label=label)
        axp.axhline(0.0, color="0.55", lw=0.65, ls=":")
        axp.set_xlim(0.0, 1.0)
        axp.set_ylim(-0.45, 0.45)
        axp.tick_params(which="both", direction="in", top=True, right=True)
        if row == 0:
            axp.set_title(r"folded $\mu$ profile", fontsize=7.8, pad=2)
            axp.legend(frameon=False, loc="upper left", fontsize=6.1)
        if row < nrows - 1:
            axp.set_xticklabels([])
        else:
            axp.set_xlabel(r"$|\cos\theta|$", labelpad=1)
        axp.set_ylabel(r"$\log_{10}$ ratio", labelpad=0, fontsize=7.0)

        axm = fig.add_subplot(gs[row, 5])
        metrics = ("A50", "G", "T10")
        xloc = np.arange(len(metrics), dtype=float)
        for label, idx, color, dx in (("high", hi, high_color, -0.08), ("low", lo, low_color, 0.08)):
            vals = [
                map_half_flux_area(sample["map_dtm"][idx]),
                map_gini(sample["map_dtm"][idx]),
                map_top_fraction(sample["map_dtm"][idx]),
            ]
            axm.plot(xloc + dx, vals, "o", ms=3.2, color=color, label=label if row == 0 else None)
        axm.set_ylim(0.0, 1.0)
        axm.set_xticks(xloc)
        axm.set_xticklabels(metrics, rotation=0)
        axm.tick_params(which="both", direction="in", top=True, right=True)
        if row == 0:
            axm.set_title("metrics", fontsize=7.8, pad=2)
        if row < nrows - 1:
            axm.set_xticklabels([])
        if row == 0:
            axm.legend(frameon=False, loc="upper left", fontsize=5.8, handletextpad=0.2)

    cax1 = fig.add_axes([0.125, 0.955, 0.255, 0.012])
    cb1 = fig.colorbar(ScalarMappable(norm=fesc_norm, cmap="magma"), cax=cax1, orientation="horizontal")
    cb1.set_label(r"$f_{\rm esc}$", labelpad=1)
    cb1.ax.tick_params(labelsize=6.2, pad=1)
    cax2 = fig.add_axes([0.445, 0.955, 0.215, 0.012])
    cb2 = fig.colorbar(ScalarMappable(norm=supp_norm, cmap="viridis"), cax=cax2, orientation="horizontal")
    cb2.set_label(r"$1-f_{\rm DTM}/f_{\rm dustfree}$", labelpad=1)
    cb2.ax.tick_params(labelsize=6.2, pad=1)
    fig.subplots_adjust(left=0.025, right=0.995, bottom=0.070, top=0.925)
    return save_figure(fig, "fig07c_matched_channel_confirmation")


def plot_all(force_phase: bool = False) -> list[Path]:
    stats = sphinx.load_stats(force=False)
    outputs = [
        plot_binned_fesc_relations(stats),
        plot_budget_property_brackets(stats),
        plot_escaped_intrinsic_pdf_ratio(stats),
        plot_escape_selection_phase_space(stats, force=force_phase),
        plot_phase_space_maps(stats, force=force_phase),
        plot_cumulative_mhalo_contribution(stats),
        plot_property_distributions_by_fesc(stats),
        plot_bright_producer_leaker_phase_space(force=force_phase),
        plot_bright_producer_gate_probability(force=force_phase),
        plot_matched_high_low_leaker_controls(force=force_phase),
        plot_matched_channel_confirmation(force=force_phase),
    ]
    return outputs


def main() -> None:
    plot_all(force_phase=False)


if __name__ == "__main__":
    main()
