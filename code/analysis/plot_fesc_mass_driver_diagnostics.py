#!/usr/bin/env python3
"""
Full-catalog fesc-mass diagnostics and fesc-Mstar driver maps.

Figure 9 compares fesc estimators versus Mstar/Mvir by subtracting the
intrinsic-LyC-weighted mean in each mass bin.  This highlights how number
means, number medians, and LyC-weighted medians differ from the quantity that
sets the photon budget.

Figure 10 summarizes the residual driver maps as redshift sequences.  For each
driver, curves show the direct physical quantity for high-escape halos as a
function of Mstar, with 16th-84th percentile scatter bands.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import zipfile

import h5py
try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
# Variant lives in the cache name so dtm- and dustfree-era reductions can
# never silently overwrite or impersonate each other.
TREND_CACHE = CACHE_DIR / "fesc_mass_ridges_low_escape_v4_dustfree_all15.npz"
DRIVER_CACHE = CACHE_DIR / "fesc_mstar_driver_evolution_v2_all15.npz"
YEH_DRIVER_CACHE = CACHE_DIR / "fesc_mstar_yeh_driver_evolution_v1_all15.npz"
YEH_DRIVER_SNAP_CACHE_DIR = CACHE_DIR / "fesc_mstar_yeh_driver_snap_v1"
YEH_CLUMP_SNAP_CACHE_DIR = CACHE_DIR / "fesc_mstar_yeh_clump_snap_v2"
YEH_CLUMP_CHUNK_CACHE_DIR = CACHE_DIR / "fesc_mstar_yeh_clump_chunk_v2"

# 2026-08-19: 102/106 ADDED. They were held out while their catalogs were
# being rebuilt. Both are now promoted in catalogs_newgc (25.83M/27.26M rows)
# and clear both checks: _diag_vintage_crossing.py gives 0.00% of Ndot_int>0
# rows on star-free groups and a bit-identical M_200 against the group
# catalogue, and _diag_gid_gaps.py puts their largest contiguous gid gap at
# 180k/206k, on the same smooth trend as 97 (131k) and 111 (236k), not the
# 15.6M/7.5M an older note claimed. Their 1e8-1e9 Msun share is 8.5%/7.8%,
# likewise on trend between 97 (9.0%) and 111 (6.9%).
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
TREND_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
DRIVER_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
CHUNK_SIZE = 850_000
YEH_CHUNK_SIZE = CHUNK_SIZE
FOF_SCAN_STEP = 1_000_000
GROUP_SCAN_STEP = 1_000_000
CLUMP_GROUP_CHUNK_SIZE = 10_000
MAX_GAS_BLOCK_CELLS = 200_000
CLUMP_PROGRESS_STEP = 50_000
KPC_CM = 3.085678e21
MSUN_G = 1.98847e33
M_PROTON_G = 1.67262192369e-24
F_ESC_CLOUD = 0.18
MIN_DRIVER_CELL_COUNT = 25.0
MIN_DRIVER_FESC_COUNT = 250.0

FESC_EDGES = np.linspace(0.0, F_ESC_CLOUD, 91)
FESC_CENTERS = 0.5 * (FESC_EDGES[:-1] + FESC_EDGES[1:])
MSTAR_TREND_EDGES = 10.0 ** np.arange(5.5, 11.35, 0.15)
MVIR_TREND_EDGES = 10.0 ** np.arange(8.0, 13.35, 0.15)
# SFR added so the estimator appendix covers the same variable set as the
# main-text binned relations (fig06c: M_200, M_star, SFR)
SFR_TREND_EDGES = 10.0 ** np.arange(-3.5, 2.65, 0.15)
MSTAR_MAP_EDGES = 10.0 ** np.arange(5.8, 11.25, 0.15)
FESC_MAP_EDGES = np.linspace(0.0, 1.0, 41)
MSTAR_MAP_CENTERS = 10.0 ** (0.5 * (np.log10(MSTAR_MAP_EDGES[:-1]) + np.log10(MSTAR_MAP_EDGES[1:])))
FESC_MAP_CENTERS = 0.5 * (FESC_MAP_EDGES[:-1] + FESC_MAP_EDGES[1:])
MSTAR_EVOLUTION_EDGES = 10.0 ** np.arange(6.0, 11.1, 1.0)
MSTAR_EVOLUTION_CENTERS = 10.0 ** (
    0.5 * (np.log10(MSTAR_EVOLUTION_EDGES[:-1]) + np.log10(MSTAR_EVOLUTION_EDGES[1:]))
)

COLORS = {
    24: "#6a3d9a",
    36: "#3182bd",
    48: "#00a1a7",
    57: "#2f9e44",
    74: "#84af25",
    80: "#d89c27",
    92: "#cf4c2a",
    97: "#c44c24",
    121: "#111111",
}
MIN_TREND_COUNT = 200
RIDGE_MASS_BIN_COARSEN = 3
RIDGE_FESC_BIN_COARSEN = 5


@dataclass(frozen=True)
class TrendProp:
    key: str
    label: str
    edges: np.ndarray


TREND_PROPS = (
    TrendProp("mstar", r"$M_\star/M_\odot$", MSTAR_TREND_EDGES),
    TrendProp("mvir", r"$M_{\rm halo}/M_\odot$", MVIR_TREND_EDGES),
    TrendProp("sfr", r"${\rm SFR}_{200}\ [M_\odot\,{\rm yr^{-1}}]$", SFR_TREND_EDGES),
)


@dataclass(frozen=True)
class DriverQuantity:
    key: str
    title: str
    ylabel: str
    short_label: str


DRIVER_QUANTITIES = (
    DriverQuantity("mvir", r"$M_{\mathrm{vir}}$", r"$M_{\mathrm{vir}}/M_\odot$", r"$M_{\mathrm{vir}}$"),
    DriverQuantity(
        "fgas",
        r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$",
        r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$",
        r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$",
    ),
    DriverQuantity(
        "q0",
        r"$\dot N_{\mathrm{int}}$",
        r"$\dot N_{\mathrm{int}}\,(\mathrm{photons}\,\mathrm{s}^{-1})$",
        r"$\dot N_{\mathrm{int}}$",
    ),
    DriverQuantity("rvir", r"$R_{\mathrm{vir}}$", r"$R_{\mathrm{vir}}\,(\mathrm{pkpc})$", r"$R_{\mathrm{vir}}$"),
    DriverQuantity(
        "sfr",
        r"$\mathrm{SFR}_{200}$",
        r"$\mathrm{SFR}_{200}\,(M_\odot\,\mathrm{yr}^{-1})$",
        r"$\mathrm{SFR}_{200}$",
    ),
    DriverQuantity(
        "ssfr",
        r"$\mathrm{sSFR}_{200}$",
        r"$\mathrm{sSFR}_{200}\,(\mathrm{Gyr}^{-1})$",
        r"$\mathrm{sSFR}_{200}$",
    ),
    DriverQuantity(
        "labs_rvir",
        r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$",
        r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$",
        r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$",
    ),
    DriverQuantity(
        "tdust",
        r"$f_{\mathrm{esc}}/f_{\mathrm{esc}}^{\mathrm{dustfree}}$",
        r"$f_{\mathrm{esc}}/f_{\mathrm{esc}}^{\mathrm{dustfree}}$",
        r"$f_{\mathrm{esc}}/f_{\mathrm{esc}}^{\mathrm{dustfree}}$",
    ),
)

DRIVER_MAP_QUANTITIES = (
    DriverQuantity(
        "fgas",
        r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$",
        r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$",
        r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$",
    ),
    DriverQuantity(
        "labs_rvir",
        r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$",
        r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$",
        r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$",
    ),
    DriverQuantity(
        "tdust",
        r"$f_{\mathrm{esc}}/f_{\mathrm{esc}}^{\mathrm{dustfree}}$",
        r"$f_{\mathrm{esc}}/f_{\mathrm{esc}}^{\mathrm{dustfree}}$",
        r"$T_{\mathrm{dust}}$",
    ),
    DriverQuantity(
        "ssfr",
        r"$\mathrm{sSFR}_{200}$",
        r"$\mathrm{sSFR}_{200}\,(\mathrm{Gyr}^{-1})$",
        r"$\mathrm{sSFR}_{200}$",
    ),
)

YEH_DRIVER_QUANTITIES = (
    DriverQuantity(
        "sigma_gas_gal",
        r"$\Sigma_{\mathrm{gas,gal}}$",
        r"$\Sigma_{\mathrm{gas,gal}}\;(M_\odot\,\mathrm{kpc}^{-2})$",
        r"$\Sigma_{\mathrm{gas,gal}}$",
    ),
    DriverQuantity(
        "sigma_star_gal",
        r"$\Sigma_{\star,\mathrm{gal}}$",
        r"$\Sigma_{\star,\mathrm{gal}}\;(M_\odot\,\mathrm{kpc}^{-2})$",
        r"$\Sigma_{\star,\mathrm{gal}}$",
    ),
    DriverQuantity(
        "ndot",
        r"$\dot N_{\mathrm{int}}$",
        r"$\dot N_{\mathrm{int}}\;(\mathrm{photons}\,\mathrm{s}^{-1})$",
        r"$\dot N_{\mathrm{int}}$",
    ),
    DriverQuantity("rvir", r"$R_{\mathrm{vir}}$", r"$R_{\mathrm{vir}}\;(\mathrm{pkpc})$", r"$R_{\mathrm{vir}}$"),
    DriverQuantity(
        "ngas_mean",
        r"$\langle n_{\mathrm{gas}}\rangle_V$",
        r"$\langle n_{\mathrm{gas}}\rangle_V\;(\mathrm{cm}^{-3})$",
        r"$\langle n_{\mathrm{gas}}\rangle_V$",
    ),
    DriverQuantity(
        "clump",
        r"$C_{\mathrm{gas}}$",
        r"$C_{\mathrm{gas}}$",
        r"$C_{\mathrm{gas}}$",
    ),
    DriverQuantity("reff", r"$R_{\mathrm{eff}}$", r"$R_{\mathrm{eff}}\;(\mathrm{pkpc})$", r"$R_{\mathrm{eff}}$"),
    DriverQuantity(
        "zstar",
        r"$\langle Z_\star\rangle$",
        r"$\langle Z_\star\rangle$",
        r"$\langle Z_\star\rangle$",
    ),
)

YEH_EVOLUTION_QUANTITIES = tuple(q for q in YEH_DRIVER_QUANTITIES if q.key != "clump")

YEH_UNAVAILABLE_KEYS = {"clump"}

DRIVER_RATIO_AXES = {
    "mvir": ((0.48, 1.6), (0.5, 0.75, 1.0, 1.5)),
    "fgas": ((0.75, 2.2), (0.75, 1.0, 1.5, 2.0)),
    "q0": ((0.05, 110.0), (0.1, 1.0, 10.0, 100.0)),
    "rvir": ((0.72, 1.3), (0.75, 1.0, 1.25)),
    "sfr": ((0.5, 1.3), (0.5, 0.75, 1.0, 1.25)),
    "ssfr": ((0.5, 1.3), (0.5, 0.75, 1.0, 1.25)),
    "labs_rvir": ((0.06, 2.2), (0.1, 0.2, 0.5, 1.0, 2.0)),
    "tdust": ((0.25, 1.8), (0.25, 0.5, 1.0, 1.5)),
}

LOCAL_FESC_VALUES = (1.0, 0.7, 0.5, 0.3, 0.1)
LOCAL_FESC_COLORS = {
    1.0: "#1f77b4",
    0.7: "#ff7f0e",
    0.5: "#2ca02c",
    0.3: "#d62728",
    0.1: "#9467bd",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.4,
            "axes.labelsize": 8.9,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.85,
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


def catalog_path(snap: int, variant: str = "dtm") -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def fof_path(snap: int) -> Path:
    pipeline_dir = ROOT / "code" / "pipeline"
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from config import get_simpath

    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def gas_field_path(snap: int, field: str) -> Path:
    pipeline_dir = ROOT / "code" / "pipeline"
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from config import get_simpath

    return Path(get_simpath(snap)) / "PartType0" / f"{field}_{snap:03d}.hdf5"


def redshift_label(z: float) -> str:
    return rf"$z={z:.1f}$"


def redshift_colormap(snaps: list[int], stats: dict[str, np.ndarray]) -> tuple[mcolors.Colormap, mcolors.Normalize, dict[int, float], np.ndarray]:
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in snaps}
    ordered = sorted(snaps, key=lambda snap: z_by_snap[snap])
    z_values = np.asarray([z_by_snap[snap] for snap in ordered], dtype=float)
    if z_values.size == 1 or np.isclose(z_values[0], z_values[-1]):
        norm = mcolors.Normalize(z_values[0] - 0.5, z_values[0] + 0.5)
        cmap = mcolors.LinearSegmentedColormap.from_list("lyc_redshift", [COLORS.get(ordered[0], "0.2")])
    else:
        z_min = float(z_values[0])
        z_max = float(z_values[-1])
        stops = [((z_by_snap[snap] - z_min) / (z_max - z_min), COLORS.get(snap, "0.2")) for snap in ordered]
        cmap = mcolors.LinearSegmentedColormap.from_list("lyc_redshift", stops)
        norm = mcolors.Normalize(z_min, z_max)

    return cmap, norm, z_by_snap, z_values


def active_snaps(stats: dict[str, np.ndarray], wanted: tuple[int, ...]) -> list[int]:
    available = {int(s) for s in np.asarray(stats.get("snaps", []), dtype=int)}
    return [snap for snap in wanted if snap in available]


def weighted_quantiles_from_hist(y_centers: np.ndarray, hist: np.ndarray, min_count: float = 30.0) -> np.ndarray:
    out = np.full((hist.shape[0], 3), np.nan, dtype=np.float64)
    for i, row in enumerate(hist):
        n = float(np.sum(row))
        if n < min_count:
            continue
        cdf = np.cumsum(row) / n
        out[i] = np.interp([0.16, 0.50, 0.84], cdf, y_centers)
    return out


def fixed_width_bin_groups(n_bins: int, width: int) -> list[tuple[int, int]]:
    if width <= 1:
        return [(i, i + 1) for i in range(n_bins)]
    return [(i, min(i + width, n_bins)) for i in range(0, n_bins, width)]


def grouped_log_centers(edges: np.ndarray, groups: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray(
        [10.0 ** (0.5 * (np.log10(edges[start]) + np.log10(edges[stop]))) for start, stop in groups],
        dtype=float,
    )


def grouped_linear_centers(edges: np.ndarray, groups: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([0.5 * (edges[start] + edges[stop]) for start, stop in groups], dtype=float)


def sum_1d_groups(values: np.ndarray, groups: list[tuple[int, int]]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.asarray([np.nansum(values[start:stop]) for start, stop in groups], dtype=float)


def sum_2d_groups(
    values: np.ndarray,
    x_groups: list[tuple[int, int]],
    y_groups: list[tuple[int, int]],
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.zeros((len(x_groups), len(y_groups)), dtype=float)
    for i, (x0, x1) in enumerate(x_groups):
        for j, (y0, y1) in enumerate(y_groups):
            out[i, j] = np.nansum(values[x0:x1, y0:y1])
    return out


def build_trend_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(TREND_SNAPS, dtype=np.int32),
        "fesc_edges": FESC_EDGES,
        "fesc_centers": FESC_CENTERS,
    }
    for prop in TREND_PROPS:
        payload[f"{prop.key}_edges"] = prop.edges
        payload[f"{prop.key}_centers"] = 10.0 ** (
            0.5 * (np.log10(prop.edges[:-1]) + np.log10(prop.edges[1:]))
        )

    for snap in TREND_SNAPS:
        # dustfree since 2026-07-28; this builder was missed by the 07-25
        # variant migration and had been reducing the dtm catalogs.
        path = catalog_path(snap, "dustfree")
        print(f"[read trend] snap{snap:03d} {path}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as f:
            z = float(f.attrs["Redshift"])
            h = float(f.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(f["M_200"].shape[0])
            payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)

            for prop in TREND_PROPS:
                n_x = len(prop.edges) - 1
                payload[f"snap{snap:03d}_{prop.key}_fesc_hist"] = np.zeros((n_x, len(FESC_CENTERS)))
                payload[f"snap{snap:03d}_{prop.key}_fesc_ndot_hist"] = np.zeros((n_x, len(FESC_CENTERS)))
                payload[f"snap{snap:03d}_{prop.key}_count"] = np.zeros(n_x)
                payload[f"snap{snap:03d}_{prop.key}_high_count"] = np.zeros(n_x)
                payload[f"snap{snap:03d}_{prop.key}_sum_fesc"] = np.zeros(n_x)
                payload[f"snap{snap:03d}_{prop.key}_sum_ndot"] = np.zeros(n_x)
                payload[f"snap{snap:03d}_{prop.key}_sum_ndot_fesc"] = np.zeros(n_x)

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  trend snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                mstar = np.asarray(f["M_stars"][start:stop], dtype=np.float64) * mass_unit
                mvir = np.asarray(f["M_200"][start:stop], dtype=np.float64) * mass_unit
                sfr = np.asarray(f["SFR_200"][start:stop], dtype=np.float64)
                ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
                fesc = F_ESC_CLOUD * np.clip(np.asarray(f["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
                valid_base = np.isfinite(fesc) & np.isfinite(ndot) & (ndot > 0)
                values = {"mstar": mstar, "mvir": mvir, "sfr": sfr}

                for prop in TREND_PROPS:
                    x = values[prop.key]
                    ok = valid_base & np.isfinite(x) & (x > 0)
                    if not np.any(ok):
                        continue
                    payload[f"snap{snap:03d}_{prop.key}_fesc_hist"] += np.histogram2d(
                        x[ok], fesc[ok], bins=[prop.edges, FESC_EDGES]
                    )[0]
                    payload[f"snap{snap:03d}_{prop.key}_fesc_ndot_hist"] += np.histogram2d(
                        x[ok], fesc[ok], bins=[prop.edges, FESC_EDGES], weights=ndot[ok]
                    )[0]
                    payload[f"snap{snap:03d}_{prop.key}_count"] += np.histogram(x[ok], bins=prop.edges)[0]
                    payload[f"snap{snap:03d}_{prop.key}_high_count"] += np.histogram(
                        x[ok], bins=prop.edges, weights=(fesc[ok] > 0.1).astype(float)
                    )[0]
                    payload[f"snap{snap:03d}_{prop.key}_sum_fesc"] += np.histogram(
                        x[ok], bins=prop.edges, weights=fesc[ok]
                    )[0]
                    payload[f"snap{snap:03d}_{prop.key}_sum_ndot"] += np.histogram(
                        x[ok], bins=prop.edges, weights=ndot[ok]
                    )[0]
                    payload[f"snap{snap:03d}_{prop.key}_sum_ndot_fesc"] += np.histogram(
                        x[ok], bins=prop.edges, weights=ndot[ok] * fesc[ok]
                    )[0]

    np.savez_compressed(TREND_CACHE, **payload)
    print(f"[write] {TREND_CACHE}", flush=True)
    return payload


def load_trend_stats(force: bool = False) -> dict[str, np.ndarray]:
    # The legacy-cache promotion branch that used to live here was removed:
    # it rebranded a months-old reduction as the current cache, the same
    # silent-staleness failure documented for the fig06c legacy copy.
    if force or not TREND_CACHE.exists():
        return build_trend_cache()
    with np.load(TREND_CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    cached_snaps = {int(s) for s in np.asarray(payload.get("snaps", []), dtype=int)}
    if not set(TREND_SNAPS).issubset(cached_snaps):
        return build_trend_cache()
    required = [
        f"snap{snap:03d}_{prop.key}_fesc_ndot_hist"
        for snap in TREND_SNAPS
        for prop in TREND_PROPS
    ]
    if any(key not in payload for key in required):
        return build_trend_cache()
    return payload


def plot_fesc_mass_ridges(force: bool = False) -> Path:
    setup_style()
    stats = load_trend_stats(force=force)
    snaps = active_snaps(stats, TREND_SNAPS)
    z_cmap, z_norm, z_by_snap, z_ticks = redshift_colormap(snaps, stats)
    fesc_edges = np.asarray(stats.get("fesc_edges", FESC_EDGES), dtype=float)
    fesc_groups = fixed_width_bin_groups(len(fesc_edges) - 1, RIDGE_FESC_BIN_COARSEN)
    fesc_centers = grouped_linear_centers(fesc_edges, fesc_groups)

    # 2026-08-19: the column count was hardcoded to 2 while TREND_PROPS holds
    # three entries (mstar, mvir, sfr), so this raised IndexError on the third
    # column and, because main() calls this function first, took
    # plot_fesc_estimator_residuals (fig09b, a paper figure) down with it.
    # Deriving the grid from TREND_PROPS keeps the two from drifting apart
    # again.
    n_col = len(TREND_PROPS)
    fig, axes = plt.subplots(
        2,
        n_col,
        figsize=(3.43 * n_col, 4.65),
        sharex="col",
        gridspec_kw={"height_ratios": [2.0, 1.0], "hspace": 0.08, "wspace": 0.08},
    )

    for col, prop in enumerate(TREND_PROPS):
        x_edges = np.asarray(stats[f"{prop.key}_edges"], dtype=float)
        x_groups = fixed_width_bin_groups(len(x_edges) - 1, RIDGE_MASS_BIN_COARSEN)
        x_centers = grouped_log_centers(x_edges, x_groups)
        for snap in snaps:
            color = z_cmap(z_norm(z_by_snap[snap]))
            hist = sum_2d_groups(
                np.asarray(stats[f"snap{snap:03d}_{prop.key}_fesc_hist"], dtype=float),
                x_groups,
                fesc_groups,
            )
            count = sum_1d_groups(np.asarray(stats[f"snap{snap:03d}_{prop.key}_count"], dtype=float), x_groups)
            sum_fesc = sum_1d_groups(np.asarray(stats[f"snap{snap:03d}_{prop.key}_sum_fesc"], dtype=float), x_groups)
            sum_ndot = sum_1d_groups(np.asarray(stats[f"snap{snap:03d}_{prop.key}_sum_ndot"], dtype=float), x_groups)
            sum_ndot_fesc = sum_1d_groups(
                np.asarray(stats[f"snap{snap:03d}_{prop.key}_sum_ndot_fesc"], dtype=float),
                x_groups,
            )
            quant = weighted_quantiles_from_hist(fesc_centers, hist)
            number_mean = np.divide(sum_fesc, count, out=np.full_like(sum_fesc, np.nan), where=count > 0)
            ndot_mean = np.divide(
                sum_ndot_fesc,
                sum_ndot,
                out=np.full_like(sum_ndot_fesc, np.nan),
                where=sum_ndot > 0,
            )
            ok = (count >= MIN_TREND_COUNT) & np.isfinite(number_mean) & np.isfinite(quant[:, 0]) & np.isfinite(quant[:, 2])
            if not np.any(ok):
                continue

            scatter_amp = quant[:, 2] - quant[:, 0]

            axes[0, col].fill_between(x_centers[ok], quant[ok, 0], quant[ok, 2], color=color, alpha=0.075, lw=0.0)
            axes[0, col].plot(x_centers[ok], number_mean[ok], color=color, lw=1.28)
            ok_ndot = ok & np.isfinite(ndot_mean)
            axes[0, col].plot(x_centers[ok_ndot], ndot_mean[ok_ndot], color=color, lw=1.22, ls="--")
            axes[1, col].plot(x_centers[ok], scatter_amp[ok], color=color, lw=1.18)

        for row in range(axes.shape[0]):
            ax = axes[row, col]
            ax.set_xscale("log")
            ax.grid(True, which="major", color="0.86", lw=0.40)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            if row < axes.shape[0] - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(prop.label)
            if col > 0:
                ax.tick_params(labelleft=False)

    for col in range(n_col):
        for row in range(2):
            axes[row, col].set_ylim(0.0, F_ESC_CLOUD * 1.05)
            axes[row, col].yaxis.set_major_locator(mticker.FixedLocator([0.0, 0.05, 0.10, 0.15]))
            axes[row, col].yaxis.set_minor_locator(mticker.MultipleLocator(0.025))

    axes[0, 0].set_ylabel(r"Halo $f_{\rm esc}$")
    axes[1, 0].set_ylabel(r"$q_{84}-q_{16}$")

    statistic_handles = [
        Line2D([0], [0], color="0.1", lw=1.45, label=r"$\langle f_{\rm esc}\rangle_{N_{\rm gal}}$"),
        Line2D([0], [0], color="0.1", lw=1.35, ls="--", label=r"$\langle f_{\rm esc}\rangle_{\dot N_{\rm int}}$"),
        Patch(facecolor="0.6", edgecolor="none", alpha=0.22, label=r"16--84 percentile"),
    ]
    axes[0, 0].legend(handles=statistic_handles, loc="lower right", frameon=False, handlelength=2.1)

    cax = fig.add_axes([0.915, 0.125, 0.018, 0.790])
    sm = ScalarMappable(norm=z_norm, cmap=z_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=3)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels([f"{z:.1f}" for z in z_ticks])

    fig.subplots_adjust(left=0.10, right=0.885, bottom=0.105, top=0.955)
    out = OUT_DIR / "fig09_fesc_mass_ridges_low_escape.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_fesc_estimator_residuals(force: bool = False) -> Path:
    setup_style()
    stats = load_trend_stats(force=force)
    snaps = active_snaps(stats, TREND_SNAPS)
    z_cmap, z_norm, z_by_snap, z_ticks = redshift_colormap(snaps, stats)

    residuals_by_panel: dict[tuple[int, str], np.ndarray] = {}
    max_abs = 0.08
    for col, prop in enumerate(TREND_PROPS):
        for snap in snaps:
            prefix = f"snap{snap:03d}_{prop.key}"
            count = np.asarray(stats[f"{prefix}_count"], dtype=float)
            sum_fesc = np.asarray(stats[f"{prefix}_sum_fesc"], dtype=float)
            sum_ndot = np.asarray(stats[f"{prefix}_sum_ndot"], dtype=float)
            sum_ndot_fesc = np.asarray(stats[f"{prefix}_sum_ndot_fesc"], dtype=float)
            hist = np.asarray(stats[f"{prefix}_fesc_hist"], dtype=float)
            ndot_hist = np.asarray(stats[f"{prefix}_fesc_ndot_hist"], dtype=float)

            number_mean = np.divide(sum_fesc, count, out=np.full_like(sum_fesc, np.nan), where=count > 0)
            ndot_mean = np.divide(
                sum_ndot_fesc,
                sum_ndot,
                out=np.full_like(sum_ndot_fesc, np.nan),
                where=sum_ndot > 0,
            )
            number_median = weighted_quantiles_from_hist(FESC_CENTERS, hist, min_count=MIN_TREND_COUNT)[:, 1]
            ndot_median = weighted_quantiles_from_hist(FESC_CENTERS, ndot_hist, min_count=np.finfo(float).tiny)[:, 1]

            # The ndot-weighted median minus ndot-weighted mean row was dropped:
            # it is consistent with zero everywhere and carried no information.
            panel_residuals = (
                number_mean - ndot_mean,
                number_median - ndot_mean,
            )
            valid = (count >= MIN_TREND_COUNT) & (sum_ndot > 0) & np.isfinite(ndot_mean)
            for row, residual in enumerate(panel_residuals):
                residual = np.where(valid & np.isfinite(residual), residual, np.nan)
                residuals_by_panel[(row, prop.key, snap)] = residual
                if np.any(np.isfinite(residual)):
                    max_abs = max(max_abs, float(np.nanmax(np.abs(residual))))

    # The number-weighted-mean row was dropped from the plot: it tracks the
    # median to within the value printed below, so showing both rows doubled
    # the figure for a near-duplicate.  The agreement is measured here and
    # quoted in the caption rather than asserted.
    est_gap = 0.0
    for (row, key, snap), residual in residuals_by_panel.items():
        if row != 0:
            continue
        other = residuals_by_panel.get((1, key, snap))
        if other is None:
            continue
        both = np.isfinite(residual) & np.isfinite(other)
        if np.any(both):
            est_gap = max(est_gap, float(np.nanmax(np.abs(residual[both] - other[both]))))
    print(f"[estimator agreement] max |number-mean - median| residual gap = {est_gap:.4f}", flush=True)

    y_lim = float(np.ceil(max_abs / 0.02) * 0.02)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6.95, 2.35),
        sharey=True,
        gridspec_kw={"wspace": 0.0},
    )

    for col, prop in enumerate(TREND_PROPS):
        x_centers = np.asarray(stats[f"{prop.key}_centers"], dtype=float)
        ax = axes[col]
        for snap in snaps:
            residual = residuals_by_panel[(1, prop.key, snap)]
            ok = np.isfinite(residual)
            if np.count_nonzero(ok) < 2:
                continue
            ax.plot(x_centers[ok], residual[ok], color=z_cmap(z_norm(z_by_snap[snap])), lw=1.22)

        ax.axhline(0.0, color="0.28", lw=0.72, ls=":")
        ax.set_xscale("log")
        # zero panel gap means boundary tick labels of adjacent panels
        # overprint; keep labels a decade clear of each seam
        seam_safe = {
            "mstar": (1e6, 1e8, 1e10),
            "mvir": (1e9, 1e10, 1e11),
            "sfr": (1e-2, 1e0, 1e2),
        }
        ax.set_xticks(seam_safe[prop.key])
        ax.set_ylim(-y_lim, y_lim)
        ax.grid(True, which="major", color="0.86", lw=0.40)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(prop.label)
        if col == 0:
            ax.set_ylabel(r"$\mathrm{median}(f_{\rm esc})-\langle f_{\rm esc}\rangle_{\dot N_{\rm int}}$")
        else:
            ax.tick_params(labelleft=False)

    # lay out the panels first, then hang the colorbar flush on the last
    # panel's right edge -- a fixed add_axes x-position leaves a gap
    fig.subplots_adjust(left=0.145, right=0.885, bottom=0.185, top=0.955)
    pos = axes[-1].get_position()
    cax = fig.add_axes([pos.x1, pos.y0, 0.018, pos.height])
    sm = ScalarMappable(norm=z_norm, cmap=z_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Redshift", labelpad=3)
    # uniformly spaced ticks (Delta z = 2), the same set as lyc_plot_style
    zmin, zmax = float(z_norm.vmin), float(z_norm.vmax)
    int_ticks = [t for t in (5, 7, 9, 11, 13, 15) if zmin <= t <= zmax]
    cbar.set_ticks(int_ticks)
    cbar.set_ticklabels([str(t) for t in int_ticks])
    out = OUT_DIR / "fig09b_fesc_estimator_residuals.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def init_driver_accumulators(quantities: tuple[DriverQuantity, ...] = DRIVER_QUANTITIES) -> dict[str, np.ndarray]:
    shape = (len(MSTAR_MAP_EDGES) - 1, len(FESC_MAP_EDGES) - 1)
    payload = {
        "count2d": np.zeros(shape, dtype=np.float64),
        "mstar_edges": MSTAR_MAP_EDGES,
        "fesc_edges": FESC_MAP_EDGES,
        "mstar_centers": MSTAR_MAP_CENTERS,
        "fesc_centers": FESC_MAP_CENTERS,
    }
    for q in quantities:
        payload[f"{q.key}_sumlog2d"] = np.zeros(shape, dtype=np.float64)
        payload[f"{q.key}_count2d"] = np.zeros(shape, dtype=np.float64)
        payload[f"{q.key}_sumlog_x"] = np.zeros(len(MSTAR_MAP_EDGES) - 1, dtype=np.float64)
        payload[f"{q.key}_count_x"] = np.zeros(len(MSTAR_MAP_EDGES) - 1, dtype=np.float64)
    return payload


def accumulate_log_quantity(
    acc: dict[str, np.ndarray],
    key: str,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
) -> None:
    ok = np.isfinite(q) & (q > 0) & np.isfinite(x) & np.isfinite(y)
    if not np.any(ok):
        return
    logq = np.log10(q[ok])
    acc[f"{key}_sumlog2d"] += np.histogram2d(x[ok], y[ok], bins=[MSTAR_MAP_EDGES, FESC_MAP_EDGES], weights=logq)[0]
    acc[f"{key}_count2d"] += np.histogram2d(x[ok], y[ok], bins=[MSTAR_MAP_EDGES, FESC_MAP_EDGES])[0]
    acc[f"{key}_sumlog_x"] += np.histogram(x[ok], bins=MSTAR_MAP_EDGES, weights=logq)[0]
    acc[f"{key}_count_x"] += np.histogram(x[ok], bins=MSTAR_MAP_EDGES)[0]


def accumulate_log_quantity_from_bins(
    acc: dict[str, np.ndarray],
    key: str,
    x_bin: np.ndarray,
    flat_bin: np.ndarray,
    q: np.ndarray,
) -> None:
    ok = np.isfinite(q) & (q > 0)
    if not np.any(ok):
        return
    nx = len(MSTAR_MAP_EDGES) - 1
    ny = len(FESC_MAP_EDGES) - 1
    logq = np.log10(q[ok])
    acc[f"{key}_sumlog2d"] += np.bincount(
        flat_bin[ok],
        weights=logq,
        minlength=nx * ny,
    ).reshape(nx, ny)
    acc[f"{key}_count2d"] += np.bincount(flat_bin[ok], minlength=nx * ny).reshape(nx, ny)
    acc[f"{key}_sumlog_x"] += np.bincount(x_bin[ok], weights=logq, minlength=nx)
    acc[f"{key}_count_x"] += np.bincount(x_bin[ok], minlength=nx)


def build_driver_snap_accumulators(snap: int) -> dict[str, np.ndarray]:
    dtm_path = catalog_path(snap, "dtm")
    dustfree_path = catalog_path(snap, "dustfree")
    if not dustfree_path.exists():
        raise FileNotFoundError(f"Dustfree catalog is required for dust transmission: {dustfree_path}")

    acc = init_driver_accumulators()
    print(f"[read driver] snap{snap:03d} {dtm_path}", flush=True)
    with h5py.File(dtm_path, "r", rdcc_nbytes=192 * 1024 * 1024) as fd, h5py.File(
        dustfree_path, "r", rdcc_nbytes=192 * 1024 * 1024
    ) as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = min(int(fd["M_200"].shape[0]), int(ff["M_200"].shape[0]))
        acc["z"] = np.asarray(z, dtype=np.float64)

        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % (CHUNK_SIZE * 8) == 0:
                print(f"  driver snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            mvir = np.asarray(fd["M_200"][start:stop], dtype=np.float64) * mass_unit
            mstar = np.asarray(fd["M_stars"][start:stop], dtype=np.float64) * mass_unit
            mgas = np.asarray(fd["M_gas"][start:stop], dtype=np.float64) * mass_unit
            sfr = np.asarray(fd["SFR_200"][start:stop], dtype=np.float64)
            ndot = np.asarray(fd["Ndot_int"][start:stop], dtype=np.float64)
            fesc = np.clip(np.asarray(fd["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
            fesc_df = np.clip(np.asarray(ff["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
            labs = np.asarray(ff["l_abs"][start:stop], dtype=np.float64)
            r200 = np.asarray(fd["R_200"][start:stop], dtype=np.float64)
            rvir_pkpc = r200 / h / (1.0 + z)
            rvir_cm = rvir_pkpc * KPC_CM

            base = (
                np.isfinite(mstar)
                & (mstar >= MSTAR_MAP_EDGES[0])
                & (mstar < MSTAR_MAP_EDGES[-1])
                & np.isfinite(fesc)
                & (fesc >= FESC_MAP_EDGES[0])
                & (fesc <= FESC_MAP_EDGES[-1])
                & np.isfinite(ndot)
                & (ndot > 0)
            )
            if not np.any(base):
                continue

            x = mstar[base]
            y = fesc[base]
            acc["count2d"] += np.histogram2d(x, y, bins=[MSTAR_MAP_EDGES, FESC_MAP_EDGES])[0]

            quantities = {
                "mvir": mvir[base],
                "fgas": np.divide(mgas[base], mvir[base], out=np.full_like(mgas[base], np.nan), where=mvir[base] > 0),
                "q0": ndot[base],
                "rvir": rvir_pkpc[base],
                "sfr": sfr[base],
                "ssfr": np.divide(sfr[base], mstar[base], out=np.full_like(sfr[base], np.nan), where=mstar[base] > 0) * 1.0e9,
                "labs_rvir": np.divide(labs[base], rvir_cm[base], out=np.full_like(labs[base], np.nan), where=rvir_cm[base] > 0),
                "tdust": np.divide(fesc[base], fesc_df[base], out=np.full_like(fesc[base], np.nan), where=fesc_df[base] > 0),
            }
            for key, values in quantities.items():
                accumulate_log_quantity(acc, key, x, y, values)

    return acc


def read_subhalo_driver_values(
    fof_handle: h5py.File,
    subhalo_id: np.ndarray,
    z: float,
    h: float,
    mass_unit: float,
) -> dict[str, np.ndarray]:
    n = len(subhalo_id)
    values = {
        "sigma_gas_gal": np.full(n, np.nan, dtype=np.float64),
        "sigma_star_gal": np.full(n, np.nan, dtype=np.float64),
        "reff": np.full(n, np.nan, dtype=np.float64),
        "zstar": np.full(n, np.nan, dtype=np.float64),
    }
    if "Subhalo" not in fof_handle:
        return values

    sub = fof_handle["Subhalo"]
    required = ("SubhaloMassInRadType", "SubhaloHalfmassRadType", "SubhaloStarMetallicityHalfRad")
    if any(name not in sub for name in required):
        return values

    n_sub = int(sub["SubhaloMassInRadType"].shape[0])
    valid = (subhalo_id >= 0) & (subhalo_id < n_sub)
    if not np.any(valid):
        return values

    sid = np.asarray(subhalo_id[valid], dtype=np.int64)
    valid_idx = np.flatnonzero(valid)

    ordered = sid.size == 1 or np.all(sid[1:] >= sid[:-1])
    if ordered:
        read_sid = sid
        unsort = None
    else:
        order = np.argsort(sid)
        read_sid = sid[order]
        unsort = np.empty_like(order)
        unsort[order] = np.arange(order.size)

    def read_by_sorted_ids(dataset: h5py.Dataset, ids: np.ndarray, col: int | list[int] | None = None) -> np.ndarray:
        if ids.size == 0:
            return np.empty(0, dtype=np.float64)
        sample = dataset[0] if col is None else dataset[0, col] if dataset.ndim > 1 else dataset[0]
        sample_arr = np.asarray(sample)
        out_shape = (ids.size,) + sample_arr.shape
        out = np.empty(out_shape, dtype=np.float64)
        breaks = np.flatnonzero(np.diff(ids) > 500) + 1
        starts = np.r_[0, breaks]
        ends = np.r_[breaks, ids.size]
        for lo_i, hi_i in zip(starts, ends):
            seg = ids[lo_i:hi_i]
            lo = int(seg[0])
            hi = int(seg[-1]) + 1
            if col is None:
                block = np.asarray(dataset[lo:hi], dtype=np.float64)
            elif dataset.ndim > 1:
                block = np.asarray(dataset[lo:hi, col], dtype=np.float64)
            else:
                block = np.asarray(dataset[lo:hi], dtype=np.float64)
            out[lo_i:hi_i] = block[seg - lo]
        return out

    mass_cols = read_by_sorted_ids(sub["SubhaloMassInRadType"], read_sid, [0, 4])
    reff = read_by_sorted_ids(sub["SubhaloHalfmassRadType"], read_sid, 4) / h / (1.0 + z)
    zstar = read_by_sorted_ids(sub["SubhaloStarMetallicityHalfRad"], read_sid)
    if unsort is not None:
        mass_cols = mass_cols[unsort]
        reff = reff[unsort]
        zstar = zstar[unsort]

    mgas_gal = mass_cols[:, 0] * mass_unit
    mstar_gal = mass_cols[:, 1] * mass_unit
    values["sigma_gas_gal"][valid_idx] = np.divide(
        mgas_gal,
        np.pi * reff**2,
        out=np.full_like(mgas_gal, np.nan),
        where=reff > 0.0,
    )
    values["sigma_star_gal"][valid_idx] = np.divide(
        mstar_gal,
        np.pi * reff**2,
        out=np.full_like(mstar_gal, np.nan),
        where=reff > 0.0,
    )
    values["reff"][valid_idx] = reff
    values["zstar"][valid_idx] = zstar
    return values


def build_yeh_driver_snap_accumulators(snap: int) -> dict[str, np.ndarray]:
    dtm_path = catalog_path(snap, "dtm")
    fpath = fof_path(snap)
    if not fpath.exists():
        raise FileNotFoundError(f"FOF/subhalo catalog is required for Yeh-style driver quantities: {fpath}")

    acc = init_driver_accumulators(YEH_DRIVER_QUANTITIES)
    print(f"[read Yeh driver] snap{snap:03d} {dtm_path}", flush=True)
    print(f"  [read FOF] {fpath}", flush=True)
    with h5py.File(dtm_path, "r", rdcc_nbytes=192 * 1024 * 1024) as fd, h5py.File(
        fpath, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as fof_handle:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = int(fd["M_200"].shape[0])
        acc["z"] = np.asarray(z, dtype=np.float64)

        nx = len(MSTAR_MAP_EDGES) - 1
        ny = len(FESC_MAP_EDGES) - 1
        subhalo_id_all = np.asarray(fd["subhalo_id"][:], dtype=np.int64)
        valid_sid = subhalo_id_all >= 0
        valid_idx = np.flatnonzero(valid_sid)
        sid = subhalo_id_all[valid_sid]
        if sid.size == 0:
            return acc
        if not np.all(sid[1:] > sid[:-1]):
            raise RuntimeError(f"snap{snap:03d} subhalo_id is not strictly increasing; exact FOF scan expects sorted ids")

        sub = fof_handle["Subhalo"]
        n_sub = int(sub["SubhaloMassInRadType"].shape[0])
        sid_first = int(sid[0])
        sid_last = min(int(sid[-1]), n_sub - 1)
        scan_start = (sid_first // FOF_SCAN_STEP) * FOF_SCAN_STEP
        processed = 0

        for fof_start in range(scan_start, sid_last + 1, FOF_SCAN_STEP):
            fof_stop = min(fof_start + FOF_SCAN_STEP, n_sub, sid_last + 1)
            sel0 = int(np.searchsorted(sid, fof_start, side="left"))
            sel1 = int(np.searchsorted(sid, fof_stop, side="left"))
            if sel1 <= sel0:
                continue

            if processed and processed % (YEH_CHUNK_SIZE * 4) < (sel1 - sel0):
                print(f"  Yeh driver snap{snap:03d}: {processed:,}/{sid.size:,}", flush=True)
            processed += sel1 - sel0

            halo_idx = valid_idx[sel0:sel1]
            cat_lo = int(halo_idx[0])
            cat_hi = int(halo_idx[-1]) + 1
            cat_pos = halo_idx - cat_lo
            local_sub = sid[sel0:sel1] - fof_start

            mstar = np.asarray(fd["M_stars"][cat_lo:cat_hi], dtype=np.float64)[cat_pos] * mass_unit
            mgas = np.asarray(fd["M_gas"][cat_lo:cat_hi], dtype=np.float64)[cat_pos] * mass_unit
            ndot = np.asarray(fd["Ndot_int"][cat_lo:cat_hi], dtype=np.float64)[cat_pos]
            fesc = np.clip(np.asarray(fd["f_esc"][cat_lo:cat_hi], dtype=np.float64)[cat_pos], 0.0, 1.0)
            r200 = np.asarray(fd["R_200"][cat_lo:cat_hi], dtype=np.float64)[cat_pos]
            mass_in_rad = np.asarray(sub["SubhaloMassInRadType"][fof_start:fof_stop], dtype=np.float64)
            halfmass_rad = np.asarray(sub["SubhaloHalfmassRadType"][fof_start:fof_stop], dtype=np.float64)
            mgas_gal = mass_in_rad[local_sub, 0] * mass_unit
            mstar_gal = mass_in_rad[local_sub, 4] * mass_unit
            reff = halfmass_rad[local_sub, 4] / h / (1.0 + z)
            zstar = np.asarray(sub["SubhaloStarMetallicityHalfRad"][fof_start:fof_stop], dtype=np.float64)[local_sub]
            rvir_pkpc = r200 / h / (1.0 + z)
            rvir_cm = rvir_pkpc * KPC_CM
            volume_cm3 = (4.0 / 3.0) * np.pi * rvir_cm**3
            ngas_mean = np.divide(
                mgas * MSUN_G,
                volume_cm3 * M_PROTON_G,
                out=np.full_like(mgas, np.nan),
                where=volume_cm3 > 0.0,
            )

            base = (
                np.isfinite(mstar)
                & (mstar >= MSTAR_MAP_EDGES[0])
                & (mstar < MSTAR_MAP_EDGES[-1])
                & np.isfinite(fesc)
                & (fesc >= FESC_MAP_EDGES[0])
                & (fesc <= FESC_MAP_EDGES[-1])
                & np.isfinite(ndot)
                & (ndot > 0)
            )
            if not np.any(base):
                continue

            x = mstar[base]
            y = fesc[base]
            x_bin = np.searchsorted(MSTAR_MAP_EDGES, x, side="right") - 1
            y_bin = np.searchsorted(FESC_MAP_EDGES, y, side="right") - 1
            x_bin = np.clip(x_bin, 0, nx - 1)
            y_bin = np.clip(y_bin, 0, ny - 1)
            flat_bin = x_bin * ny + y_bin
            acc["count2d"] += np.bincount(flat_bin, minlength=nx * ny).reshape(nx, ny)

            sigma_gas_gal = np.divide(
                mgas_gal,
                np.pi * reff**2,
                out=np.full_like(mgas_gal, np.nan),
                where=reff > 0.0,
            )
            sigma_star_gal = np.divide(
                mstar_gal,
                np.pi * reff**2,
                out=np.full_like(mstar_gal, np.nan),
                where=reff > 0.0,
            )
            quantities = {
                "sigma_gas_gal": sigma_gas_gal[base],
                "sigma_star_gal": sigma_star_gal[base],
                "ndot": ndot[base],
                "rvir": rvir_pkpc[base],
                "ngas_mean": ngas_mean[base],
                "clump": np.full(np.count_nonzero(base), np.nan, dtype=np.float64),
                "reff": reff[base],
                "zstar": zstar[base],
            }
            for key, q_values in quantities.items():
                accumulate_log_quantity_from_bins(acc, key, x_bin, flat_bin, q_values)

    return acc


def yeh_driver_snap_cache_path(snap: int) -> Path:
    return YEH_DRIVER_SNAP_CACHE_DIR / f"snap{snap:03d}.npz"


def load_or_build_yeh_driver_snap_accumulators(snap: int, force: bool = False) -> dict[str, np.ndarray]:
    YEH_DRIVER_SNAP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = yeh_driver_snap_cache_path(snap)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    acc = build_yeh_driver_snap_accumulators(snap)
    np.savez_compressed(path, **acc)
    print(f"[write] {path}", flush=True)
    return acc


CLUMP_ACC_SUFFIXES = ("sumlog2d", "count2d", "sumlog_x", "count_x")


def savez_compressed_atomic(path: Path, **payload: np.ndarray) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp_path.replace(path)


def clump_payload_from_acc(acc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {f"clump_{suffix}": acc[f"clump_{suffix}"] for suffix in CLUMP_ACC_SUFFIXES}


def add_clump_payload(acc: dict[str, np.ndarray], payload: dict[str, np.ndarray]) -> None:
    for suffix in CLUMP_ACC_SUFFIXES:
        acc[f"clump_{suffix}"] += payload[f"clump_{suffix}"]


def yeh_clump_chunk_cache_dir(snap: int) -> Path:
    return YEH_CLUMP_CHUNK_CACHE_DIR / f"snap{snap:03d}"


def yeh_clump_chunk_cache_path(snap: int, group_start: int, group_stop: int) -> Path:
    return yeh_clump_chunk_cache_dir(snap) / f"group{group_start:09d}_{group_stop:09d}.npz"


def build_yeh_clump_snap_accumulators(snap: int, force: bool = False) -> dict[str, np.ndarray]:
    dtm_path = catalog_path(snap, "dtm")
    fpath = fof_path(snap)
    mass_path = gas_field_path(snap, "Masses")
    density_path = gas_field_path(snap, "Density")
    if not mass_path.exists() or not density_path.exists():
        raise FileNotFoundError(f"Gas Masses/Density split fields are required for clumping: {mass_path}, {density_path}")

    acc = init_driver_accumulators(YEH_DRIVER_QUANTITIES)
    chunk_dir = yeh_clump_chunk_cache_dir(snap)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    print(f"[read Yeh clump] snap{snap:03d}", flush=True)
    with h5py.File(dtm_path, "r", rdcc_nbytes=192 * 1024 * 1024) as fd, h5py.File(
        fpath, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as fof_handle, h5py.File(mass_path, "r", rdcc_nbytes=256 * 1024 * 1024) as fm, h5py.File(
        density_path, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as frho:
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        nx = len(MSTAR_MAP_EDGES) - 1
        ny = len(FESC_MAP_EDGES) - 1

        gid_all = np.asarray(fd["gid"][:], dtype=np.int64)
        mstar_all = np.asarray(fd["M_stars"][:], dtype=np.float64) * mass_unit
        plot_base = np.isfinite(mstar_all) & (mstar_all >= MSTAR_MAP_EDGES[0]) & (mstar_all < MSTAR_MAP_EDGES[-1])
        del mstar_all
        fesc_all = np.asarray(fd["f_esc"][:], dtype=np.float64)
        plot_base &= np.isfinite(fesc_all) & (fesc_all >= FESC_MAP_EDGES[0]) & (fesc_all <= FESC_MAP_EDGES[-1])
        del fesc_all
        ndot_all = np.asarray(fd["Ndot_int"][:], dtype=np.float64)
        plot_base &= np.isfinite(ndot_all) & (ndot_all > 0.0)
        del ndot_all

        group = fof_handle["Group"]
        n_group = int(group["GroupLenType"].shape[0])
        valid_gid = plot_base & (gid_all >= 0) & (gid_all < n_group)
        del plot_base
        valid_idx = np.flatnonzero(valid_gid)
        gid = gid_all[valid_gid]
        if gid.size == 0:
            return acc
        if not np.all(gid[1:] > gid[:-1]):
            raise RuntimeError(f"snap{snap:03d} gid is not strictly increasing; exact gas-cell scan expects sorted ids")

        gas_mass_ds = fm["Masses"]
        gas_density_ds = frho["Density"]
        gid_first = int(gid[0])
        gid_last = int(gid[-1])
        scan_start = (gid_first // CLUMP_GROUP_CHUNK_SIZE) * CLUMP_GROUP_CHUNK_SIZE
        processed = 0
        next_report = CLUMP_PROGRESS_STEP

        def process_group_interval(group_start: int, group_stop: int, chunk_acc: dict[str, np.ndarray]) -> int:
            sel0 = int(np.searchsorted(gid, group_start, side="left"))
            sel1 = int(np.searchsorted(gid, group_stop, side="left"))
            if sel1 <= sel0:
                return 0

            group_offsets = np.asarray(group["GroupOffsetType"][group_start:group_stop], dtype=np.int64)
            group_lengths = np.asarray(group["GroupLenType"][group_start:group_stop], dtype=np.int64)
            local_group = gid[sel0:sel1] - group_start
            gas_offset = group_offsets[local_group, 0]
            gas_len = group_lengths[local_group, 0]
            has_gas = (gas_offset >= 0) & (gas_len > 0)

            if np.any(has_gas):
                gas_lo = int(np.min(gas_offset[has_gas]))
                gas_hi = int(np.max(gas_offset[has_gas] + gas_len[has_gas]))
                if gas_hi - gas_lo > MAX_GAS_BLOCK_CELLS and group_stop - group_start > 1:
                    mid = group_start + (group_stop - group_start) // 2
                    return process_group_interval(group_start, mid, chunk_acc) + process_group_interval(
                        mid,
                        group_stop,
                        chunk_acc,
                    )
            else:
                gas_lo = gas_hi = 0

            halo_idx = valid_idx[sel0:sel1]
            cat_lo = int(halo_idx[0])
            cat_hi = int(halo_idx[-1]) + 1
            cat_pos = halo_idx - cat_lo
            mstar = np.asarray(fd["M_stars"][cat_lo:cat_hi], dtype=np.float64)[cat_pos] * mass_unit
            ndot = np.asarray(fd["Ndot_int"][cat_lo:cat_hi], dtype=np.float64)[cat_pos]
            fesc = np.clip(np.asarray(fd["f_esc"][cat_lo:cat_hi], dtype=np.float64)[cat_pos], 0.0, 1.0)

            clump = np.full(sel1 - sel0, np.nan, dtype=np.float64)
            if np.any(has_gas):
                mass = np.asarray(gas_mass_ds[gas_lo:gas_hi], dtype=np.float64)
                rho = np.asarray(gas_density_ds[gas_lo:gas_hi], dtype=np.float64)
                vol = np.divide(mass, rho, out=np.zeros_like(mass), where=rho > 0.0)
                rho_mass = mass * rho
                c_mass = np.empty(mass.size + 1, dtype=np.float64)
                c_vol = np.empty_like(c_mass)
                c_rho_mass = np.empty_like(c_mass)
                c_mass[0] = 0.0
                c_vol[0] = 0.0
                c_rho_mass[0] = 0.0
                np.cumsum(mass, out=c_mass[1:])
                np.cumsum(vol, out=c_vol[1:])
                np.cumsum(rho_mass, out=c_rho_mass[1:])

                starts = gas_offset[has_gas] - gas_lo
                ends = starts + gas_len[has_gas]
                sum_mass = c_mass[ends] - c_mass[starts]
                sum_vol = c_vol[ends] - c_vol[starts]
                sum_rho_mass = c_rho_mass[ends] - c_rho_mass[starts]
                valid = (sum_mass > 0.0) & (sum_vol > 0.0) & np.isfinite(sum_rho_mass)
                clump_has = np.full(np.count_nonzero(has_gas), np.nan, dtype=np.float64)
                clump_has[valid] = np.divide(
                    sum_rho_mass[valid] * sum_vol[valid],
                    sum_mass[valid] ** 2,
                    out=np.full(np.count_nonzero(valid), np.nan, dtype=np.float64),
                    where=sum_mass[valid] > 0.0,
                )
                clump[has_gas] = clump_has

            base = (
                np.isfinite(mstar)
                & (mstar >= MSTAR_MAP_EDGES[0])
                & (mstar < MSTAR_MAP_EDGES[-1])
                & np.isfinite(fesc)
                & (fesc >= FESC_MAP_EDGES[0])
                & (fesc <= FESC_MAP_EDGES[-1])
                & np.isfinite(ndot)
                & (ndot > 0)
            )
            if np.any(base):
                x = mstar[base]
                y = fesc[base]
                x_bin = np.clip(np.searchsorted(MSTAR_MAP_EDGES, x, side="right") - 1, 0, nx - 1)
                y_bin = np.clip(np.searchsorted(FESC_MAP_EDGES, y, side="right") - 1, 0, ny - 1)
                flat_bin = x_bin * ny + y_bin
                accumulate_log_quantity_from_bins(chunk_acc, "clump", x_bin, flat_bin, clump[base])

            return sel1 - sel0

        for group_start in range(scan_start, gid_last + 1, CLUMP_GROUP_CHUNK_SIZE):
            group_stop = min(group_start + CLUMP_GROUP_CHUNK_SIZE, n_group, gid_last + 1)
            sel0 = int(np.searchsorted(gid, group_start, side="left"))
            sel1 = int(np.searchsorted(gid, group_stop, side="left"))
            if sel1 <= sel0:
                continue

            chunk_path = yeh_clump_chunk_cache_path(snap, group_start, group_stop)
            cached_payload: dict[str, np.ndarray] | None = None
            cached_processed = 0
            if chunk_path.exists() and not force:
                try:
                    with np.load(chunk_path, allow_pickle=False) as data:
                        cached_payload = {key: data[key] for key in clump_payload_from_acc(acc)}
                        cached_processed = int(np.asarray(data["n_selected"])) if "n_selected" in data.files else sel1 - sel0
                except (OSError, ValueError, zipfile.BadZipFile):
                    print(f"  [ignore corrupt] {chunk_path}", flush=True)
                    chunk_path.unlink(missing_ok=True)

            if cached_payload is not None:
                add_clump_payload(acc, cached_payload)
                chunk_processed = cached_processed
            else:
                chunk_acc = init_driver_accumulators(YEH_DRIVER_QUANTITIES)
                chunk_processed = process_group_interval(group_start, group_stop, chunk_acc)
                payload = clump_payload_from_acc(chunk_acc)
                savez_compressed_atomic(
                    chunk_path,
                    group_start=np.asarray(group_start, dtype=np.int64),
                    group_stop=np.asarray(group_stop, dtype=np.int64),
                    n_selected=np.asarray(chunk_processed, dtype=np.int64),
                    **payload,
                )
                add_clump_payload(acc, payload)
                print(
                    f"  [write] Yeh clump snap{snap:03d} groups {group_start:,}-{group_stop:,} "
                    f"({chunk_processed:,} halos)",
                    flush=True,
                )

            processed += chunk_processed
            if processed >= next_report:
                print(f"  Yeh clump snap{snap:03d}: {processed:,}/{gid.size:,}", flush=True)
                while next_report <= processed:
                    next_report += CLUMP_PROGRESS_STEP

    return acc


def yeh_clump_snap_cache_path(snap: int) -> Path:
    return YEH_CLUMP_SNAP_CACHE_DIR / f"snap{snap:03d}.npz"


def load_or_build_yeh_clump_snap_accumulators(snap: int, force: bool = False) -> dict[str, np.ndarray]:
    YEH_CLUMP_SNAP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = yeh_clump_snap_cache_path(snap)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    acc = build_yeh_clump_snap_accumulators(snap, force=force)
    clump_payload = clump_payload_from_acc(acc)
    savez_compressed_atomic(path, **clump_payload)
    print(f"[write] {path}", flush=True)
    return acc


def build_driver_cache(snaps: tuple[int, ...] = DRIVER_SNAPS) -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(snaps, dtype=np.int32),
        "mstar_edges": MSTAR_MAP_EDGES,
        "fesc_edges": FESC_MAP_EDGES,
        "mstar_centers": MSTAR_MAP_CENTERS,
        "fesc_centers": FESC_MAP_CENTERS,
    }
    shared_keys = {"mstar_edges", "fesc_edges", "mstar_centers", "fesc_centers"}
    for snap in snaps:
        acc = build_driver_snap_accumulators(snap)
        prefix = f"snap{snap:03d}"
        for key, value in acc.items():
            if key in shared_keys:
                continue
            payload[f"{prefix}_{key}"] = value

    np.savez_compressed(DRIVER_CACHE, **payload)
    print(f"[write] {DRIVER_CACHE}", flush=True)
    return payload


def build_yeh_driver_cache(snaps: tuple[int, ...] = DRIVER_SNAPS) -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(snaps, dtype=np.int32),
        "mstar_edges": MSTAR_MAP_EDGES,
        "fesc_edges": FESC_MAP_EDGES,
        "mstar_centers": MSTAR_MAP_CENTERS,
        "fesc_centers": FESC_MAP_CENTERS,
    }
    shared_keys = {"mstar_edges", "fesc_edges", "mstar_centers", "fesc_centers"}
    for snap in snaps:
        acc = load_or_build_yeh_driver_snap_accumulators(snap)
        prefix = f"snap{snap:03d}"
        for key, value in acc.items():
            if key in shared_keys:
                continue
            payload[f"{prefix}_{key}"] = value

    np.savez_compressed(YEH_DRIVER_CACHE, **payload)
    print(f"[write] {YEH_DRIVER_CACHE}", flush=True)
    return payload


def load_driver_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not DRIVER_CACHE.exists():
        return build_driver_cache()
    with np.load(DRIVER_CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    cached_snaps = {int(s) for s in np.asarray(payload.get("snaps", []), dtype=int)}
    if not set(DRIVER_SNAPS).issubset(cached_snaps):
        return build_driver_cache()
    required = [
        f"snap{snap:03d}_{quantity.key}_count2d"
        for snap in DRIVER_SNAPS
        for quantity in DRIVER_QUANTITIES
    ]
    required += [f"snap{snap:03d}_count2d" for snap in DRIVER_SNAPS]
    required += [f"snap{snap:03d}_z" for snap in DRIVER_SNAPS]
    if any(key not in payload for key in required):
        return build_driver_cache()
    return payload


def load_yeh_driver_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not YEH_DRIVER_CACHE.exists():
        return build_yeh_driver_cache()
    with np.load(YEH_DRIVER_CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    cached_snaps = {int(s) for s in np.asarray(payload.get("snaps", []), dtype=int)}
    if not set(DRIVER_SNAPS).issubset(cached_snaps):
        return build_yeh_driver_cache()
    required = [
        f"snap{snap:03d}_{quantity.key}_count2d"
        for snap in DRIVER_SNAPS
        for quantity in YEH_EVOLUTION_QUANTITIES
    ]
    required += [f"snap{snap:03d}_count2d" for snap in DRIVER_SNAPS]
    required += [f"snap{snap:03d}_z" for snap in DRIVER_SNAPS]
    if any(key not in payload for key in required):
        return build_yeh_driver_cache()
    return payload


def update_yeh_driver_cache_with_clumping(force: bool = False) -> dict[str, np.ndarray]:
    payload = load_yeh_driver_stats(force=False)
    needs_clump = force
    for snap in DRIVER_SNAPS:
        key = f"snap{snap:03d}_clump_count2d"
        if key not in payload or float(np.nansum(payload[key])) <= 0.0:
            needs_clump = True
            break
    if not needs_clump:
        return payload

    for snap in DRIVER_SNAPS:
        prefix = f"snap{snap:03d}"
        if not force and prefix + "_clump_count2d" in payload and float(np.nansum(payload[prefix + "_clump_count2d"])) > 0.0:
            continue
        acc = load_or_build_yeh_clump_snap_accumulators(snap, force=force)
        for suffix in ("sumlog2d", "count2d", "sumlog_x", "count_x"):
            payload[f"{prefix}_clump_{suffix}"] = acc[f"clump_{suffix}"]

    np.savez_compressed(YEH_DRIVER_CACHE, **payload)
    print(f"[write] {YEH_DRIVER_CACHE}", flush=True)
    return payload


def ratio_map(stats: dict[str, np.ndarray], prefix: str, key: str, min_count: float = MIN_DRIVER_CELL_COUNT) -> np.ndarray:
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    mean2d = np.divide(
        stats[f"{prefix}_{key}_sumlog2d"],
        count2d,
        out=np.full_like(count2d, np.nan, dtype=float),
        where=count2d >= min_count,
    )
    count_x = np.asarray(stats[f"{prefix}_{key}_count_x"], dtype=float)
    mean_x = np.divide(
        stats[f"{prefix}_{key}_sumlog_x"],
        count_x,
        out=np.full_like(count_x, np.nan, dtype=float),
        where=count_x > 0,
    )
    return 10.0 ** (mean2d - mean_x[:, None])


def relative_fesc_curve(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_fesc_count: float = MIN_DRIVER_FESC_COUNT,
    smooth_width: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    count_x = np.asarray(stats[f"{prefix}_{key}_count_x"], dtype=float)
    mean_x = np.divide(
        stats[f"{prefix}_{key}_sumlog_x"],
        count_x,
        out=np.full_like(count_x, np.nan, dtype=float),
        where=count_x > 0,
    )
    valid = (count2d >= min_cell_count) & np.isfinite(mean_x[:, None])
    residual_sum = np.asarray(stats[f"{prefix}_{key}_sumlog2d"], dtype=float) - count2d * mean_x[:, None]
    weights = np.where(valid, count2d, 0.0)
    residual_sum = np.where(valid, residual_sum, 0.0)
    total = np.sum(weights, axis=0)
    log_ratio = np.divide(
        np.sum(residual_sum, axis=0),
        total,
        out=np.full_like(total, np.nan, dtype=float),
        where=total >= min_fesc_count,
    )

    if smooth_width > 1:
        half = smooth_width // 2
        smooth = np.full_like(log_ratio, np.nan, dtype=float)
        for i in range(log_ratio.size):
            lo = max(0, i - half)
            hi = min(log_ratio.size, i + half + 1)
            ok = np.isfinite(log_ratio[lo:hi]) & (total[lo:hi] > 0.0)
            if np.any(ok):
                smooth[i] = np.average(log_ratio[lo:hi][ok], weights=total[lo:hi][ok])
        log_ratio = smooth

    ratio = 10.0 ** log_ratio
    ok_curve = np.isfinite(ratio) & (ratio > 0.0) & (total >= min_fesc_count)
    return FESC_MAP_CENTERS, np.where(ok_curve, ratio, np.nan), total


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if np.count_nonzero(ok) == 0:
        return np.full(len(quantiles), np.nan, dtype=float)

    values = np.asarray(values[ok], dtype=float)
    weights = np.asarray(weights[ok], dtype=float)
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cdf = np.cumsum(weights) - 0.5 * weights
    norm = np.sum(weights)
    if norm <= 0.0:
        return np.full(len(quantiles), np.nan, dtype=float)
    cdf /= norm
    return np.interp(quantiles, cdf, values, left=values[0], right=values[-1])


def smooth_log_curve(values: np.ndarray, weights: np.ndarray, width: int = 3) -> np.ndarray:
    if width <= 1:
        return values

    log_values = np.where(np.isfinite(values) & (values > 0.0), np.log10(values), np.nan)
    smoothed = np.full_like(log_values, np.nan, dtype=float)
    half = width // 2
    for i in range(log_values.size):
        lo = max(0, i - half)
        hi = min(log_values.size, i + half + 1)
        ok = np.isfinite(log_values[lo:hi]) & np.isfinite(weights[lo:hi]) & (weights[lo:hi] > 0.0)
        if np.any(ok):
            smoothed[i] = np.average(log_values[lo:hi][ok], weights=weights[lo:hi][ok])
    return 10.0 ** smoothed


def smooth_linear_curve(values: np.ndarray, weights: np.ndarray, width: int = 3) -> np.ndarray:
    if width <= 1:
        return values

    smoothed = np.full_like(values, np.nan, dtype=float)
    half = width // 2
    for i in range(values.size):
        lo = max(0, i - half)
        hi = min(values.size, i + half + 1)
        ok = np.isfinite(values[lo:hi]) & np.isfinite(weights[lo:hi]) & (weights[lo:hi] > 0.0)
        if np.any(ok):
            smoothed[i] = np.average(values[lo:hi][ok], weights=weights[lo:hi][ok])
    return smoothed


def relative_fesc_band(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_fesc_count: float = MIN_DRIVER_FESC_COUNT,
    smooth_width: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ratio = ratio_map(stats, prefix, key, min_count=min_cell_count)
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    log_ratio = np.where(np.isfinite(ratio) & (ratio > 0.0) & (count2d >= min_cell_count), np.log10(ratio), np.nan)

    lower = np.full(log_ratio.shape[1], np.nan, dtype=float)
    median = np.full_like(lower, np.nan)
    upper = np.full_like(lower, np.nan)
    total = np.zeros_like(lower)

    for j in range(log_ratio.shape[1]):
        ok = np.isfinite(log_ratio[:, j])
        total[j] = np.sum(count2d[ok, j])
        if np.count_nonzero(ok) < 3 or total[j] < min_fesc_count:
            continue
        q16, q50, q84 = weighted_quantile(log_ratio[ok, j], count2d[ok, j], (0.16, 0.50, 0.84))
        lower[j] = 10.0 ** q16
        median[j] = 10.0 ** q50
        upper[j] = 10.0 ** q84

    if smooth_width > 1:
        lower = smooth_log_curve(lower, total, smooth_width)
        median = smooth_log_curve(median, total, smooth_width)
        upper = smooth_log_curve(upper, total, smooth_width)

    ok_curve = np.isfinite(lower) & np.isfinite(median) & np.isfinite(upper) & (total >= min_fesc_count)
    return (
        FESC_MAP_CENTERS,
        np.where(ok_curve, lower, np.nan),
        np.where(ok_curve, median, np.nan),
        np.where(ok_curve, upper, np.nan),
        total,
    )


def driver_split_fesc_band(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    side: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_mstar_count: float = 600.0,
    min_fesc_bins: int = 3,
    smooth_width: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ratio = ratio_map(stats, prefix, key, min_count=min_cell_count)
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    fesc_centers = np.asarray(stats["fesc_centers"], dtype=float)
    log_ratio = np.where(np.isfinite(ratio) & (ratio > 0.0) & (count2d >= min_cell_count), np.log10(ratio), np.nan)

    lower = np.full(log_ratio.shape[0], np.nan, dtype=float)
    median = np.full_like(lower, np.nan)
    upper = np.full_like(lower, np.nan)
    selected_total = np.zeros_like(lower)

    for i in range(log_ratio.shape[0]):
        ok = np.isfinite(log_ratio[i])
        weights = count2d[i, ok]
        if np.count_nonzero(ok) < min_fesc_bins or np.sum(weights) < min_mstar_count:
            continue

        q33, q67 = weighted_quantile(log_ratio[i, ok], weights, (0.33, 0.67))
        if side == "high":
            chosen = ok & (log_ratio[i] >= q67)
        elif side == "low":
            chosen = ok & (log_ratio[i] <= q33)
        else:
            raise ValueError(f"Unknown driver split side: {side}")

        chosen_weights = count2d[i, chosen]
        selected_total[i] = np.sum(chosen_weights)
        if np.count_nonzero(chosen) == 0 or selected_total[i] <= 0.0:
            continue

        q16, q50, q84 = weighted_quantile(fesc_centers[chosen], chosen_weights, (0.16, 0.50, 0.84))
        lower[i] = q16
        median[i] = q50
        upper[i] = q84

    if smooth_width > 1:
        lower = smooth_linear_curve(lower, selected_total, smooth_width)
        median = smooth_linear_curve(median, selected_total, smooth_width)
        upper = smooth_linear_curve(upper, selected_total, smooth_width)

    ok_curve = np.isfinite(lower) & np.isfinite(median) & np.isfinite(upper) & (selected_total >= 0.25 * min_mstar_count)
    return (
        MSTAR_MAP_CENTERS,
        np.where(ok_curve, lower, np.nan),
        np.where(ok_curve, median, np.nan),
        np.where(ok_curve, upper, np.nan),
        selected_total,
    )


def all_halo_fesc_band(
    stats: dict[str, np.ndarray],
    prefix: str,
    min_mstar_count: float = 600.0,
    smooth_width: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count2d = np.asarray(stats[f"{prefix}_count2d"], dtype=float)
    fesc_centers = np.asarray(stats["fesc_centers"], dtype=float)
    lower = np.full(count2d.shape[0], np.nan, dtype=float)
    median = np.full_like(lower, np.nan)
    upper = np.full_like(lower, np.nan)
    total = np.sum(count2d, axis=1)

    for i, row in enumerate(count2d):
        if total[i] < min_mstar_count:
            continue
        lower[i], median[i], upper[i] = weighted_quantile(fesc_centers, row, (0.16, 0.50, 0.84))

    if smooth_width > 1:
        lower = smooth_linear_curve(lower, total, smooth_width)
        median = smooth_linear_curve(median, total, smooth_width)
        upper = smooth_linear_curve(upper, total, smooth_width)

    ok_curve = np.isfinite(lower) & np.isfinite(median) & np.isfinite(upper) & (total >= min_mstar_count)
    return (
        MSTAR_MAP_CENTERS,
        np.where(ok_curve, lower, np.nan),
        np.where(ok_curve, median, np.nan),
        np.where(ok_curve, upper, np.nan),
        total,
    )


def high_property_delta_fesc_band(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_mstar_count: float = 600.0,
    min_fesc_bins: int = 3,
    smooth_width: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, base_lo, base_med, base_hi, base_total = all_halo_fesc_band(
        stats,
        prefix,
        min_mstar_count=min_mstar_count,
        smooth_width=smooth_width,
    )
    _x, high_lo, high_med, high_hi, high_total = driver_split_fesc_band(
        stats,
        prefix,
        key,
        "high",
        min_cell_count=min_cell_count,
        min_mstar_count=min_mstar_count,
        min_fesc_bins=min_fesc_bins,
        smooth_width=smooth_width,
    )
    ok = (
        np.isfinite(base_med)
        & np.isfinite(high_med)
        & np.isfinite(high_lo)
        & np.isfinite(high_hi)
        & (base_total >= min_mstar_count)
        & (high_total >= 0.25 * min_mstar_count)
    )
    return (
        x,
        np.where(ok, high_lo - base_med, np.nan),
        np.where(ok, high_med - base_med, np.nan),
        np.where(ok, high_hi - base_med, np.nan),
        high_total,
    )


def high_escape_driver_band(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_mstar_count: float = 600.0,
    smooth_width: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ratio = ratio_map(stats, prefix, key, min_count=min_cell_count)
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    fesc_centers = np.asarray(stats["fesc_centers"], dtype=float)
    log_ratio = np.where(np.isfinite(ratio) & (ratio > 0.0) & (count2d >= min_cell_count), np.log10(ratio), np.nan)

    lower = np.full(log_ratio.shape[0], np.nan, dtype=float)
    median = np.full_like(lower, np.nan)
    upper = np.full_like(lower, np.nan)
    selected_total = np.zeros_like(lower)

    for i in range(log_ratio.shape[0]):
        ok = np.isfinite(log_ratio[i])
        weights = count2d[i, ok]
        if np.count_nonzero(ok) < 3 or np.sum(weights) < min_mstar_count:
            continue

        fesc_cut = weighted_quantile(fesc_centers[ok], weights, (0.67,))[0]
        chosen = ok & (fesc_centers >= fesc_cut)
        chosen_weights = count2d[i, chosen]
        selected_total[i] = np.sum(chosen_weights)
        if np.count_nonzero(chosen) == 0 or selected_total[i] <= 0.0:
            continue

        q16, q50, q84 = weighted_quantile(log_ratio[i, chosen], chosen_weights, (0.16, 0.50, 0.84))
        lower[i] = 10.0 ** q16
        median[i] = 10.0 ** q50
        upper[i] = 10.0 ** q84

    if smooth_width > 1:
        lower = smooth_log_curve(lower, selected_total, smooth_width)
        median = smooth_log_curve(median, selected_total, smooth_width)
        upper = smooth_log_curve(upper, selected_total, smooth_width)

    ok_curve = np.isfinite(lower) & np.isfinite(median) & np.isfinite(upper) & (selected_total >= 0.25 * min_mstar_count)
    return (
        MSTAR_MAP_CENTERS,
        np.where(ok_curve, lower, np.nan),
        np.where(ok_curve, median, np.nan),
        np.where(ok_curve, upper, np.nan),
        selected_total,
    )


def high_escape_quantity_band(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_mstar_count: float = 600.0,
    smooth_width: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    mean_log_x = np.divide(
        stats[f"{prefix}_{key}_sumlog2d"],
        count2d,
        out=np.full_like(count2d, np.nan, dtype=float),
        where=count2d >= min_cell_count,
    )
    fesc_centers = np.asarray(stats["fesc_centers"], dtype=float)

    lower = np.full(mean_log_x.shape[0], np.nan, dtype=float)
    median = np.full_like(lower, np.nan)
    upper = np.full_like(lower, np.nan)
    selected_total = np.zeros_like(lower)

    for i in range(mean_log_x.shape[0]):
        ok = np.isfinite(mean_log_x[i])
        weights = count2d[i, ok]
        if np.count_nonzero(ok) < 3 or np.sum(weights) < min_mstar_count:
            continue

        fesc_cut = weighted_quantile(fesc_centers[ok], weights, (0.67,))[0]
        chosen = ok & (fesc_centers >= fesc_cut)
        chosen_weights = count2d[i, chosen]
        selected_total[i] = np.sum(chosen_weights)
        if np.count_nonzero(chosen) == 0 or selected_total[i] <= 0.0:
            continue

        q16, q50, q84 = weighted_quantile(mean_log_x[i, chosen], chosen_weights, (0.16, 0.50, 0.84))
        lower[i] = 10.0 ** q16
        median[i] = 10.0 ** q50
        upper[i] = 10.0 ** q84

    if smooth_width > 1:
        lower = smooth_log_curve(lower, selected_total, smooth_width)
        median = smooth_log_curve(median, selected_total, smooth_width)
        upper = smooth_log_curve(upper, selected_total, smooth_width)

    ok_curve = np.isfinite(lower) & np.isfinite(median) & np.isfinite(upper) & (selected_total >= 0.25 * min_mstar_count)
    return (
        MSTAR_MAP_CENTERS,
        np.where(ok_curve, lower, np.nan),
        np.where(ok_curve, median, np.nan),
        np.where(ok_curve, upper, np.nan),
        selected_total,
    )


def high_escape_quantity_mass_evolution(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    mass_edges: np.ndarray = MSTAR_EVOLUTION_EDGES,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_fine_mstar_count: float = 450.0,
    min_mass_bin_count: float = 350.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    mean_log_x = np.divide(
        stats[f"{prefix}_{key}_sumlog2d"],
        count2d,
        out=np.full_like(count2d, np.nan, dtype=float),
        where=count2d >= min_cell_count,
    )
    fesc_centers = np.asarray(stats["fesc_centers"], dtype=float)
    mstar_centers = np.asarray(stats["mstar_centers"], dtype=float)
    n_mass = len(mass_edges) - 1

    bin_values: list[list[np.ndarray]] = [[] for _ in range(n_mass)]
    bin_weights: list[list[np.ndarray]] = [[] for _ in range(n_mass)]
    all_values: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    for i, mstar in enumerate(mstar_centers):
        mass_bin = np.searchsorted(mass_edges, mstar, side="right") - 1
        if mass_bin < 0 or mass_bin >= n_mass:
            continue

        ok = np.isfinite(mean_log_x[i])
        weights = count2d[i, ok]
        if np.count_nonzero(ok) < 3 or np.sum(weights) < min_fine_mstar_count:
            continue

        fesc_cut = weighted_quantile(fesc_centers[ok], weights, (0.67,))[0]
        chosen = ok & (fesc_centers >= fesc_cut)
        chosen_weights = count2d[i, chosen]
        if np.count_nonzero(chosen) == 0 or np.sum(chosen_weights) <= 0.0:
            continue

        values = mean_log_x[i, chosen]
        bin_values[mass_bin].append(values)
        bin_weights[mass_bin].append(chosen_weights)
        all_values.append(values)
        all_weights.append(chosen_weights)

    quantiles = np.full((n_mass, 3), np.nan, dtype=float)
    totals = np.zeros(n_mass, dtype=float)
    for mass_bin in range(n_mass):
        if not bin_values[mass_bin]:
            continue
        values = np.concatenate(bin_values[mass_bin])
        weights = np.concatenate(bin_weights[mass_bin])
        totals[mass_bin] = np.sum(weights)
        if totals[mass_bin] < min_mass_bin_count:
            continue
        quantiles[mass_bin] = 10.0 ** weighted_quantile(values, weights, (0.16, 0.50, 0.84))

    overall = np.full(3, np.nan, dtype=float)
    overall_total = 0.0
    if all_values:
        values = np.concatenate(all_values)
        weights = np.concatenate(all_weights)
        overall_total = float(np.sum(weights))
        if overall_total >= min_mass_bin_count:
            overall = 10.0 ** weighted_quantile(values, weights, (0.16, 0.50, 0.84))

    return quantiles, totals, overall, overall_total


def all_quantity_mass_evolution(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    mass_edges: np.ndarray = MSTAR_EVOLUTION_EDGES,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_fine_mstar_count: float = 450.0,
    min_mass_bin_count: float = 350.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    mean_log_x = np.divide(
        stats[f"{prefix}_{key}_sumlog2d"],
        count2d,
        out=np.full_like(count2d, np.nan, dtype=float),
        where=count2d >= min_cell_count,
    )
    mstar_centers = np.asarray(stats["mstar_centers"], dtype=float)
    n_mass = len(mass_edges) - 1

    bin_values: list[list[np.ndarray]] = [[] for _ in range(n_mass)]
    bin_weights: list[list[np.ndarray]] = [[] for _ in range(n_mass)]
    all_values: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    for i, mstar in enumerate(mstar_centers):
        mass_bin = np.searchsorted(mass_edges, mstar, side="right") - 1
        if mass_bin < 0 or mass_bin >= n_mass:
            continue

        ok = np.isfinite(mean_log_x[i])
        weights = count2d[i, ok]
        if np.count_nonzero(ok) < 1 or np.sum(weights) < min_fine_mstar_count:
            continue

        values = mean_log_x[i, ok]
        bin_values[mass_bin].append(values)
        bin_weights[mass_bin].append(weights)
        all_values.append(values)
        all_weights.append(weights)

    quantiles = np.full((n_mass, 3), np.nan, dtype=float)
    totals = np.zeros(n_mass, dtype=float)
    for mass_bin in range(n_mass):
        if not bin_values[mass_bin]:
            continue
        values = np.concatenate(bin_values[mass_bin])
        weights = np.concatenate(bin_weights[mass_bin])
        totals[mass_bin] = np.sum(weights)
        if totals[mass_bin] < min_mass_bin_count:
            continue
        quantiles[mass_bin] = 10.0 ** weighted_quantile(values, weights, (0.16, 0.50, 0.84))

    overall = np.full(3, np.nan, dtype=float)
    overall_total = 0.0
    if all_values:
        values = np.concatenate(all_values)
        weights = np.concatenate(all_weights)
        overall_total = float(np.sum(weights))
        if overall_total >= min_mass_bin_count:
            overall = 10.0 ** weighted_quantile(values, weights, (0.16, 0.50, 0.84))

    return quantiles, totals, overall, overall_total


def residual_driver_fesc_band(
    stats: dict[str, np.ndarray],
    prefix: str,
    key: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_bin_count: float = MIN_DRIVER_FESC_COUNT,
    nbins: int = 24,
    smooth_width: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ratio = ratio_map(stats, prefix, key, min_count=min_cell_count)
    count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
    _, fesc_grid = np.meshgrid(MSTAR_MAP_CENTERS, FESC_MAP_CENTERS, indexing="ij")
    xlim, _ticks = DRIVER_RATIO_AXES.get(key, ((0.1, 10.0), (0.1, 1.0, 10.0)))
    edges = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), nbins + 1)
    centers = 10.0 ** (0.5 * (np.log10(edges[:-1]) + np.log10(edges[1:])))

    valid = np.isfinite(ratio) & (ratio > 0.0) & (count2d >= min_cell_count)
    ratio_values = ratio[valid]
    fesc_values = fesc_grid[valid]
    weights = count2d[valid]

    lower = np.full(nbins, np.nan, dtype=float)
    median = np.full_like(lower, np.nan)
    upper = np.full_like(lower, np.nan)
    total = np.zeros_like(lower)

    for i in range(nbins):
        if i == nbins - 1:
            ok = (ratio_values >= edges[i]) & (ratio_values <= edges[i + 1])
        else:
            ok = (ratio_values >= edges[i]) & (ratio_values < edges[i + 1])
        total[i] = np.sum(weights[ok])
        if np.count_nonzero(ok) < 3 or total[i] < min_bin_count:
            continue
        q16, q50, q84 = weighted_quantile(fesc_values[ok], weights[ok], (0.16, 0.50, 0.84))
        lower[i] = q16
        median[i] = q50
        upper[i] = q84

    if smooth_width > 1:
        lower = smooth_linear_curve(lower, total, smooth_width)
        median = smooth_linear_curve(median, total, smooth_width)
        upper = smooth_linear_curve(upper, total, smooth_width)

    ok_curve = np.isfinite(lower) & np.isfinite(median) & np.isfinite(upper) & (total >= min_bin_count)
    return (
        centers,
        np.where(ok_curve, lower, np.nan),
        np.where(ok_curve, median, np.nan),
        np.where(ok_curve, upper, np.nan),
        total,
    )


def set_ratio_axis_limits(ax: plt.Axes, key: str, values: list[np.ndarray]) -> None:
    if key in DRIVER_RATIO_AXES:
        ylim, ticks = DRIVER_RATIO_AXES[key]
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    else:
        if values:
            finite = np.concatenate(values)
            finite = finite[np.isfinite(finite) & (finite > 0.0)]
        else:
            finite = np.array([], dtype=float)

        if finite.size:
            lo = min(float(np.nanmin(finite)), 1.0)
            hi = max(float(np.nanmax(finite)), 1.0)
        else:
            lo, hi = 0.5, 2.0

        log_lo = np.log10(lo)
        log_hi = np.log10(hi)
        pad = max(0.055, 0.075 * (log_hi - log_lo))
        lo = max(0.045, 10.0 ** (log_lo - pad))
        hi = min(125.0, 10.0 ** (log_hi + pad))
        ax.set_ylim(lo, hi)

        candidates = np.array([0.05, 0.1, 0.2, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 50.0, 100.0])
        ticks = candidates[(candidates >= lo) & (candidates <= hi)]
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _pos: f"{y:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def quantity_map_edges(
    stats: dict[str, np.ndarray],
    snaps: list[int],
    key: str,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    nbins: int = 36,
) -> np.ndarray:
    log_values: list[np.ndarray] = []
    for snap in snaps:
        prefix = f"snap{snap:03d}"
        count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
        mean_log = np.divide(
            stats[f"{prefix}_{key}_sumlog2d"],
            count2d,
            out=np.full_like(count2d, np.nan, dtype=float),
            where=count2d >= min_cell_count,
        )
        ok = np.isfinite(mean_log)
        if np.any(ok):
            log_values.append(mean_log[ok])

    if not log_values:
        return np.logspace(-1.0, 1.0, nbins + 1)

    values = np.concatenate(log_values)
    lo, hi = np.nanpercentile(values, [1.0, 99.0])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        center = float(np.nanmedian(values)) if values.size else 0.0
        lo, hi = center - 1.0, center + 1.0
    pad = max(0.04, 0.055 * (hi - lo))
    return 10.0 ** np.linspace(lo - pad, hi + pad, nbins + 1)


def quantity_delta_fesc_map(
    stats: dict[str, np.ndarray],
    snaps: list[int],
    key: str,
    y_edges: np.ndarray,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_map_count: float = 120.0,
) -> tuple[np.ndarray, np.ndarray]:
    mstar_edges = np.asarray(stats["mstar_edges"], dtype=float)
    fesc_centers = np.asarray(stats["fesc_centers"], dtype=float)
    log_y_edges = np.log10(y_edges)
    nx = len(mstar_edges) - 1
    ny = len(y_edges) - 1
    delta_sum = np.zeros((nx, ny), dtype=float)
    weight_sum = np.zeros_like(delta_sum)

    for snap in snaps:
        prefix = f"snap{snap:03d}"
        count2d = np.asarray(stats[f"{prefix}_{key}_count2d"], dtype=float)
        mean_log = np.divide(
            stats[f"{prefix}_{key}_sumlog2d"],
            count2d,
            out=np.full_like(count2d, np.nan, dtype=float),
            where=count2d >= min_cell_count,
        )
        baseline_weight = np.where(count2d > 0.0, count2d, 0.0)
        baseline_total = np.sum(baseline_weight, axis=1)
        baseline_fesc = np.divide(
            np.sum(baseline_weight * fesc_centers[None, :], axis=1),
            baseline_total,
            out=np.full(nx, np.nan, dtype=float),
            where=baseline_total > 0.0,
        )

        for i in range(nx):
            ok = np.isfinite(mean_log[i]) & (count2d[i] >= min_cell_count) & np.isfinite(baseline_fesc[i])
            if not np.any(ok):
                continue
            y_idx = np.searchsorted(log_y_edges, mean_log[i, ok], side="right") - 1
            in_range = (y_idx >= 0) & (y_idx < ny)
            if not np.any(in_range):
                continue
            weights = count2d[i, ok][in_range]
            fesc_delta = fesc_centers[ok][in_range] - baseline_fesc[i]
            np.add.at(delta_sum[i], y_idx[in_range], weights * fesc_delta)
            np.add.at(weight_sum[i], y_idx[in_range], weights)

    delta = np.divide(
        delta_sum,
        weight_sum,
        out=np.full_like(delta_sum, np.nan, dtype=float),
        where=weight_sum >= min_map_count,
    )
    return delta.T, weight_sum.T


def delta_fesc_norm(maps: list[np.ndarray]) -> mcolors.TwoSlopeNorm:
    finite_maps = [m[np.isfinite(m)] for m in maps if np.any(np.isfinite(m))]
    if finite_maps:
        values = np.concatenate(finite_maps)
    else:
        values = np.array([], dtype=float)
    if values.size:
        vmax = float(np.nanpercentile(np.abs(values), 98.0))
    else:
        vmax = 0.25
    vmax = min(max(vmax, 0.12), 0.45)
    return mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def set_direct_quantity_axis_limits(ax: plt.Axes, values: list[np.ndarray]) -> None:
    if values:
        finite = np.concatenate(values)
        finite = finite[np.isfinite(finite) & (finite > 0.0)]
    else:
        finite = np.array([], dtype=float)

    if finite.size:
        lo = float(np.nanmin(finite))
        hi = float(np.nanmax(finite))
    else:
        lo, hi = 0.1, 10.0

    log_lo = np.log10(lo)
    log_hi = np.log10(hi)
    pad = max(0.08, 0.08 * (log_hi - log_lo))
    ax.set_ylim(10.0 ** (log_lo - pad), 10.0 ** (log_hi + pad))
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def plot_fesc_mstar_driver_maps(force: bool = False) -> Path:
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = active_snaps(stats, DRIVER_SNAPS)
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in snaps}
    snap = min(snaps, key=lambda item: abs(z_by_snap[item] - 7.0))
    prefix = f"snap{snap:03d}"
    z = z_by_snap[snap]

    x_edges = np.asarray(stats["mstar_edges"], dtype=float)
    y_edges = np.asarray(stats["fesc_edges"], dtype=float)
    count2d = np.asarray(stats[f"{prefix}_count2d"], dtype=float)
    contour_values = count2d.T
    positive = contour_values[contour_values > 0.0]
    contour_levels = []
    if positive.size:
        contour_levels = list(np.unique(np.nanpercentile(positive, [72.0, 88.0, 96.0])))

    log_maps: list[np.ndarray] = []
    for quantity in DRIVER_MAP_QUANTITIES:
        ratio = ratio_map(stats, prefix, quantity.key)
        qcount = np.asarray(stats[f"{prefix}_{quantity.key}_count2d"], dtype=float)
        log_maps.append(np.where((qcount >= MIN_DRIVER_CELL_COUNT) & np.isfinite(ratio) & (ratio > 0), np.log10(ratio), np.nan))
    finite = [arr[np.isfinite(arr)] for arr in log_maps if np.any(np.isfinite(arr))]
    vmax = float(np.nanpercentile(np.abs(np.concatenate(finite)), 98.0)) if finite else 0.45
    vmax = min(max(vmax, 0.25), 0.70)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.85, 5.25),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.06, "hspace": 0.06},
    )
    axes = axes.ravel()

    mesh = None
    for i, (ax, quantity, log_ratio) in enumerate(zip(axes, DRIVER_MAP_QUANTITIES, log_maps)):
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            np.ma.masked_invalid(log_ratio.T),
            cmap=cmap,
            norm=norm,
            shading="auto",
            rasterized=True,
        )
        if contour_levels:
            ax.contour(
                np.asarray(stats["mstar_centers"], dtype=float),
                np.asarray(stats["fesc_centers"], dtype=float),
                contour_values,
                levels=contour_levels,
                colors="0.12",
                linewidths=0.62,
                alpha=0.72,
            )
        ax.text(
            0.055,
            0.90,
            quantity.short_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.74, "pad": 1.0},
        )
        ax.set_xscale("log")
        ax.set_xlim(1.0e6, 1.0e11)
        ax.set_ylim(0.0, 1.0)
        ax.grid(False)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))
        if i % 2 == 0:
            ax.set_ylabel(r"$f_{\rm esc,halo}^{\rm DTM}$")
        else:
            ax.tick_params(labelleft=False)
        if i >= 2:
            ax.set_xlabel(r"$M_\star/M_\odot$")
        else:
            ax.tick_params(labelbottom=False)

    axes[0].text(
        0.96,
        0.08,
        rf"$z={z:.2f}$",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
    )
    if mesh is not None:
        cax = fig.add_axes([0.895, 0.125, 0.018, 0.775])
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label(r"$\log_{10}[X/\langle X\rangle_{M_\star}]$", labelpad=3)
        cbar.ax.tick_params(labelsize=6.4, direction="in")

    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.105, top=0.955)

    out = OUT_DIR / "fig10_fesc_mstar_driver_maps_z7.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


# Panels for the redshift-resolved driver figure: only quantities with a
# clean, unambiguous signal at the reference M* bin. Dropped relative to the
# old single-epoch residual maps: sSFR_200 (weak, fades to ~0 by z<6) and
# tdust (not a raw physical property -- a per-halo f_esc^DTM/f_esc^dustfree
# ratio from two independently-noisy MC runs; its high-f_esc-group value
# exceeds 1 by up to 49%, which needs its own investigation into MC noise
# near the f_esc ceiling before it belongs in a figure, and the paper's dust
# story already has a dedicated treatment in Figure~\ref{fig:dust_twins}).
DRIVER_EVOLUTION_QUANTITIES = (
    DriverQuantity("fgas", r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$",
                   r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$", r"$M_{\mathrm{gas}}/M_{\mathrm{vir}}$"),
    DriverQuantity("labs_rvir", r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$",
                   r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$", r"$\ell_{\mathrm{abs}}/R_{\mathrm{vir}}$"),
    DriverQuantity("q0", r"$\dot N_{\mathrm{int}}$",
                   r"$\dot N_{\mathrm{int}}\ (\mathrm{s}^{-1})$", r"$\dot N_{\mathrm{int}}$"),
)
DRIVER_EVOLUTION_MSTAR = 3.0e6  # peak of the halo mass function in this cache
DRIVER_EVOLUTION_MIN_N = 20


def _driver_evolution_series(stats, i_mstar, key, fesc_lo, fesc_hi, snaps):
    fesc_c = np.asarray(stats["fesc_centers"], dtype=float)
    sel = (fesc_c < fesc_lo) if fesc_hi is None else (fesc_c > fesc_hi)
    z, val, n = [], [], []
    for snap in snaps:
        prefix = f"snap{snap:03d}"
        cnt = np.asarray(stats[f"{prefix}_count2d"], dtype=float)[i_mstar]
        sumlog = np.asarray(stats[f"{prefix}_{key}_sumlog2d"], dtype=float)[i_mstar]
        ok = (cnt >= DRIVER_EVOLUTION_MIN_N) & sel
        n_tot = float(cnt[ok].sum())
        z.append(float(stats[f"{prefix}_z"]))
        n.append(n_tot)
        val.append(10.0 ** (np.nansum(sumlog[ok]) / n_tot) if n_tot > 0 else np.nan)
    return np.array(z), np.array(val), np.array(n)


def plot_fesc_mstar_driver_evolution(force: bool = False) -> Path:
    """Redshift-resolved driver figure: actual physical values (not residual
    ratios) for the low- and high-f_esc populations at a fixed, well-sampled
    M* bin, restricted to quantities with a real signal at every plotted
    redshift. Replaces the single-epoch (z~7) residual-map figure, which
    both hid strong evolution (fgas residual flips sign between z=7.5 and
    z=6.3; q0 residual flips from +1.3 dex to -0.7 dex between z=8.9 and
    z=4.75) and expressed everything as a mass-conditioned ratio rather than
    a value a reader can sanity-check.
    """
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = active_snaps(stats, DRIVER_SNAPS)
    snaps = sorted(snaps, key=lambda s: -float(stats[f"snap{s:03d}_z"]))
    mstar_c = np.asarray(stats["mstar_centers"], dtype=float)
    i_mstar = int(np.argmin(np.abs(mstar_c - DRIVER_EVOLUTION_MSTAR)))
    mstar_val = mstar_c[i_mstar]

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.55), gridspec_kw={"wspace": 0.34})
    color_lo, color_hi = "#3a6bc7", "#c0392b"

    for ax, quantity in zip(axes, DRIVER_EVOLUTION_QUANTITIES):
        z_lo, v_lo, _n_lo = _driver_evolution_series(stats, i_mstar, quantity.key, 0.3, None, snaps)
        z_hi, v_hi, _n_hi = _driver_evolution_series(stats, i_mstar, quantity.key, None, 0.6, snaps)
        ok_lo = np.isfinite(v_lo)
        ok_hi = np.isfinite(v_hi)
        ax.plot(z_lo[ok_lo], v_lo[ok_lo], "o--", ms=3.2, lw=1.1, color=color_lo,
                 label=r"$f_{\rm esc} < 0.3$")
        ax.plot(z_hi[ok_hi], v_hi[ok_hi], "o-", ms=3.2, lw=1.3, color=color_hi,
                 label=r"$f_{\rm esc} > 0.6$")
        ax.set_xlim(3.8, 12.6)
        ax.invert_xaxis()
        if quantity.key == "q0":
            ax.set_yscale("log")
        ax.set_ylabel(quantity.ylabel)
        ax.set_xlabel("Redshift")
        ax.tick_params(which="both", direction="in", top=True, right=True)

    axes[0].legend(loc="lower left", fontsize=6.8, handlelength=1.7, labelspacing=0.3)
    exponent = int(np.floor(np.log10(mstar_val)))
    mantissa = mstar_val / 10.0 ** exponent
    fig.suptitle(
        rf"$M_\star = {mantissa:.1f}\times10^{{{exponent}}}\,M_\odot$",
        fontsize=8.2, y=0.995)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.86)
    out = OUT_DIR / "fig10_fesc_mstar_driver_evolution.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_fesc_mstar_driver_delta_clarified(force: bool = False) -> Path:
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    z_cmap, z_norm, z_by_snap, z_ticks = redshift_colormap(snaps, stats)

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(6.85, 7.20),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.08, "hspace": 0.08},
    )
    axes = axes.ravel()

    for i, (ax, quantity) in enumerate(zip(axes, DRIVER_QUANTITIES)):
        for snap in snaps:
            prefix = f"snap{snap:03d}"
            color = z_cmap(z_norm(z_by_snap[snap]))
            x, lo, med, hi, _total = high_property_delta_fesc_band(stats, prefix, quantity.key)
            ok = np.isfinite(lo) & np.isfinite(med) & np.isfinite(hi)
            if np.count_nonzero(ok) < 2:
                continue
            ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=0.060, lw=0.0)
            ax.plot(x[ok], med[ok], color=color, lw=1.25)

        ax.text(
            0.055,
            0.88,
            rf"high {quantity.short_label}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.68, "pad": 1.0},
        )
        ax.set_xscale("log")
        ax.set_xlim(1.0e6, 1.0e11)
        ax.axhline(0.0, color="0.35", lw=0.65, ls=":")
        ax.set_ylim(-0.62, 0.62)
        ax.set_yticks([-0.50, -0.25, 0.00, 0.25, 0.50])
        ax.grid(True, which="major", color="0.87", lw=0.38)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _pos: f"{y:g}"))

        if i % 2 == 0:
            ax.set_ylabel(r"$\Delta f_{\rm esc,halo}$")
        else:
            ax.tick_params(labelleft=False)

        if i >= 6:
            ax.set_xlabel(r"$M_\star/M_\odot$")

    axes[0].legend(
        handles=[
            Line2D([0], [0], color="0.25", lw=1.25, label="median offset"),
            Patch(facecolor="0.35", edgecolor="none", alpha=0.13, label="16-84%"),
        ],
        loc="lower left",
        handlelength=1.8,
        fontsize=6.6,
        frameon=True,
        framealpha=0.78,
        facecolor="white",
        edgecolor="none",
    )

    formula = (
        r"$\Delta f_{\rm esc,halo}="
        r"\mathrm{median}(f_{\rm esc,halo}\mid \mathrm{high\ property},M_\star)"
        r"-\mathrm{median}(f_{\rm esc,halo}\mid \mathrm{all},M_\star)$"
    )
    fig.text(0.49, 0.982, formula, ha="center", va="top", fontsize=7.2)

    cax = fig.add_axes([0.895, 0.080, 0.018, 0.835])
    sm = ScalarMappable(norm=z_norm, cmap=z_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=3)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels([f"{z:.1f}" for z in z_ticks])

    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.075, top=0.942)

    out = OUT_DIR / "fig10_fesc_mstar_driver_delta_clarified.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_fesc_mstar_yeh_driver_delta(force: bool = False) -> Path:
    setup_style()
    stats = load_yeh_driver_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    z_cmap, z_norm, z_by_snap, z_ticks = redshift_colormap(snaps, stats)
    quantities = YEH_EVOLUTION_QUANTITIES

    if len(quantities) == 7:
        fig = plt.figure(figsize=(6.85, 7.20))
        gs = fig.add_gridspec(4, 2, wspace=0.08, hspace=0.08)
        axes = []
        for idx in range(6):
            share = {"sharex": axes[0], "sharey": axes[0]} if axes else {}
            axes.append(fig.add_subplot(gs[idx // 2, idx % 2], **share))
        axes.append(fig.add_subplot(gs[3, :], sharex=axes[0], sharey=axes[0]))
    else:
        fig, ax_grid = plt.subplots(
            4,
            2,
            figsize=(6.85, 7.20),
            sharex=True,
            sharey=True,
            gridspec_kw={"wspace": 0.08, "hspace": 0.08},
        )
        axes = list(ax_grid.ravel())

    for i, (ax, quantity) in enumerate(zip(axes, quantities)):
        drew_curve = False
        for snap in snaps:
            prefix = f"snap{snap:03d}"
            color = z_cmap(z_norm(z_by_snap[snap]))
            x, lo, med, hi, _total = high_property_delta_fesc_band(stats, prefix, quantity.key)
            ok = np.isfinite(lo) & np.isfinite(med) & np.isfinite(hi)
            if np.count_nonzero(ok) < 2:
                continue
            drew_curve = True
            ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=0.060, lw=0.0)
            ax.plot(x[ok], med[ok], color=color, lw=1.25)

        ax.text(
            0.055,
            0.88,
            quantity.short_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.68, "pad": 1.0},
        )
        ax.set_xscale("log")
        ax.set_xlim(1.0e6, 1.0e11)
        ax.axhline(0.0, color="0.35", lw=0.65, ls=":")
        ax.set_ylim(-0.62, 0.62)
        ax.set_yticks([-0.50, -0.25, 0.00, 0.25, 0.50])
        ax.grid(True, which="major", color="0.87", lw=0.38)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _pos: f"{y:g}"))

        left_axis = (i % 2 == 0) or (len(quantities) == 7 and i == 6)
        bottom_axis = i >= 6

        if left_axis:
            ax.set_ylabel(r"$\Delta$ Halo $f_{\rm esc}$")
        else:
            ax.tick_params(labelleft=False)

        if bottom_axis:
            ax.set_xlabel(r"$M_\star/M_\odot$")
        else:
            ax.tick_params(labelbottom=False)

    for ax in axes[len(quantities) :]:
        ax.set_visible(False)

    axes[0].legend(
        handles=[
            Line2D([0], [0], color="0.25", lw=1.25, label="median"),
            Patch(facecolor="0.35", edgecolor="none", alpha=0.13, label="16-84%"),
        ],
        loc="lower left",
        handlelength=1.8,
        fontsize=6.6,
        frameon=True,
        framealpha=0.78,
        facecolor="white",
        edgecolor="none",
    )

    cax = fig.add_axes([0.895, 0.080, 0.018, 0.835])
    sm = ScalarMappable(norm=z_norm, cmap=z_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=3)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels([f"{z:.1f}" for z in z_ticks])

    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.075, top=0.965)

    out = OUT_DIR / "fig10_fesc_mstar_yeh_driver_delta.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def centers_to_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 1:
        return np.asarray([values[0] - 0.5, values[0] + 0.5], dtype=float)
    mids = 0.5 * (values[:-1] + values[1:])
    edges = np.empty(values.size + 1, dtype=float)
    edges[1:-1] = mids
    edges[0] = values[0] - (mids[0] - values[0])
    edges[-1] = values[-1] + (values[-1] - mids[-1])
    return edges


def plot_fesc_mstar_driver_delta_heatmap(
    force: bool = False,
    min_cell_count: float = MIN_DRIVER_CELL_COUNT,
    min_mstar_count: float = 600.0,
    min_fesc_bins: int = 3,
    out_stem: str = "fig10_fesc_mstar_driver_delta_heatmap",
    subtitle: str | None = None,
) -> Path:
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in snaps}
    snaps = sorted(snaps, key=lambda snap: z_by_snap[snap])
    z_values = np.asarray([z_by_snap[snap] for snap in snaps], dtype=float)
    z_edges = centers_to_edges(z_values)
    mstar_edges = np.asarray(stats["mstar_edges"], dtype=float)
    mstar_centers = np.asarray(stats["mstar_centers"], dtype=float)

    grids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    finite_values: list[np.ndarray] = []
    for quantity in DRIVER_QUANTITIES:
        lo_grid = np.full((len(snaps), len(mstar_centers)), np.nan, dtype=float)
        med_grid = np.full_like(lo_grid, np.nan)
        hi_grid = np.full_like(lo_grid, np.nan)
        for j, snap in enumerate(snaps):
            prefix = f"snap{snap:03d}"
            _x, lo, med, hi, _total = high_property_delta_fesc_band(
                stats,
                prefix,
                quantity.key,
                min_cell_count=min_cell_count,
                min_mstar_count=min_mstar_count,
                min_fesc_bins=min_fesc_bins,
            )
            lo_grid[j] = lo
            med_grid[j] = med
            hi_grid[j] = hi
        grids[quantity.key] = (lo_grid, med_grid, hi_grid)
        ok = np.isfinite(med_grid)
        if np.any(ok):
            finite_values.append(med_grid[ok])

    if finite_values:
        vmax = float(np.nanpercentile(np.abs(np.concatenate(finite_values)), 98.0))
    else:
        vmax = 0.35
    vmax = min(max(vmax, 0.18), 0.45)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(6.85, 7.15),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.08, "hspace": 0.08},
    )
    axes = axes.ravel()

    for i, (ax, quantity) in enumerate(zip(axes, DRIVER_QUANTITIES)):
        lo_grid, med_grid, hi_grid = grids[quantity.key]
        robust = np.isfinite(lo_grid) & np.isfinite(hi_grid) & ((lo_grid > 0.0) | (hi_grid < 0.0))
        uncertain = np.isfinite(med_grid) & ~robust

        ax.pcolormesh(
            z_edges,
            mstar_edges,
            np.ma.masked_invalid(med_grid.T),
            cmap=cmap,
            norm=norm,
            shading="auto",
            rasterized=True,
        )
        ax.pcolormesh(
            z_edges,
            mstar_edges,
            np.ma.masked_where(~uncertain.T, uncertain.T.astype(float)),
            cmap=mcolors.ListedColormap([(1.0, 1.0, 1.0, 0.42)]),
            shading="auto",
            rasterized=True,
        )

        try:
            ax.contour(
                z_values,
                mstar_centers,
                np.ma.masked_invalid(med_grid.T),
                levels=[0.0],
                colors="0.20",
                linestyles=":",
                linewidths=0.70,
            )
        except ValueError:
            pass

        ax.text(
            0.055,
            0.89,
            quantity.short_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )
        ax.set_yscale("log")
        ax.set_xlim(z_edges[0], z_edges[-1])
        ax.set_ylim(1.0e6, 1.0e11)
        ax.grid(False)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(mticker.FixedLocator([5.0, 6.0, 7.0, 8.0, 9.0, 10.0]))
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())

        if i % 2 == 0:
            ax.set_ylabel(r"$M_\star/M_\odot$")
        else:
            ax.tick_params(labelleft=False)

        if i >= 6:
            ax.set_xlabel("Redshift")

    cax = fig.add_axes([0.895, 0.090, 0.018, 0.810])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"$\Delta f_{\rm esc,halo}$", labelpad=3)

    fig.text(
        0.50,
        0.975,
        subtitle
        or r"Color: $\Delta f_{\rm esc,halo}$ at fixed $M_\star$; pale cells: 16--84% crosses zero",
        ha="center",
        va="top",
        fontsize=7.2,
    )
    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.075, top=0.940)

    out = OUT_DIR / f"{out_stem}.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_fesc_mstar_driver_delta_heatmap_nocuts(force: bool = False) -> Path:
    return plot_fesc_mstar_driver_delta_heatmap(
        force=force,
        min_cell_count=1.0,
        min_mstar_count=1.0,
        min_fesc_bins=1,
        out_stem="fig10_fesc_mstar_driver_delta_heatmap_nocuts",
        subtitle=r"Color: $\Delta f_{\rm esc,halo}$ at fixed $M_\star$; no count cuts; pale cells: 16--84% crosses zero",
    )


def plot_fesc_mstar_driver_delta_faceted(force: bool = False) -> Path:
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in snaps}
    snaps = sorted(snaps, key=lambda snap: z_by_snap[snap])
    z_values = np.asarray([z_by_snap[snap] for snap in snaps], dtype=float)
    z_cmap, z_norm, _z_by_snap, _z_ticks = redshift_colormap(snaps, stats)

    fig, axes = plt.subplots(
        len(DRIVER_QUANTITIES),
        len(snaps),
        figsize=(10.7, 8.3),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.035, "hspace": 0.070},
    )

    for row, quantity in enumerate(DRIVER_QUANTITIES):
        for col, snap in enumerate(snaps):
            ax = axes[row, col]
            prefix = f"snap{snap:03d}"
            color = z_cmap(z_norm(z_by_snap[snap]))
            x, lo, med, hi, _total = high_property_delta_fesc_band(stats, prefix, quantity.key)
            ok = np.isfinite(lo) & np.isfinite(med) & np.isfinite(hi)
            if np.count_nonzero(ok) >= 2:
                ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=0.16, lw=0.0)
                ax.plot(x[ok], med[ok], color=color, lw=1.10)

            ax.axhline(0.0, color="0.45", lw=0.55, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(1.0e6, 1.0e11)
            ax.set_ylim(-0.62, 0.62)
            ax.set_yticks([-0.5, 0.0, 0.5])
            ax.grid(True, which="major", color="0.88", lw=0.32)
            ax.tick_params(which="both", direction="in", top=True, right=True, pad=1.5)
            ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=3))
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _pos: f"{y:g}"))

            if row == 0:
                ax.set_title(rf"$z={z_values[col]:.1f}$", fontsize=7.3, pad=2.0)
            if col == 0:
                ax.text(
                    0.055,
                    0.86,
                    quantity.short_label,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=6.8,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.68, "pad": 0.8},
                )
                ax.set_ylabel(r"$\Delta f_{\rm esc,halo}$")
            else:
                ax.tick_params(labelleft=False)
            if row < len(DRIVER_QUANTITIES) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r"$M_\star/M_\odot$")

    fig.text(
        0.50,
        0.986,
        r"Median $\Delta f_{\rm esc,halo}$ at fixed $M_\star$; shaded regions show 16--84%",
        ha="center",
        va="top",
        fontsize=8.1,
    )
    fig.subplots_adjust(left=0.070, right=0.995, bottom=0.070, top=0.942)

    out = OUT_DIR / "fig10_fesc_mstar_driver_delta_faceted.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_fesc_driver_redshift_massbins(force: bool = False) -> Path:
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in snaps}
    snaps = sorted(snaps, key=lambda snap: z_by_snap[snap])
    z_values = np.asarray([z_by_snap[snap] for snap in snaps], dtype=float)

    mass_edges = MSTAR_EVOLUTION_EDGES
    mass_centers = MSTAR_EVOLUTION_CENTERS
    mass_cmap = mcolors.LinearSegmentedColormap.from_list(
        "mstar_bin_viridis",
        plt.get_cmap("viridis")(np.linspace(0.16, 0.96, 256)),
    )
    mass_norm = mcolors.LogNorm(vmin=mass_edges[0], vmax=mass_edges[-1])

    fig, axes = plt.subplots(4, 2, figsize=(6.85, 7.05), sharex=True)
    axes = axes.ravel()

    for i, (ax, quantity) in enumerate(zip(axes, DRIVER_QUANTITIES)):
        mass_curves = np.full((len(mass_centers), len(snaps), 3), np.nan, dtype=float)
        overall_curve = np.full((len(snaps), 3), np.nan, dtype=float)
        panel_values: list[np.ndarray] = []

        for j, snap in enumerate(snaps):
            prefix = f"snap{snap:03d}"
            quantiles, _totals, overall, _overall_total = high_escape_quantity_mass_evolution(
                stats,
                prefix,
                quantity.key,
                mass_edges=mass_edges,
            )
            mass_curves[:, j, :] = quantiles
            overall_curve[j] = overall

        for mass, curve in zip(mass_centers, mass_curves):
            ok = np.isfinite(curve[:, 1])
            if np.count_nonzero(ok) < 2:
                continue
            ax.plot(z_values[ok], curve[ok, 1], color=mass_cmap(mass_norm(mass)), lw=1.05, alpha=0.90, zorder=2)
            panel_values.append(curve[ok, 1])

        ok = np.isfinite(overall_curve[:, 1])
        if np.count_nonzero(ok) >= 2:
            ax.plot(z_values[ok], overall_curve[ok, 1], color="0.02", lw=1.45, zorder=4)
            panel_values.append(overall_curve[ok, 1])

        ok_band = np.isfinite(overall_curve[:, 0]) & np.isfinite(overall_curve[:, 2])
        if np.count_nonzero(ok_band) >= 2:
            ax.plot(z_values[ok_band], overall_curve[ok_band, 0], color="0.02", lw=1.05, ls="--", zorder=3)
            ax.plot(z_values[ok_band], overall_curve[ok_band, 2], color="0.02", lw=1.05, ls="--", zorder=3)
            panel_values.extend([overall_curve[ok_band, 0], overall_curve[ok_band, 2]])

        ax.set_ylabel(quantity.ylabel)
        ax.set_yscale("log")
        set_direct_quantity_axis_limits(ax, panel_values)
        ax.set_xlim(float(np.nanmin(z_values)) - 0.15, float(np.nanmax(z_values)) + 0.15)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(1.0))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.5))
        ax.grid(True, which="major", color="0.88", lw=0.38)
        ax.tick_params(which="both", direction="in", top=True, right=True)

        if i >= 6:
            ax.set_xlabel("Redshift")

    axes[0].legend(
        handles=[
            Line2D([0], [0], color="0.02", lw=1.45, label="all mass median"),
            Line2D([0], [0], color="0.02", lw=1.05, ls="--", label="all mass 16-84%"),
        ],
        loc="lower left",
        handlelength=1.8,
        fontsize=6.6,
        frameon=True,
        framealpha=0.82,
        facecolor="white",
        edgecolor="none",
    )

    cax = fig.add_axes([0.925, 0.075, 0.018, 0.850])
    sm = ScalarMappable(norm=mass_norm, cmap=mass_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"$M_\star$ bin $(M_\odot)$", labelpad=3)
    cbar.set_ticks(mass_edges)
    cbar.ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))

    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.075, top=0.965, wspace=0.440, hspace=0.080)

    out = OUT_DIR / "fig10_fesc_driver_redshift_massbins.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_fesc_driver_plain_property_evolution(force: bool = False) -> Path:
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in snaps}
    snaps = sorted(snaps, key=lambda snap: z_by_snap[snap])
    z_values = np.asarray([z_by_snap[snap] for snap in snaps], dtype=float)

    mass_edges = MSTAR_EVOLUTION_EDGES
    mass_centers = MSTAR_EVOLUTION_CENTERS
    mass_cmap = mcolors.LinearSegmentedColormap.from_list(
        "mstar_bin_viridis",
        plt.get_cmap("viridis")(np.linspace(0.16, 0.96, 256)),
    )
    mass_norm = mcolors.LogNorm(vmin=mass_edges[0], vmax=mass_edges[-1])

    fig, axes = plt.subplots(4, 2, figsize=(7.05, 7.05), sharex=True)
    axes = axes.ravel()

    for i, (ax, quantity) in enumerate(zip(axes, DRIVER_QUANTITIES)):
        high_curves = np.full((len(mass_centers), len(snaps), 3), np.nan, dtype=float)
        all_curves = np.full_like(high_curves, np.nan)
        panel_values: list[np.ndarray] = []

        for j, snap in enumerate(snaps):
            prefix = f"snap{snap:03d}"
            high_q, _high_totals, _high_overall, _high_overall_total = high_escape_quantity_mass_evolution(
                stats,
                prefix,
                quantity.key,
                mass_edges=mass_edges,
            )
            all_q, _all_totals, _all_overall, _all_overall_total = all_quantity_mass_evolution(
                stats,
                prefix,
                quantity.key,
                mass_edges=mass_edges,
            )
            high_curves[:, j, :] = high_q
            all_curves[:, j, :] = all_q

        for mass, high_curve, all_curve in zip(mass_centers, high_curves, all_curves):
            color = mass_cmap(mass_norm(mass))

            ok_all = np.isfinite(all_curve[:, 1])
            if np.count_nonzero(ok_all) >= 2:
                ax.plot(z_values[ok_all], all_curve[ok_all, 1], color=color, lw=0.90, alpha=0.48, ls="--")
                panel_values.append(all_curve[ok_all, 1])

            ok_high = np.isfinite(high_curve[:, 1])
            if np.count_nonzero(ok_high) >= 2:
                ax.plot(z_values[ok_high], high_curve[ok_high, 1], color=color, lw=1.25, alpha=0.95)
                panel_values.append(high_curve[ok_high, 1])

        ax.set_ylabel(quantity.ylabel)
        ax.set_yscale("log")
        set_direct_quantity_axis_limits(ax, panel_values)
        ax.set_xlim(4.65, 10.20)
        ax.xaxis.set_major_locator(mticker.FixedLocator([5.0, 6.0, 7.0, 8.0, 9.0, 10.0]))
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.grid(True, which="major", color="0.88", lw=0.38)
        ax.tick_params(which="both", direction="in", top=True, right=True)

        if i >= 6:
            ax.set_xlabel("Redshift")

    axes[0].legend(
        handles=[
            Line2D([0], [0], color="0.20", lw=1.25, label=r"high $f_{\rm esc,halo}$"),
            Line2D([0], [0], color="0.20", lw=0.90, ls="--", label="all halos"),
        ],
        loc="lower left",
        handlelength=1.8,
        fontsize=6.6,
        frameon=True,
        framealpha=0.82,
        facecolor="white",
        edgecolor="none",
    )

    cax = fig.add_axes([0.925, 0.075, 0.018, 0.850])
    sm = ScalarMappable(norm=mass_norm, cmap=mass_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"$M_\star$ bin $(M_\odot)$", labelpad=3)
    cbar.set_ticks(mass_edges)
    cbar.ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))

    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.075, top=0.965, wspace=0.440, hspace=0.080)

    out = OUT_DIR / "fig10_fesc_driver_plain_property_evolution.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_fesc_mstar_plain_property_maps(force: bool = False) -> Path:
    setup_style()
    stats = load_driver_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    mstar_edges = np.asarray(stats["mstar_edges"], dtype=float)
    fesc_edges = np.asarray(stats["fesc_edges"], dtype=float)
    mstar_centers = np.asarray(stats["mstar_centers"], dtype=float)
    fesc_centers = np.asarray(stats["fesc_centers"], dtype=float)

    total_count = np.zeros((len(mstar_centers), len(fesc_centers)), dtype=float)
    for snap in snaps:
        total_count += np.asarray(stats[f"snap{snap:03d}_count2d"], dtype=float)

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(7.25, 7.15),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.26, "hspace": 0.09},
    )
    axes = axes.ravel()

    for i, (ax, quantity) in enumerate(zip(axes, DRIVER_QUANTITIES)):
        sumlog = np.zeros_like(total_count)
        qcount = np.zeros_like(total_count)
        for snap in snaps:
            prefix = f"snap{snap:03d}"
            sumlog += np.asarray(stats[f"{prefix}_{quantity.key}_sumlog2d"], dtype=float)
            qcount += np.asarray(stats[f"{prefix}_{quantity.key}_count2d"], dtype=float)

        mean_log = np.divide(
            sumlog,
            qcount,
            out=np.full_like(sumlog, np.nan, dtype=float),
            where=qcount >= 35.0,
        )
        values = 10.0 ** mean_log
        finite = values[np.isfinite(values) & (values > 0.0)]
        if finite.size:
            vmin, vmax = np.nanpercentile(finite, [2.0, 98.0])
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin, vmax = np.nanmin(finite), np.nanmax(finite)
        else:
            vmin, vmax = 0.1, 10.0

        mesh = ax.pcolormesh(
            mstar_edges,
            fesc_edges,
            np.ma.masked_invalid(values.T),
            cmap="viridis",
            norm=mcolors.LogNorm(vmin=max(vmin, 1.0e-12), vmax=vmax),
            shading="auto",
            rasterized=True,
        )

        contour_values = total_count.T
        positive = contour_values[contour_values > 0.0]
        if positive.size:
            levels = np.nanpercentile(positive, [70.0, 90.0, 97.0])
            levels = np.unique(levels[levels > 0.0])
            if levels.size:
                ax.contour(
                    mstar_centers,
                    fesc_centers,
                    contour_values,
                    levels=levels,
                    colors="0.12",
                    linewidths=0.55,
                    linestyles=["-", "--", ":"],
                )

        ax.text(
            0.055,
            0.90,
            quantity.short_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )
        ax.set_xscale("log")
        ax.set_xlim(1.0e6, 1.0e11)
        ax.set_ylim(0.0, 1.0)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25))
        ax.grid(False)

        if i % 2 == 0:
            ax.set_ylabel(r"Halo $f_{\rm esc}$")
        else:
            ax.tick_params(labelleft=False)
        if i >= 6:
            ax.set_xlabel(r"$M_\star/M_\odot$")

        cbar = fig.colorbar(mesh, ax=ax, pad=0.010, fraction=0.047)
        cbar.set_label(quantity.ylabel, labelpad=2, fontsize=6.5)
        cbar.ax.tick_params(labelsize=6.2)

    fig.text(
        0.50,
        0.980,
        r"Color shows the median physical property in each $(M_\star, f_{\rm esc,halo})$ bin; contours show halo counts",
        ha="center",
        va="top",
        fontsize=7.2,
    )
    fig.subplots_adjust(left=0.080, right=0.985, bottom=0.075, top=0.940)

    out = OUT_DIR / "fig10_fesc_mstar_plain_property_maps.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def combined_mstar_halo_escape(stats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_centers = np.asarray(stats["mstar_centers"], dtype=float)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    sum_fesc = np.zeros_like(x_centers, dtype=np.float64)
    count = np.zeros_like(x_centers, dtype=np.float64)
    per_snap = []

    for snap in snaps:
        c = np.asarray(stats[f"snap{snap:03d}_mstar_count"], dtype=float)
        s = np.asarray(stats[f"snap{snap:03d}_mstar_sum_fesc"], dtype=float)
        mean = np.divide(s, c, out=np.full_like(c, np.nan, dtype=float), where=c > 40)
        per_snap.append(mean)
        sum_fesc += s
        count += c

    mean_all = np.divide(sum_fesc, count, out=np.full_like(sum_fesc, np.nan, dtype=float), where=count > 0)
    snap_arr = np.asarray(per_snap, dtype=float)
    n_snap = np.sum(np.isfinite(snap_arr), axis=0)
    scatter = np.nanstd(snap_arr, axis=0)
    sem = np.divide(scatter, np.sqrt(n_snap), out=np.full_like(scatter, np.nan), where=n_snap > 1)
    return x_centers, mean_all, sem


def plot_local_escape_fraction_sensitivity(force: bool = False) -> Path:
    setup_style()
    stats = load_trend_stats(force=force)
    x, halo_mean, halo_sem = combined_mstar_halo_escape(stats)
    ok = np.isfinite(halo_mean) & (x >= 10.0**5.8) & (x <= 10.0**11.1)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(4.95, 4.25),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.08},
    )

    ax_top.errorbar(
        x[ok],
        halo_mean[ok],
        yerr=halo_sem[ok],
        color="0.05",
        lw=1.35,
        elinewidth=0.65,
        capsize=1.6,
        errorevery=2,
        label=r"$\langle f_{\rm esc,halo}\rangle$",
    )
    ax_top.text(
        0.04,
        0.08,
        r"uniform $f_{\rm esc,loc}$ leaves halo term unchanged",
        transform=ax_top.transAxes,
        fontsize=7.2,
        color="0.25",
    )

    for f_loc in LOCAL_FESC_VALUES:
        color = LOCAL_FESC_COLORS[f_loc]
        ax_bot.errorbar(
            x[ok],
            f_loc * halo_mean[ok],
            yerr=f_loc * halo_sem[ok],
            color=color,
            lw=1.15,
            elinewidth=0.55,
            capsize=1.4,
            errorevery=2,
            label=rf"$f_{{\rm esc,loc}}={f_loc:g}$",
        )

    for ax in (ax_top, ax_bot):
        ax.set_xscale("log")
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, which="major", color="0.84", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)

    ax_top.set_ylabel(r"$\langle f_{\rm esc,halo}\rangle$")
    ax_bot.set_ylabel(r"$\langle f_{\rm esc,total}\rangle$")
    ax_bot.set_xlabel(r"$M_\star/M_\odot$")
    ax_top.legend(loc="upper left", handlelength=1.8)
    ax_bot.legend(loc="upper left", ncol=2, handlelength=1.6)

    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.12, top=0.97)
    out = OUT_DIR / "fig11_local_escape_fraction_sensitivity.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    plot_fesc_mass_ridges(force=False)
    plot_fesc_estimator_residuals(force=False)
    plot_fesc_mstar_driver_maps(force=False)
    plot_fesc_mstar_driver_evolution(force=False)
    plot_local_escape_fraction_sensitivity(force=False)


if __name__ == "__main__":
    main()
