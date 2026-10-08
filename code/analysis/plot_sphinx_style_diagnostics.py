#!/usr/bin/env python3
"""
SPHINX-style cumulative escape-fraction diagnostics for Lumina catalogs.

Each threshold panel combines the bin-integrated escape fraction,
L_esc/L_int, for one galaxy or halo property with the cumulative intrinsic and
escaped LyC photon budgets. The background shows the intrinsic-LyC-weighted
2D distribution in escape fraction and the selected property.
The plotting language intentionally follows compact appendix figures in
simulation papers: small multiples, restrained colors, twin cumulative axis,
and no decorative effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "sphinx_style_threshold_stats_no086_v1.npz"
YEH_DRIVER_SNAP_CACHE_DIR = CACHE_DIR / "fesc_mstar_yeh_driver_snap_v1"
LEGACY_CACHES = (
    CACHE_DIR / "sphinx_style_threshold_stats_v12.npz",
    CACHE_DIR / "sphinx_style_threshold_stats_v11.npz",
    CACHE_DIR / "sphinx_style_threshold_stats_v10.npz",
    CACHE_DIR / "sphinx_style_threshold_stats_v8.npz",
    CACHE_DIR / "sphinx_style_threshold_stats_v6.npz",
    CACHE_DIR / "sphinx_style_threshold_stats_v5.npz",
    CACHE_DIR / "sphinx_style_threshold_stats_v4.npz",
    CACHE_DIR / "sphinx_style_threshold_stats_v3.npz",
)

F_ESC_CLOUD = 0.18
SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 111, 116, 121)
# 126/136 deliberately excluded: both are on the still-provisional z<4.75
# branch (Flagship_below_z_4p75_new) with an active low-mass-halo backfill in
# progress (see lyc-paper-status memory). Confirmed 2026-07-24: snap136's
# merged catalog is missing 1.61M already-computed halos vs its own partials,
# and both 126 and 136 show a budget-median M_halo dip inconsistent with the
# handover trend -- add back once that backfill completes, matching how the
# rest of the paper treats this branch.
CHUNK_SIZE = 750_000
FOF_SCAN_STEP = 20_000
FULL_SUBHALO_ARRAY_MAX_BYTES = 10 * 1024**3
STAR_MATCH_CHUNK = 5_000_000
FOF_REBUILD_STAR_SPAN = 8_000_000
FOF_REBUILD_MAX_GID_WIDTH = 200_000
MIN_BIN_COUNT = 35
SOLAR_Z = 0.0127
MSUN_G = 1.98847e33
KPC_CM = 3.0856775814913673e21
M_PROTON_G = 1.67262192369e-24
SUBHALO_PROPERTY_KEYS = {"reff"}

FESC_HIST_YMIN = 1.0e-5
FESC_HIST_YMAX = 0.30
FESC_PLOT_YMIN = 1.0e-2
FESC_PLOT_YMAX = 0.24
LOGF_EDGES = np.linspace(np.log10(FESC_HIST_YMIN), np.log10(FESC_HIST_YMAX), 101)
LOGF_CENTERS = 0.5 * (LOGF_EDGES[:-1] + LOGF_EDGES[1:])

BLUE = "#1f5fbf"
RED = "#d9483b"
PURPLE = "#8c2d8f"
BLACK = "#111111"
GRAY = "#8a8a8a"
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


@dataclass(frozen=True)
class PropertySpec:
    key: str
    label: str
    cache_label: str
    edges: np.ndarray


PROPERTIES = (
    PropertySpec(
        "mhalo",
        r"$M_{\rm halo}/M_\odot$",
        r"$M_{\rm halo}$",
        np.linspace(7.0, 13.2, 63),
    ),
    PropertySpec(
        "mstar",
        r"$M_\star/M_\odot$",
        r"$M_\star$",
        np.linspace(4.0, 11.2, 73),
    ),
    PropertySpec(
        "sfr",
        r"${\rm SFR}/(M_\odot\,{\rm yr}^{-1})$",
        r"${\rm SFR}$",
        np.linspace(-4.0, 3.0, 71),
    ),
    PropertySpec(
        "ssfr200",
        r"${\rm sSFR}/{\rm Gyr}^{-1}$",
        r"${\rm sSFR}$",
        np.linspace(-3.5, 2.3, 59),
    ),
    PropertySpec(
        "sigma_gas_vir",
        r"$M_{\rm gas}/(\pi R_{\rm vir}^2)\;(M_\odot\,{\rm pkpc}^{-2})$",
        r"$M_{\rm gas}/\pi R_{\rm vir}^2$",
        np.linspace(5.0, 11.5, 66),
    ),
    PropertySpec(
        "sigma_star_vir",
        r"$M_\star/(\pi R_{\rm vir}^2)\;(M_\odot\,{\rm pkpc}^{-2})$",
        r"$M_\star/\pi R_{\rm vir}^2$",
        np.linspace(4.5, 12.0, 76),
    ),
    PropertySpec(
        "rvir",
        r"$R_{\rm vir}/{\rm pkpc}$",
        r"$R_{\rm vir}$",
        np.linspace(-0.5, 2.3, 57),
    ),
    PropertySpec(
        "reff",
        r"$R_{\rm eff}/{\rm pkpc}$",
        r"$R_{\rm eff}$",
        np.linspace(-1.2, 1.1, 47),
    ),
    PropertySpec(
        "ngas_mean",
        r"$\langle n_{\rm gas}\rangle_V/{\rm cm}^{-3}$",
        r"$\langle n_{\rm gas}\rangle_V$",
        np.linspace(-3.5, 0.5, 81),
    ),
    PropertySpec(
        "zstar_lyc",
        r"$\langle Z_\star\rangle_{\dot N_{\rm int}}/Z_\odot$",
        r"$\langle Z_\star\rangle_{\dot N_{\rm int}}$",
        np.linspace(-4.0, 1.2, 53),
    ),
)

PLOT_XLIM_LOG = {
    "mhalo": (8.0, 13.0),
    "mstar": (6.0, 11.2),
    "sfr": (-3.0, 3.0),
    "ssfr200": (-1.0, 1.5),
    "sigma_gas_vir": (6.0, 7.8),
    "sigma_star_vir": (4.5, 7.5),
    "rvir": (0.0, 2.0),
    "reff": (-1.0, 1.0),
    "ngas_mean": (-3.0, 0.0),
    "zstar_lyc": (-4.0, 1.0),
}

REDSHIFT_GROUPS = (
    ("z=15-11", 11.0, 16.0),
    ("z=11-9", 9.0, 11.0),
    ("z=9-8", 8.0, 9.0),
    ("z=8-7", 6.9, 8.0),
    ("z=7-6", 6.0, 6.9),
    ("z=6-5", 4.5, 6.0),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.3,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.85,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3.6,
            "ytick.major.size": 3.6,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "legend.frameon": False,
            "savefig.dpi": 280,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def parttype4_path(snap: int) -> Path | None:
    pipeline_dir = ROOT / "code" / "pipeline"
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from config import get_simpath

    candidates = [
        Path(get_simpath(snap)) / "PartType4" / f"PartType4_{snap:03d}.hdf5",
        Path("/orcd/data/mvogelsb/001/Lumina/500cMpc_new_subfind_above_z_4p75")
        / "PartType4"
        / f"PartType4_{snap:03d}.hdf5",
        Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output")
        / "PartType4"
        / f"PartType4_{snap:03d}.hdf5",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def simpath_for_snap(snap: int) -> Path:
    pipeline_dir = ROOT / "code" / "pipeline"
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from config import get_simpath

    return Path(get_simpath(snap))


def snapshot_path(snap: int) -> Path:
    return simpath_for_snap(snap) / f"snap_{snap:03d}.hdf5"


def fof_path(snap: int) -> Path:
    return simpath_for_snap(snap) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def coord_scalars(snap: int) -> tuple[float, float, float]:
    with h5py.File(snapshot_path(snap), "r") as fs:
        box_code = float(fs["Header"].attrs["BoxSize"])
        a = float(fs["Header"].attrs["Time"])
        h = float(fs["Parameters"].attrs["HubbleParam"])
        int_scale = float(fs["Header"].attrs.get("IntToCoordFactor", box_code / (2**32)))
    return box_code, a / h, int_scale


def group_star_span(
    len_ds: h5py.Dataset,
    off_ds: h5py.Dataset,
    gid0: int,
    gid1: int,
) -> int:
    lens = np.asarray(len_ds[gid0:gid1, 4], dtype=np.int64)
    if lens.size == 0 or not np.any(lens > 0):
        return 0
    offsets = np.asarray(off_ds[gid0:gid1, 4], dtype=np.int64)
    nonzero = lens > 0
    return int(np.max(offsets[nonzero] + lens[nonzero]) - np.min(offsets[nonzero]))


def choose_gid_window(
    len_ds: h5py.Dataset,
    off_ds: h5py.Dataset,
    gid0: int,
    gid_stop: int,
) -> int:
    remaining = gid_stop - gid0
    if remaining <= 1:
        return gid_stop

    max_width = min(FOF_REBUILD_MAX_GID_WIDTH, remaining)
    width = min(1024, max_width)
    span = group_star_span(len_ds, off_ds, gid0, gid0 + width)
    if width == 1 or span > FOF_REBUILD_STAR_SPAN:
        if width == 1:
            return gid0 + 1
        lo = 1
        hi = width
    else:
        lo = width
        while width < max_width and span <= FOF_REBUILD_STAR_SPAN:
            lo = width
            width = min(width * 2, max_width)
            span = group_star_span(len_ds, off_ds, gid0, gid0 + width)
        if span <= FOF_REBUILD_STAR_SPAN:
            return gid0 + width
        hi = width

    while lo + 1 < hi:
        mid = (lo + hi) // 2
        span = group_star_span(len_ds, off_ds, gid0, gid0 + mid)
        if span <= FOF_REBUILD_STAR_SPAN:
            lo = mid
        else:
            hi = mid
    return gid0 + max(1, lo)


def weighted_quantiles_from_hist(y_centers: np.ndarray, hist: np.ndarray) -> np.ndarray:
    out = np.full((hist.shape[0], 3), np.nan)
    for i, row in enumerate(hist):
        n = float(np.sum(row))
        if n < MIN_BIN_COUNT:
            continue
        cdf = np.cumsum(row) / n
        out[i] = np.interp([0.16, 0.50, 0.84], cdf, y_centers)
    return out


def read_property_logs(
    f: h5py.File,
    start: int,
    stop: int,
    h: float,
    z: float,
) -> dict[str, np.ndarray]:
    mass_unit = 1.0e10 / h
    mhalo = np.asarray(f["M_200"][start:stop], dtype=np.float64) * mass_unit
    mstar = np.asarray(f["M_stars"][start:stop], dtype=np.float64) * mass_unit
    mgas = np.asarray(f["M_gas"][start:stop], dtype=np.float64) * mass_unit
    rvir = np.asarray(f["R_200"][start:stop], dtype=np.float64) / h / (1.0 + z)
    sfr = np.asarray(f["SFR_200"][start:stop], dtype=np.float64)
    ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
    rvir_cm = rvir * KPC_CM
    volume_cm3 = (4.0 / 3.0) * np.pi * rvir_cm**3
    ngas_mean = np.divide(
        mgas * MSUN_G,
        volume_cm3 * M_PROTON_G,
        out=np.full_like(mgas, np.nan),
        where=volume_cm3 > 0.0,
    )
    area_vir = np.pi * rvir**2
    sigma_gas_vir = np.divide(
        mgas,
        area_vir,
        out=np.full_like(mgas, np.nan),
        where=area_vir > 0.0,
    )
    sigma_star_vir = np.divide(
        mstar,
        area_vir,
        out=np.full_like(mstar, np.nan),
        where=area_vir > 0.0,
    )

    out = {
        "mhalo": np.full_like(mhalo, np.nan, dtype=np.float64),
        "mstar": np.full_like(mstar, np.nan, dtype=np.float64),
        "ndot": np.full_like(ndot, np.nan, dtype=np.float64),
        "sfr": np.full_like(sfr, np.nan, dtype=np.float64),
        "ssfr200": np.full_like(sfr, np.nan, dtype=np.float64),
        "sigma_gas_vir": np.full_like(sigma_gas_vir, np.nan, dtype=np.float64),
        "sigma_star_vir": np.full_like(sigma_star_vir, np.nan, dtype=np.float64),
        "rvir": np.full_like(rvir, np.nan, dtype=np.float64),
        "ngas_mean": np.full_like(ngas_mean, np.nan, dtype=np.float64),
    }
    for key, arr in (
        ("mhalo", mhalo),
        ("mstar", mstar),
        ("ndot", ndot),
        ("sfr", sfr),
        ("sigma_gas_vir", sigma_gas_vir),
        ("sigma_star_vir", sigma_star_vir),
        ("rvir", rvir),
        ("ngas_mean", ngas_mean),
    ):
        ok = np.isfinite(arr) & (arr > 0)
        out[key][ok] = np.log10(arr[ok])
    ok_ssfr = np.isfinite(sfr) & np.isfinite(mstar) & (sfr > 0) & (mstar > 0)
    out["ssfr200"][ok_ssfr] = np.log10(sfr[ok_ssfr] / mstar[ok_ssfr] * 1.0e9)
    return out


def read_subhalo_property_logs(
    f: h5py.File,
    fof_handle: h5py.File | None,
    start: int,
    stop: int,
    h: float,
    z: float,
) -> dict[str, np.ndarray]:
    n = stop - start
    out = {
        "sigma_gas_gal": np.full(n, np.nan, dtype=np.float64),
        "sigma_star_gal": np.full(n, np.nan, dtype=np.float64),
        "reff": np.full(n, np.nan, dtype=np.float64),
    }
    if fof_handle is None or "Subhalo" not in fof_handle or "subhalo_id" not in f:
        return out

    sub = fof_handle["Subhalo"]
    required = ("SubhaloMassInRadType", "SubhaloHalfmassRadType")
    if any(name not in sub for name in required):
        return out

    subhalo_id = np.asarray(f["subhalo_id"][start:stop], dtype=np.int64)
    n_sub = int(sub["SubhaloMassInRadType"].shape[0])
    valid = (subhalo_id >= 0) & (subhalo_id < n_sub)
    if not np.any(valid):
        return out

    sid = subhalo_id[valid]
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

    mass_parts: list[np.ndarray] = []
    reff_parts: list[np.ndarray] = []
    breaks = np.flatnonzero(np.diff(read_sid) > 500_000) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, read_sid.size]
    for lo_i, hi_i in zip(starts, ends):
        seg = read_sid[lo_i:hi_i]
        lo = int(seg[0])
        hi = int(seg[-1]) + 1
        local = seg - lo
        mass_block = np.asarray(sub["SubhaloMassInRadType"][lo:hi], dtype=np.float64)
        reff_block = np.asarray(sub["SubhaloHalfmassRadType"][lo:hi, 4], dtype=np.float64)
        mass_parts.append(mass_block[local][:, [0, 4]])
        reff_parts.append(reff_block[local])

    mass_cols = np.concatenate(mass_parts, axis=0)
    reff = np.concatenate(reff_parts).astype(np.float64) / h / (1.0 + z)
    if unsort is not None:
        mass_cols = mass_cols[unsort]
        reff = reff[unsort]

    mass_unit = 1.0e10 / h
    mgas_gal = mass_cols[:, 0] * mass_unit
    mstar_gal = mass_cols[:, 1] * mass_unit
    sigma_gas = np.divide(
        mgas_gal,
        np.pi * reff**2,
        out=np.full_like(mgas_gal, np.nan),
        where=reff > 0.0,
    )
    sigma_star = np.divide(
        mstar_gal,
        np.pi * reff**2,
        out=np.full_like(mstar_gal, np.nan),
        where=reff > 0.0,
    )

    for key, arr in (("sigma_gas_gal", sigma_gas), ("sigma_star_gal", sigma_star), ("reff", reff)):
        ok = np.isfinite(arr) & (arr > 0.0)
        local_out = out[key]
        local_out[valid_idx[ok]] = np.log10(arr[ok])
        out[key] = local_out
    return out


def yeh_driver_snap_cache_path(snap: int) -> Path:
    return YEH_DRIVER_SNAP_CACHE_DIR / f"snap{snap:03d}.npz"


def load_subhalo_proxy_maps(snap: int) -> dict[str, np.ndarray] | None:
    path = yeh_driver_snap_cache_path(snap)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        proxy: dict[str, np.ndarray] = {
            "mstar_edges": np.asarray(data["mstar_edges"], dtype=np.float64),
            "fesc_edges": np.asarray(data["fesc_edges"], dtype=np.float64),
        }
        for key in SUBHALO_PROPERTY_KEYS:
            sum_key = f"{key}_sumlog2d"
            count_key = f"{key}_count2d"
            if sum_key not in data or count_key not in data:
                continue
            summed = np.asarray(data[sum_key], dtype=np.float64)
            count = np.asarray(data[count_key], dtype=np.float64)
            proxy[key] = np.divide(
                summed,
                count,
                out=np.full_like(summed, np.nan, dtype=np.float64),
                where=count > 0.0,
            )
    return proxy


def read_subhalo_proxy_logs(
    f: h5py.File,
    start: int,
    stop: int,
    h: float,
    proxy: dict[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    n = stop - start
    out = {key: np.full(n, np.nan, dtype=np.float64) for key in SUBHALO_PROPERTY_KEYS}
    if proxy is None or "mstar_edges" not in proxy or "fesc_edges" not in proxy:
        return out

    mass_unit = 1.0e10 / h
    mstar = np.asarray(f["M_stars"][start:stop], dtype=np.float64) * mass_unit
    fesc_raw = np.clip(np.asarray(f["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
    m_edges = proxy["mstar_edges"]
    f_edges = proxy["fesc_edges"]
    valid = (
        np.isfinite(mstar)
        & (mstar >= m_edges[0])
        & (mstar <= m_edges[-1])
        & np.isfinite(fesc_raw)
        & (fesc_raw >= f_edges[0])
        & (fesc_raw <= f_edges[-1])
    )
    if not np.any(valid):
        return out

    m_bin = np.searchsorted(m_edges, mstar[valid], side="right") - 1
    f_bin = np.searchsorted(f_edges, fesc_raw[valid], side="right") - 1
    m_bin = np.clip(m_bin, 0, len(m_edges) - 2)
    f_bin = np.clip(f_bin, 0, len(f_edges) - 2)
    valid_idx = np.flatnonzero(valid)
    for key in SUBHALO_PROPERTY_KEYS:
        if key not in proxy:
            continue
        vals = proxy[key][m_bin, f_bin]
        ok = np.isfinite(vals)
        local = out[key]
        local[valid_idx[ok]] = vals[ok]
        out[key] = local
    return out


def add_exact_subhalo_property_histograms(
    payload: dict[str, np.ndarray],
    snap: int,
    props: tuple[PropertySpec, ...],
) -> None:
    if not props:
        return

    dtm_path = catalog_path(snap)
    fpath = fof_path(snap)
    if not fpath.exists():
        print(f"  [skip exact subhalo props] snap{snap:03d}: missing {fpath}", flush=True)
        return

    print(f"  [read exact subhalo props] {fpath}", flush=True)
    with h5py.File(dtm_path, "r", rdcc_nbytes=256 * 1024 * 1024) as fd, h5py.File(
        fpath, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as fof_handle:
        if "subhalo_id" not in fd or "Subhalo" not in fof_handle:
            return
        sub = fof_handle["Subhalo"]
        required = ("SubhaloMassInRadType", "SubhaloHalfmassRadType")
        if any(name not in sub for name in required):
            return

        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_sub = int(sub["SubhaloMassInRadType"].shape[0])

        subhalo_id_all = np.asarray(fd["subhalo_id"][:], dtype=np.int64)
        valid_sid = (subhalo_id_all >= 0) & (subhalo_id_all < n_sub)
        valid_idx = np.flatnonzero(valid_sid)
        sid = subhalo_id_all[valid_sid]
        if sid.size == 0:
            return

        # Ndot_int/f_esc must be pulled from the dtm catalog in the catalog's own
        # row order: valid_idx is ascending immediately after flatnonzero, so a
        # cat_lo:cat_hi window safely bounds each chunk. Do that read here, once,
        # before any SID-based reordering below -- the two loops further down
        # re-chunk by SID order for the FOF-side lookups, and a chunk of
        # SID-sorted indices is not row-contiguous, so slicing Ndot_int by
        # cat_lo:cat_hi against *that* order can miss the true row (or go out of
        # bounds, as it did once resorted). Carry these through the same
        # permutation as sid/valid_idx instead of re-touching the file per chunk.
        ndot_row = np.empty(valid_idx.size, dtype=np.float64)
        fesc_row = np.empty(valid_idx.size, dtype=np.float64)
        for sel0 in range(0, valid_idx.size, CHUNK_SIZE):
            sel1 = min(sel0 + CHUNK_SIZE, valid_idx.size)
            halo_idx = valid_idx[sel0:sel1]
            cat_lo = int(halo_idx[0])
            cat_hi = int(halo_idx[-1]) + 1
            cat_pos = halo_idx - cat_lo
            ndot_row[sel0:sel1] = np.asarray(fd["Ndot_int"][cat_lo:cat_hi], dtype=np.float64)[cat_pos]
            fesc_row[sel0:sel1] = F_ESC_CLOUD * np.asarray(fd["f_esc"][cat_lo:cat_hi], dtype=np.float64)[cat_pos]

        if sid.size > 1 and not np.all(sid[1:] >= sid[:-1]):
            order = np.argsort(sid)
            sid = sid[order]
            valid_idx = valid_idx[order]
            ndot_row = ndot_row[order]
            fesc_row = fesc_row[order]

        wanted = {prop.key for prop in props}
        full_array_bytes = n_sub * 7 * np.dtype(np.float32).itemsize
        if full_array_bytes <= FULL_SUBHALO_ARRAY_MAX_BYTES:
            print(
                f"    exact subhalo snap{snap:03d}: loading full Subhalo arrays "
                f"({full_array_bytes / 1024**3:.1f} GiB float32)",
                flush=True,
            )
            mass_in_rad_all = np.asarray(sub["SubhaloMassInRadType"][:], dtype=np.float32)
            reff_all = np.asarray(sub["SubhaloHalfmassRadType"][:, 4], dtype=np.float32)

            processed = 0
            next_report = 1_000_000
            for sel0 in range(0, sid.size, CHUNK_SIZE):
                sel1 = min(sel0 + CHUNK_SIZE, sid.size)
                processed += sel1 - sel0
                if processed >= next_report:
                    print(f"    exact subhalo snap{snap:03d}: {processed:,}/{sid.size:,}", flush=True)
                    next_report += 1_000_000

                sid_batch = sid[sel0:sel1]

                ndot = ndot_row[sel0:sel1]
                fesc = fesc_row[sel0:sel1]
                valid = np.isfinite(ndot) & (ndot > 0.0) & np.isfinite(fesc) & (fesc >= 0.0)
                if not np.any(valid):
                    continue

                reff = np.asarray(reff_all[sid_batch], dtype=np.float64) / h / (1.0 + z)
                log_values: dict[str, np.ndarray] = {}
                if "reff" in wanted:
                    log_values["reff"] = np.full_like(reff, np.nan, dtype=np.float64)
                    ok = np.isfinite(reff) & (reff > 0.0)
                    log_values["reff"][ok] = np.log10(reff[ok])

                if "sigma_gas_gal" in wanted:
                    mgas_gal = np.asarray(mass_in_rad_all[sid_batch, 0], dtype=np.float64) * mass_unit
                    sigma_gas = np.divide(
                        mgas_gal,
                        np.pi * reff**2,
                        out=np.full_like(mgas_gal, np.nan),
                        where=reff > 0.0,
                    )
                    log_values["sigma_gas_gal"] = np.full_like(sigma_gas, np.nan, dtype=np.float64)
                    ok = np.isfinite(sigma_gas) & (sigma_gas > 0.0)
                    log_values["sigma_gas_gal"][ok] = np.log10(sigma_gas[ok])

                if "sigma_star_gal" in wanted:
                    mstar_gal = np.asarray(mass_in_rad_all[sid_batch, 4], dtype=np.float64) * mass_unit
                    sigma_star = np.divide(
                        mstar_gal,
                        np.pi * reff**2,
                        out=np.full_like(mstar_gal, np.nan),
                        where=reff > 0.0,
                    )
                    log_values["sigma_star_gal"] = np.full_like(sigma_star, np.nan, dtype=np.float64)
                    ok = np.isfinite(sigma_star) & (sigma_star > 0.0)
                    log_values["sigma_star_gal"][ok] = np.log10(sigma_star[ok])

                fesc_for_hist = np.clip(fesc, FESC_HIST_YMIN, FESC_HIST_YMAX)
                logf = np.full_like(fesc, np.nan, dtype=np.float64)
                logf[valid] = np.log10(fesc_for_hist[valid])
                escaped = ndot * np.clip(fesc, 0.0, None)

                for prop in props:
                    x = log_values.get(prop.key)
                    if x is None:
                        continue
                    add_property_histograms(
                        payload,
                        f"snap{snap:03d}_{prop.key}",
                        prop,
                        x,
                        logf,
                        ndot,
                        escaped,
                        fesc,
                        valid,
                    )
            return

        sid_bins = sid // FOF_SCAN_STEP
        breaks = np.flatnonzero(np.diff(sid_bins)) + 1
        group_starts = np.r_[0, breaks]
        group_ends = np.r_[breaks, sid.size]
        processed = 0
        next_report = 500_000

        for sel0, sel1 in zip(group_starts, group_ends):
            fof_start = int(sid_bins[sel0] * FOF_SCAN_STEP)
            fof_stop = min(fof_start + FOF_SCAN_STEP, n_sub)
            processed += sel1 - sel0
            if processed >= next_report:
                print(f"    exact subhalo snap{snap:03d}: {processed:,}/{sid.size:,}", flush=True)
                next_report += 500_000

            local_sub = sid[sel0:sel1] - fof_start

            ndot = ndot_row[sel0:sel1]
            fesc = fesc_row[sel0:sel1]
            valid = np.isfinite(ndot) & (ndot > 0.0) & np.isfinite(fesc) & (fesc >= 0.0)
            if not np.any(valid):
                continue

            gas_mass_block = np.asarray(sub["SubhaloMassInRadType"][fof_start:fof_stop, 0], dtype=np.float64)
            star_mass_block = np.asarray(sub["SubhaloMassInRadType"][fof_start:fof_stop, 4], dtype=np.float64)
            reff_block = np.asarray(sub["SubhaloHalfmassRadType"][fof_start:fof_stop, 4], dtype=np.float64)
            reff = reff_block[local_sub] / h / (1.0 + z)

            log_values: dict[str, np.ndarray] = {}
            if "reff" in wanted:
                log_values["reff"] = np.full_like(reff, np.nan, dtype=np.float64)
                ok = np.isfinite(reff) & (reff > 0.0)
                log_values["reff"][ok] = np.log10(reff[ok])

            if "sigma_gas_gal" in wanted or "sigma_star_gal" in wanted:
                if "sigma_gas_gal" in wanted:
                    mgas_gal = gas_mass_block[local_sub] * mass_unit
                    sigma_gas = np.divide(
                        mgas_gal,
                        np.pi * reff**2,
                        out=np.full_like(mgas_gal, np.nan),
                        where=reff > 0.0,
                    )
                    log_values["sigma_gas_gal"] = np.full_like(sigma_gas, np.nan, dtype=np.float64)
                    ok = np.isfinite(sigma_gas) & (sigma_gas > 0.0)
                    log_values["sigma_gas_gal"][ok] = np.log10(sigma_gas[ok])

                if "sigma_star_gal" in wanted:
                    mstar_gal = star_mass_block[local_sub] * mass_unit
                    sigma_star = np.divide(
                        mstar_gal,
                        np.pi * reff**2,
                        out=np.full_like(mstar_gal, np.nan),
                        where=reff > 0.0,
                    )
                    log_values["sigma_star_gal"] = np.full_like(sigma_star, np.nan, dtype=np.float64)
                    ok = np.isfinite(sigma_star) & (sigma_star > 0.0)
                    log_values["sigma_star_gal"][ok] = np.log10(sigma_star[ok])

            fesc_for_hist = np.clip(fesc, FESC_HIST_YMIN, FESC_HIST_YMAX)
            logf = np.full_like(fesc, np.nan, dtype=np.float64)
            logf[valid] = np.log10(fesc_for_hist[valid])
            escaped = ndot * np.clip(fesc, 0.0, None)

            for prop in props:
                x = log_values.get(prop.key)
                if x is None:
                    continue
                add_property_histograms(
                    payload,
                    f"snap{snap:03d}_{prop.key}",
                    prop,
                    x,
                    logf,
                    ndot,
                    escaped,
                    fesc,
                    valid,
                )


def lyc_weighted_stellar_metallicity_log_from_group_offsets(
    f: h5py.File,
    snap: int,
) -> np.ndarray:
    n_halo = int(f["Ndot_int"].shape[0])
    out = np.full(n_halo, np.nan, dtype=np.float64)
    required = ("gid", "stars/gid", "stars/offset", "stars/Ndot_int")
    if any(key not in f for key in required):
        return out

    pt4_path = parttype4_path(snap)
    fof = fof_path(snap)
    snap_file = snapshot_path(snap)
    if pt4_path is None or not fof.exists() or not snap_file.exists():
        print(f"  [skip metallicity] snap{snap:03d}: missing FoF/snapshot/PartType4 fallback inputs", flush=True)
        return out

    box_code, a_over_h, int_scale = coord_scalars(snap)
    box_phys_kpc = box_code * a_over_h
    coord_factor = int_scale * a_over_h

    cat_gids = np.asarray(f["stars/gid"][:], dtype=np.int64)
    main_gids = np.asarray(f["gid"][:], dtype=np.int64)
    if cat_gids.shape != main_gids.shape or not np.array_equal(cat_gids, main_gids):
        print(f"  [skip metallicity] snap{snap:03d}: stars/gid not aligned with gid", flush=True)
        return out

    source_offsets = np.asarray(f["stars/offset"][:], dtype=np.int64)
    source_total = int(source_offsets[-1])
    if source_total == 0:
        return out

    print(
        f"  [metallicity-fof] snap{snap:03d}: rebuilding Z_star from FoF offsets "
        f"for {n_halo:,} halos / {source_total:,} source stars",
        flush=True,
    )

    with h5py.File(fof, "r", rdcc_nbytes=256 * 1024 * 1024) as fg, h5py.File(
        pt4_path, "r", rdcc_nbytes=512 * 1024 * 1024
    ) as pt4:
        len_ds = fg["Group/GroupLenType"]
        off_ds = fg["Group/GroupOffsetType"]
        pos_ds = fg["Group/GroupPos"]
        r200_ds = fg["Group/Group_R_Crit200"]
        coord_ds = pt4["IntCoordinates"]
        aform_ds = pt4["GFM_StellarFormationTime"]
        z_ds = pt4["GFM_Metallicity"]

        cat_pos = 0
        last_report = 0
        gid_stop = int(cat_gids[-1]) + 1
        while cat_pos < n_halo:
            gid0 = int(cat_gids[cat_pos])
            gid1 = choose_gid_window(len_ds, off_ds, gid0, gid_stop)
            cat_stop = int(np.searchsorted(cat_gids, gid1, side="left"))
            if cat_stop <= cat_pos:
                cat_stop = cat_pos + 1
                gid1 = int(cat_gids[cat_stop - 1]) + 1

            group_lens = np.asarray(len_ds[gid0:gid1, 4], dtype=np.int64)
            group_offsets = np.asarray(off_ds[gid0:gid1, 4], dtype=np.int64)
            source_start = int(source_offsets[cat_pos])
            source_stop = int(source_offsets[cat_stop])
            source_count = source_stop - source_start

            if source_count == 0 or group_lens.size == 0 or not np.any(group_lens > 0):
                cat_pos = cat_stop
                continue

            nonzero = group_lens > 0
            star_min = int(np.min(group_offsets[nonzero]))
            star_max = int(np.max(group_offsets[nonzero] + group_lens[nonzero]))
            star_span = star_max - star_min

            star_idx = np.arange(star_min, star_max, dtype=np.int64)
            group_end = group_offsets + group_lens
            owner = np.searchsorted(group_offsets, star_idx, side="right") - 1
            if owner.size == 0:
                cat_pos = cat_stop
                continue
            owner_safe = np.minimum(owner, group_lens.size - 1)
            owned = (owner >= 0) & (owner < group_lens.size) & (star_idx < group_end[owner_safe])
            selected_local = np.zeros(group_lens.size, dtype=bool)
            selected_local[(cat_gids[cat_pos:cat_stop] - gid0).astype(np.int64)] = True

            aform = np.asarray(aform_ds[star_min:star_max])
            candidate = owned & selected_local[owner_safe] & (aform > 0.0)
            if not np.any(candidate):
                if source_count != 0:
                    raise RuntimeError(
                        f"snap{snap:03d} metallicity rebuild mismatch for gids {gid0}:{gid1}: "
                        f"catalog has {source_count} source stars, reconstructed 0"
                    )
                cat_pos = cat_stop
                continue

            owner_c = owner_safe[candidate]
            coord_window = np.asarray(coord_ds[star_min:star_max])
            z_window = np.asarray(z_ds[star_min:star_max], dtype=np.float64)
            coords = coord_window[candidate].astype(np.float64) * coord_factor
            centers = (np.asarray(pos_ds[gid0:gid1]) % box_code) * a_over_h
            r200 = np.asarray(r200_ds[gid0:gid1], dtype=np.float64) * a_over_h
            dr = coords - centers[owner_c]
            dr -= box_phys_kpc * np.round(dr / box_phys_kpc)
            in_r200 = np.linalg.norm(dr, axis=1) < r200[owner_c]
            z_selected = z_window[candidate][in_r200]

            if z_selected.size != source_count:
                raise RuntimeError(
                    f"snap{snap:03d} metallicity rebuild mismatch for gids {gid0}:{gid1}: "
                    f"catalog source stars={source_count:,}, reconstructed={z_selected.size:,}, "
                    f"raw star span={star_span:,}"
                )

            weights = np.asarray(f["stars/Ndot_int"][source_start:source_stop], dtype=np.float64)
            good = np.isfinite(weights) & (weights > 0.0) & np.isfinite(z_selected) & (z_selected > 0.0)
            weights = np.where(good, weights, 0.0)
            weighted_z = np.where(good, weights * z_selected, 0.0)

            counts = np.diff(source_offsets[cat_pos : cat_stop + 1]).astype(np.int64)
            local_offsets = np.zeros(counts.size + 1, dtype=np.int64)
            np.cumsum(counts, out=local_offsets[1:])
            has_sources = counts > 0
            starts = local_offsets[:-1][has_sources]
            sum_w = np.zeros(counts.size, dtype=np.float64)
            sum_wz = np.zeros(counts.size, dtype=np.float64)
            if starts.size:
                sum_w[has_sources] = np.add.reduceat(weights, starts)
                sum_wz[has_sources] = np.add.reduceat(weighted_z, starts)
            z_lyc = np.divide(
                sum_wz,
                sum_w,
                out=np.full(counts.size, np.nan, dtype=np.float64),
                where=sum_w > 0.0,
            )
            z_solar = z_lyc / SOLAR_Z
            ok = np.isfinite(z_solar) & (z_solar > 0.0)
            out_chunk = out[cat_pos:cat_stop]
            out_chunk[ok] = np.log10(z_solar[ok])
            out[cat_pos:cat_stop] = out_chunk

            cat_pos = cat_stop
            if cat_pos - last_report >= 1_000_000 or cat_pos == n_halo:
                print(
                    f"    metallicity-fof snap{snap:03d}: {cat_pos:,}/{n_halo:,} halos; "
                    f"{source_stop:,}/{source_total:,} source stars",
                    flush=True,
                )
                last_report = cat_pos

    return out


def lyc_weighted_stellar_metallicity_log(
    f: h5py.File,
    snap: int,
) -> np.ndarray:
    n_halo = int(f["Ndot_int"].shape[0])
    out = np.full(n_halo, np.nan, dtype=np.float64)
    if "stars" not in f or "Ndot_int" not in f["stars"]:
        return out
    if "particle_ids" not in f["stars"]:
        return lyc_weighted_stellar_metallicity_log_from_group_offsets(f, snap)

    offsets = np.asarray(f["stars/offset"][:], dtype=np.int64)
    n_particle_id = int(f["stars/particle_ids"].shape[0])
    n_weight = int(f["stars/Ndot_int"].shape[0])
    n_offset = int(offsets[-1]) if offsets.size else 0
    n_source = min(n_particle_id, n_weight, n_offset)
    if n_source == 0 or offsets.size != n_halo + 1:
        return out
    if n_particle_id != n_weight or n_offset != n_source:
        print(
            f"  [metallicity] snap{snap:03d}: using {n_source:,} matched source slots "
            f"(particle_ids={n_particle_id:,}, Ndot_int={n_weight:,}, offset[-1]={n_offset:,})",
            flush=True,
        )
        offsets = np.minimum(offsets, n_source)

    path = parttype4_path(snap)
    if path is None:
        print(f"  [skip metallicity] snap{snap:03d}: missing PartType4", flush=True)
        return out

    print(f"  [metallicity] snap{snap:03d} {path}", flush=True)
    source_ids = np.asarray(f["stars/particle_ids"][:n_source], dtype=np.uint64)
    source_weight = np.asarray(f["stars/Ndot_int"][:n_source], dtype=np.float64)
    ok_weight = np.isfinite(source_weight) & (source_weight > 0.0)
    if not np.any(ok_weight):
        return out

    order = np.argsort(source_ids)
    sorted_ids = source_ids[order]
    source_z = np.full(n_source, np.nan, dtype=np.float32)

    matched = 0
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as pt4:
        if "ParticleIDs" not in pt4 or "GFM_Metallicity" not in pt4:
            print(f"  [skip metallicity] snap{snap:03d}: missing ParticleIDs/GFM_Metallicity", flush=True)
            return out
        star_ids_ds = pt4["ParticleIDs"]
        star_z_ds = pt4["GFM_Metallicity"]
        n_star = int(star_ids_ds.shape[0])
        for start in range(0, n_star, STAR_MATCH_CHUNK):
            stop = min(start + STAR_MATCH_CHUNK, n_star)
            if start and start % (STAR_MATCH_CHUNK * 8) == 0:
                print(f"    metallicity snap{snap:03d}: {start:,}/{n_star:,}; matched {matched:,}/{n_source:,}", flush=True)
            star_ids = np.asarray(star_ids_ds[start:stop], dtype=np.uint64)
            idx = np.searchsorted(sorted_ids, star_ids)
            ok = (idx < n_source) & (sorted_ids[np.clip(idx, 0, n_source - 1)] == star_ids)
            if not np.any(ok):
                continue
            source_idx = order[idx[ok]]
            source_z[source_idx] = np.asarray(star_z_ds[start:stop], dtype=np.float32)[ok]
            matched += int(np.count_nonzero(ok))
            if matched >= n_source:
                break

    valid = ok_weight & np.isfinite(source_z) & (source_z > 0.0)
    if not np.any(valid):
        print(f"  [skip metallicity] snap{snap:03d}: no matched positive-Z sources", flush=True)
        return out

    weighted_z = np.where(valid, source_weight * source_z.astype(np.float64), 0.0)
    weighted = np.where(valid, source_weight, 0.0)
    counts = np.diff(offsets)
    nonempty = counts > 0
    starts = offsets[:-1][nonempty]
    sum_wz = np.zeros(n_halo, dtype=np.float64)
    sum_w = np.zeros(n_halo, dtype=np.float64)
    if starts.size:
        sum_wz[nonempty] = np.add.reduceat(weighted_z, starts)
        sum_w[nonempty] = np.add.reduceat(weighted, starts)

    z_lyc = np.divide(sum_wz, sum_w, out=np.full(n_halo, np.nan, dtype=np.float64), where=sum_w > 0.0)
    z_solar = z_lyc / SOLAR_Z
    ok = np.isfinite(z_solar) & (z_solar > 0.0)
    out[ok] = np.log10(z_solar[ok])
    print(f"  [metallicity] snap{snap:03d}: matched {matched:,}/{n_source:,} source stars", flush=True)
    return out


def initial_payload() -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logf_edges": LOGF_EDGES,
        "logf_centers": LOGF_CENTERS,
        "property_keys": np.asarray([p.key for p in PROPERTIES]),
    }
    for prop in PROPERTIES:
        payload[f"{prop.key}_edges"] = prop.edges
        payload[f"{prop.key}_centers"] = 0.5 * (prop.edges[:-1] + prop.edges[1:])
    return payload


def prop_cache_keys(snap: int, prop: PropertySpec) -> list[str]:
    return [
        f"snap{snap:03d}_{prop.key}_fesc_hist",
        f"snap{snap:03d}_{prop.key}_lum2d_hist",
        f"snap{snap:03d}_{prop.key}_int_hist",
        f"snap{snap:03d}_{prop.key}_esc_hist",
        f"snap{snap:03d}_{prop.key}_w2_hist",
        f"snap{snap:03d}_{prop.key}_wf2_hist",
        f"snap{snap:03d}_{prop.key}_count",
    ]


def snap_cache_keys(snap: int) -> list[str]:
    keys = [f"snap{snap:03d}_z", f"snap{snap:03d}_n_total"]
    for prop in PROPERTIES:
        keys.extend(prop_cache_keys(snap, prop))
    return keys


def copy_keys(payload: dict[str, np.ndarray], source: dict[str, np.ndarray], keys: list[str]) -> bool:
    if any(key not in source for key in keys):
        return False
    for key in keys:
        payload[key] = source[key]
    return True


def write_cache(payload: dict[str, np.ndarray]) -> None:
    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)


def prop_cache_complete(source: dict[str, np.ndarray], snap: int, prop: PropertySpec) -> bool:
    if any(key not in source for key in prop_cache_keys(snap, prop)):
        return False
    if prop.key == "zstar_lyc":
        int_key = f"snap{snap:03d}_{prop.key}_int_hist"
        return float(np.sum(source[int_key])) > 0.0
    return True


def add_property_histograms(
    payload: dict[str, np.ndarray],
    prefix: str,
    prop: PropertySpec,
    x: np.ndarray,
    logf: np.ndarray,
    ndot: np.ndarray,
    escaped: np.ndarray,
    fesc: np.ndarray,
    valid: np.ndarray,
) -> None:
    n_x = len(prop.edges) - 1
    n_y = len(LOGF_CENTERS)
    ok = valid & np.isfinite(x)
    if not np.any(ok):
        return

    x_use = x[ok]
    y_use = logf[ok]
    x_in = (x_use >= prop.edges[0]) & (x_use <= prop.edges[-1])
    y_in = np.isfinite(y_use) & (y_use >= LOGF_EDGES[0]) & (y_use <= LOGF_EDGES[-1])
    keep = x_in & y_in
    if not np.any(keep):
        return

    idx = np.flatnonzero(ok)[keep]
    x_bin = np.searchsorted(prop.edges, x_use[keep], side="right") - 1
    y_bin = np.searchsorted(LOGF_EDGES, y_use[keep], side="right") - 1
    x_bin = np.clip(x_bin, 0, n_x - 1)
    y_bin = np.clip(y_bin, 0, n_y - 1)
    flat = x_bin * n_y + y_bin

    payload[f"{prefix}_fesc_hist"] += np.bincount(flat, minlength=n_x * n_y).reshape(n_x, n_y)
    payload[f"{prefix}_lum2d_hist"] += np.bincount(flat, weights=ndot[idx], minlength=n_x * n_y).reshape(
        n_x, n_y
    )
    payload[f"{prefix}_count"] += np.bincount(x_bin, minlength=n_x).astype(np.float64)
    payload[f"{prefix}_int_hist"] += np.bincount(x_bin, weights=ndot[idx], minlength=n_x)
    payload[f"{prefix}_esc_hist"] += np.bincount(x_bin, weights=escaped[idx], minlength=n_x)
    payload[f"{prefix}_w2_hist"] += np.bincount(x_bin, weights=ndot[idx] ** 2, minlength=n_x)
    payload[f"{prefix}_wf2_hist"] += np.bincount(x_bin, weights=ndot[idx] * fesc[idx] ** 2, minlength=n_x)


def read_snap_into_payload(
    payload: dict[str, np.ndarray],
    snap: int,
    properties: tuple[PropertySpec, ...] | None = None,
) -> None:
        props = PROPERTIES if properties is None else properties
        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            return

        prop_names = ", ".join(prop.key for prop in props) if props else "metadata"
        print(f"[read] snap{snap:03d} {prop_names} {path}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
            z = float(f.attrs["Redshift"])
            h = float(f.attrs["HubbleParam"])
            n_total = int(f["Ndot_int"].shape[0])

            payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)
            payload[f"snap{snap:03d}_n_total"] = np.asarray(n_total, dtype=np.int64)

            for prop in props:
                n_x = len(prop.edges) - 1
                payload[f"snap{snap:03d}_{prop.key}_fesc_hist"] = np.zeros(
                    (n_x, len(LOGF_CENTERS)), dtype=np.float64
                )
                payload[f"snap{snap:03d}_{prop.key}_lum2d_hist"] = np.zeros(
                    (n_x, len(LOGF_CENTERS)), dtype=np.float64
                )
                payload[f"snap{snap:03d}_{prop.key}_int_hist"] = np.zeros(n_x, dtype=np.float64)
                payload[f"snap{snap:03d}_{prop.key}_esc_hist"] = np.zeros(n_x, dtype=np.float64)
                payload[f"snap{snap:03d}_{prop.key}_w2_hist"] = np.zeros(n_x, dtype=np.float64)
                payload[f"snap{snap:03d}_{prop.key}_wf2_hist"] = np.zeros(n_x, dtype=np.float64)
                payload[f"snap{snap:03d}_{prop.key}_count"] = np.zeros(n_x, dtype=np.float64)

            if not props:
                return

            catalog_props = tuple(
                prop for prop in props if prop.key != "zstar_lyc" and prop.key not in SUBHALO_PROPERTY_KEYS
            )
            subhalo_props = tuple(prop for prop in props if prop.key in SUBHALO_PROPERTY_KEYS)

            zstar_log = None
            if any(prop.key == "zstar_lyc" for prop in props):
                try:
                    zstar_log = lyc_weighted_stellar_metallicity_log(f, snap)
                except RuntimeError as exc:
                    # Reconstruction self-consistency check failed (catalog's
                    # source-star bookkeeping doesn't match the raw FoF/star
                    # data) -- a real data problem, not a plotting bug. Don't
                    # let it block the other 5 properties for this snapshot;
                    # zstar_lyc alone is left absent (NaN) here for follow-up.
                    print(f"  [warn] snap{snap:03d} zstar_lyc reconstruction failed: {exc}", flush=True)

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 2) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
                fesc = F_ESC_CLOUD * np.asarray(f["f_esc"][start:stop], dtype=np.float64)
                valid = np.isfinite(ndot) & (ndot > 0) & np.isfinite(fesc) & (fesc >= 0)
                if not np.any(valid):
                    continue

                fesc_for_hist = np.clip(fesc, FESC_HIST_YMIN, FESC_HIST_YMAX)
                logf = np.full_like(fesc, np.nan, dtype=np.float64)
                logf[valid] = np.log10(fesc_for_hist[valid])
                escaped = ndot * np.clip(fesc, 0.0, None)
                prop_logs = read_property_logs(f, start, stop, h, z) if catalog_props else {}

                for prop in props:
                    if prop.key in SUBHALO_PROPERTY_KEYS:
                        continue
                    if prop.key == "zstar_lyc":
                        if zstar_log is None:
                            continue
                        x = zstar_log[start:stop]
                    else:
                        x = prop_logs.get(prop.key)
                        if x is None:
                            continue
                    add_property_histograms(
                        payload,
                        f"snap{snap:03d}_{prop.key}",
                        prop,
                        x,
                        logf,
                        ndot,
                        escaped,
                        fesc,
                        valid,
                    )

        if subhalo_props:
            add_exact_subhalo_property_histograms(payload, snap, subhalo_props)


def build_cache(seed: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    payload = initial_payload()
    for snap in SNAPS:
        snap = int(snap)
        missing_props: list[PropertySpec] = list(PROPERTIES)
        if seed is not None:
            copy_keys(payload, seed, [f"snap{snap:03d}_z", f"snap{snap:03d}_n_total"])
            missing_props = []
            reused = []
            for prop in PROPERTIES:
                if prop_cache_complete(seed, snap, prop) and copy_keys(payload, seed, prop_cache_keys(snap, prop)):
                    reused.append(prop.key)
                else:
                    missing_props.append(prop)
            if reused:
                print(f"[reuse] snap{snap:03d}: {', '.join(reused)}", flush=True)

        needs_metadata = f"snap{snap:03d}_z" not in payload or f"snap{snap:03d}_n_total" not in payload
        if missing_props or needs_metadata:
            read_snap_into_payload(payload, snap, tuple(missing_props))
            write_cache(payload)

    write_cache(payload)
    return payload


def load_stats(force: bool = False) -> dict[str, np.ndarray]:
    seed: dict[str, np.ndarray] | None = None
    if not force and CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        if tuple(np.asarray(payload.get("snaps", []), dtype=int)) == tuple(SNAPS):
            missing = [key for snap in SNAPS for key in snap_cache_keys(int(snap)) if key not in payload]
            if not missing:
                return payload
        seed = payload
        for legacy in LEGACY_CACHES:
            if not legacy.exists():
                continue
            with np.load(legacy, allow_pickle=False) as data:
                for key in data.files:
                    seed.setdefault(key, data[key])
            break
    elif not force:
        for legacy in LEGACY_CACHES:
            if not legacy.exists():
                continue
            with np.load(legacy, allow_pickle=False) as data:
                seed = {key: data[key] for key in data.files}
            break
    return build_cache(seed=seed)


def snaps_in_group(stats: dict[str, np.ndarray], zlo: float, zhi: float) -> list[int]:
    out = []
    for snap in np.asarray(stats["snaps"], dtype=int):
        key = f"snap{snap:03d}_z"
        if key not in stats:
            continue
        z = float(stats[key])
        if zlo <= z < zhi:
            out.append(int(snap))
    return out


def redshift_colormap(stats: dict[str, np.ndarray]) -> tuple[mcolors.Colormap, mcolors.Normalize, dict[int, float], np.ndarray]:
    snaps = [int(snap) for snap in np.asarray(stats["snaps"], dtype=int) if f"snap{int(snap):03d}_z" in stats]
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

    representative = [121, 97, 80, 57, 48, 36, 24]
    if len(z_values) > 7 and all(snap in z_by_snap for snap in representative):
        z_ticks = np.asarray([z_by_snap[snap] for snap in representative], dtype=float)
    else:
        z_ticks = z_values
    return cmap, norm, z_by_snap, np.sort(z_ticks)


def cumulative_above(hist: np.ndarray, total: float | None = None) -> np.ndarray:
    total = float(np.sum(hist)) if total is None else float(total)
    if total <= 0.0:
        return np.full_like(hist, np.nan, dtype=np.float64)
    return np.cumsum(hist[::-1])[::-1] / total


def combine_histograms(
    stats: dict[str, np.ndarray],
    prop: PropertySpec,
    snaps: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shape = (len(prop.edges) - 1, len(LOGF_CENTERS))
    fesc_hist = np.zeros(shape, dtype=np.float64)
    lum2d_hist = np.zeros(shape, dtype=np.float64)
    count = np.zeros(len(prop.edges) - 1, dtype=np.float64)
    int_hist = np.zeros_like(count)
    esc_hist = np.zeros_like(count)
    w2_hist = np.zeros_like(count)
    wf2_hist = np.zeros_like(count)
    for snap in snaps:
        fesc_hist += stats[f"snap{snap:03d}_{prop.key}_fesc_hist"]
        lum2d_hist += stats[f"snap{snap:03d}_{prop.key}_lum2d_hist"]
        count += stats[f"snap{snap:03d}_{prop.key}_count"]
        int_hist += stats[f"snap{snap:03d}_{prop.key}_int_hist"]
        esc_hist += stats[f"snap{snap:03d}_{prop.key}_esc_hist"]
        w2_hist += stats[f"snap{snap:03d}_{prop.key}_w2_hist"]
        wf2_hist += stats[f"snap{snap:03d}_{prop.key}_wf2_hist"]
    return fesc_hist, lum2d_hist, count, int_hist, esc_hist, w2_hist, wf2_hist


def weighted_mean_stderr(
    mean: np.ndarray,
    sum_w: np.ndarray,
    sum_w2: np.ndarray,
    sum_wf2: np.ndarray,
) -> np.ndarray:
    second_moment = np.divide(
        sum_wf2,
        sum_w,
        out=np.full_like(mean, np.nan, dtype=np.float64),
        where=sum_w > 0,
    )
    variance = np.clip(second_moment - mean**2, 0.0, None)
    n_eff = np.divide(
        sum_w**2,
        sum_w2,
        out=np.full_like(sum_w, np.nan, dtype=np.float64),
        where=sum_w2 > 0,
    )
    return np.sqrt(
        np.divide(
            variance,
            n_eff,
            out=np.full_like(mean, np.nan, dtype=np.float64),
            where=n_eff > 1,
        )
    )


def cubic_fit(log_x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    ok = np.isfinite(log_x) & np.isfinite(y) & (y > 0.0) & np.isfinite(weights) & (weights > 0.0)
    if np.count_nonzero(ok) < 6:
        return np.full_like(y, np.nan, dtype=np.float64)
    degree = min(3, np.count_nonzero(ok) - 1)
    fit_weights = np.sqrt(weights[ok] / np.nanmax(weights[ok]))
    coeff = np.polyfit(log_x[ok], np.log10(y[ok]), degree, w=fit_weights)
    out = np.full_like(y, np.nan, dtype=np.float64)
    out[ok] = 10.0 ** np.polyval(coeff, log_x[ok])
    return out


def plot_threshold_property(
    stats: dict[str, np.ndarray],
    prop: PropertySpec,
    out_stem: str,
) -> Path:
    setup_style()
    log_x_centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
    x_centers = 10.0**log_x_centers
    x_edges = 10.0**prop.edges

    cmap, norm, z_by_snap, z_ticks = redshift_colormap(stats)
    snaps = sorted(z_by_snap, key=lambda snap: z_by_snap[snap], reverse=True)

    fig, ax = plt.subplots(figsize=(4.95, 3.75))
    ax.set_xscale("log")
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, which="major", color="0.84", lw=0.45)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_xlabel(prop.label)
    ax.set_ylabel(r"Cumulative luminosity fraction above $X$")

    for snap in snaps:
        int_key = f"snap{snap:03d}_{prop.key}_int_hist"
        esc_key = f"snap{snap:03d}_{prop.key}_esc_hist"
        if int_key not in stats or esc_key not in stats:
            continue
        int_hist = np.asarray(stats[int_key], dtype=float)
        esc_hist = np.asarray(stats[esc_key], dtype=float)
        int_total = float(np.sum(int_hist))
        esc_total = float(np.sum(esc_hist))
        if int_total <= 0.0:
            continue

        color = cmap(norm(z_by_snap[snap]))
        cum_int = cumulative_above(int_hist)
        ax.plot(x_centers, cum_int, color=color, lw=1.25, alpha=0.90)
        if esc_total > 0.0:
            cum_esc = cumulative_above(esc_hist)
            ax.plot(x_centers, cum_esc, color=color, lw=1.25, ls="--", alpha=0.95)

    legend_handles = [
        Line2D([0], [0], color="0.20", lw=1.35, label=r"${\cal L}_{\rm int}(>X)/{\cal L}_{\rm int,tot}$"),
        Line2D(
            [0],
            [0],
            color="0.20",
            lw=1.35,
            ls="--",
            label=r"${\cal L}_{\rm esc}(>X)/{\cal L}_{\rm esc,tot}$",
        ),
    ]
    ax.legend(handles=legend_handles, loc="lower right", handlelength=2.2)
    ax.text(
        0.04,
        0.94,
        prop.cache_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
    )

    cax = fig.add_axes([0.88, 0.16, 0.030, 0.76])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=4)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels([f"{z:.1f}" for z in z_ticks])
    fig.subplots_adjust(left=0.125, right=0.850, bottom=0.14, top=0.965)

    out = OUT_DIR / f"{out_stem}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_threshold_cumulative_grid(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    z_ticks = REDSHIFT_TICKS
    snaps = sorted(z_by_snap, key=lambda snap: z_by_snap[snap], reverse=True)

    ncols = 2
    nrows = int(np.ceil(len(PROPERTIES) / ncols))
    fig = plt.figure(figsize=(6.95, 2.38 * nrows + 0.45))
    gs = fig.add_gridspec(nrows, ncols, wspace=0.0, hspace=0.0)
    axes = [fig.add_subplot(gs[row, col]) for row in range(nrows) for col in range(ncols)]

    for i, (ax, prop) in enumerate(zip(axes, PROPERTIES)):
        log_x_centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
        x_centers = 10.0**log_x_centers
        x_edges = 10.0**prop.edges
        xlim_log = PLOT_XLIM_LOG.get(prop.key, (prop.edges[0], prop.edges[-1]))

        ax.set_xscale("log")
        ax.set_xlim(10.0**xlim_log[0], 10.0**xlim_log[1])
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, which="major", color="0.84", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(prop.label)
        ax.text(
            0.055,
            0.88,
            prop.cache_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )

        for snap in snaps:
            int_key = f"snap{snap:03d}_{prop.key}_int_hist"
            esc_key = f"snap{snap:03d}_{prop.key}_esc_hist"
            if int_key not in stats or esc_key not in stats:
                continue
            int_hist = np.asarray(stats[int_key], dtype=float)
            esc_hist = np.asarray(stats[esc_key], dtype=float)
            if float(np.sum(int_hist)) <= 0.0:
                continue
            color = cmap(norm(z_by_snap[snap]))
            ax.plot(x_centers, cumulative_above(int_hist), color=color, lw=1.15, alpha=0.90)
            if float(np.sum(esc_hist)) > 0.0:
                ax.plot(
                    x_centers,
                    cumulative_above(esc_hist),
                    color=color,
                    lw=1.15,
                    ls="--",
                    alpha=0.95,
                )

        if i % 2 == 0:
            ax.set_ylabel(r"${\cal L}(>X)/{\cal L}_{\rm tot}$")
        else:
            ax.tick_params(labelleft=False)

    for ax in axes[len(PROPERTIES) :]:
        ax.set_visible(False)

    axes[0].legend(
        handles=[
            Line2D([0], [0], color="0.20", lw=1.25, label=r"intrinsic"),
            Line2D([0], [0], color="0.20", lw=1.25, ls="--", label=r"escaped"),
        ],
        loc="lower right",
        handlelength=2.0,
        fontsize=6.8,
    )

    cax = fig.add_axes([0.895, 0.075, 0.018, 0.870])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=4)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)

    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.055, top=0.970)

    out = OUT_DIR / "fig07_sphinx_threshold_cumulative_overlay.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_threshold_pdf_cdf_grid(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    z_ticks = REDSHIFT_TICKS
    snaps = sorted(z_by_snap, key=lambda snap: z_by_snap[snap], reverse=True)

    ncols = 2
    nrows = int(np.ceil(len(PROPERTIES) / ncols))
    fig = plt.figure(figsize=(6.95, 2.55 * nrows + 0.45))
    gs = fig.add_gridspec(nrows, ncols, wspace=0.0, hspace=0.0)
    axes_pdf: list[plt.Axes] = []
    axes_cdf: list[plt.Axes] = []
    for row in range(nrows):
        for col in range(ncols):
            sub = gs[row, col].subgridspec(2, 1, height_ratios=(4.0, 1.0), hspace=0.0)
            ax_pdf = fig.add_subplot(sub[0, 0])
            ax_cdf = fig.add_subplot(sub[1, 0], sharex=ax_pdf)
            axes_pdf.append(ax_pdf)
            axes_cdf.append(ax_cdf)

    for i, (ax_pdf, ax_cdf, prop) in enumerate(zip(axes_pdf, axes_cdf, PROPERTIES)):
        log_x_centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
        x_centers = 10.0**log_x_centers
        dlogx = float(np.median(np.diff(prop.edges)))
        xlim_log = PLOT_XLIM_LOG.get(prop.key, (prop.edges[0], prop.edges[-1]))
        pdf_max = 0.0

        for ax in (ax_pdf, ax_cdf):
            ax.set_xscale("log")
            ax.set_xlim(10.0**xlim_log[0], 10.0**xlim_log[1])
            ax.grid(True, which="major", color="0.84", lw=0.40)
            ax.tick_params(which="both", direction="in", top=True, right=True)
        ax_pdf.tick_params(labelbottom=False)
        ax_cdf.set_ylim(0.0, 1.02)
        ax_cdf.set_yticks([0.0, 1.0])
        ax_cdf.set_yticklabels(["0", "1"])
        ax_cdf.set_xlabel(prop.label)

        ax_pdf.text(
            0.055,
            0.88,
            prop.cache_label,
            transform=ax_pdf.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )

        for snap in snaps:
            int_key = f"snap{snap:03d}_{prop.key}_int_hist"
            esc_key = f"snap{snap:03d}_{prop.key}_esc_hist"
            if int_key not in stats or esc_key not in stats:
                continue
            int_hist = np.asarray(stats[int_key], dtype=float)
            esc_hist = np.asarray(stats[esc_key], dtype=float)
            int_total = float(np.sum(int_hist))
            esc_total = float(np.sum(esc_hist))
            if int_total <= 0.0:
                continue
            color = cmap(norm(z_by_snap[snap]))
            pdf_int = int_hist / int_total / dlogx
            pdf_max = max(pdf_max, float(np.nanmax(pdf_int)))
            ax_pdf.plot(x_centers, pdf_int, color=color, lw=1.05, alpha=0.88)
            ax_cdf.plot(x_centers, cumulative_above(int_hist, int_total), color=color, lw=0.95, alpha=0.88)
            if esc_total > 0.0:
                pdf_esc = esc_hist / esc_total / dlogx
                pdf_max = max(pdf_max, float(np.nanmax(pdf_esc)))
                ax_pdf.plot(x_centers, pdf_esc, color=color, lw=1.05, ls="--", alpha=0.92)
                ax_cdf.plot(
                    x_centers,
                    cumulative_above(esc_hist, esc_total),
                    color=color,
                    lw=0.95,
                    ls="--",
                    alpha=0.92,
                )

        if pdf_max > 0.0:
            ax_pdf.set_ylim(0.0, pdf_max * 1.08)
        if i % 2 == 0:
            ax_pdf.set_ylabel("PDF")
            ax_cdf.set_ylabel("CDF")
        else:
            ax_pdf.tick_params(labelleft=False)
            ax_cdf.tick_params(labelleft=False)

    for ax_pdf, ax_cdf in zip(axes_pdf[len(PROPERTIES) :], axes_cdf[len(PROPERTIES) :]):
        ax_pdf.set_visible(False)
        ax_cdf.set_visible(False)

    axes_pdf[0].legend(
        handles=[
            Line2D([0], [0], color="0.20", lw=1.20, label=r"intrinsic"),
            Line2D([0], [0], color="0.20", lw=1.20, ls="--", label=r"escaped"),
        ],
        loc="upper right",
        handlelength=2.0,
        fontsize=6.8,
    )

    cax = fig.add_axes([0.895, 0.075, 0.018, 0.870])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=4)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)

    fig.subplots_adjust(left=0.095, right=0.870, bottom=0.055, top=0.970)

    out = OUT_DIR / "fig07_sphinx_threshold_pdf_cdf_overlay.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_ssfr_evolution(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    prop = next(p for p in PROPERTIES if p.key == "ssfr200")
    centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
    ssfr_linear = 10.0**centers
    bins = (
        (0.0, 1.0, r"$<1$", "#8bd45c"),
        (1.0, 3.0, r"$1-3$", "#2fb7a6"),
        (3.0, 10.0, r"$3-10$", "#4f67b1"),
        (10.0, np.inf, r"$>10$", "#7d4e9e"),
    )

    rows = []
    for snap in np.asarray(stats["snaps"], dtype=int):
        key = f"snap{snap:03d}_z"
        if key not in stats:
            continue
        z = float(stats[key])
        int_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_int_hist"], dtype=float)
        esc_hist = np.asarray(stats[f"snap{snap:03d}_{prop.key}_esc_hist"], dtype=float)
        int_total = float(np.sum(int_hist))
        esc_total = float(np.sum(esc_hist))
        if int_total <= 0:
            continue
        fesc_global = esc_total / int_total
        shares = []
        fesc_bins = []
        for lo, hi, _label, _color in bins:
            m = (ssfr_linear >= lo) & (ssfr_linear < hi)
            lum = float(np.sum(int_hist[m]))
            esc = float(np.sum(esc_hist[m]))
            shares.append(lum / int_total if int_total > 0 else np.nan)
            fesc_bins.append(esc / lum if lum > 0 else np.nan)
        rows.append((z, fesc_global, shares, fesc_bins))

    rows = sorted(rows, key=lambda item: item[0])
    z = np.asarray([row[0] for row in rows], dtype=float)
    fesc_global = np.asarray([row[1] for row in rows], dtype=float)
    shares = np.asarray([row[2] for row in rows], dtype=float).T
    fesc_bins = np.asarray([row[3] for row in rows], dtype=float).T

    fig, ax = plt.subplots(figsize=(4.85, 3.15))
    ax2 = ax.twinx()
    colors = [item[3] for item in bins]

    ax2.stackplot(z, shares, colors=colors, alpha=0.38, linewidth=0.0, zorder=1)
    ax.plot(z, fesc_global, color=BLACK, lw=2.0, label=r"Global $f_{\rm esc}$", zorder=5)
    for vals, (_lo, _hi, label, color) in zip(fesc_bins, bins):
        ax.plot(z, vals, color=color, lw=1.35, label=label, zorder=4)

    ax.set_xlim(float(np.nanmax(z)) + 0.3, float(np.nanmin(z)) - 0.3)
    ax.set_ylim(0.0, max(0.16, 1.08 * float(np.nanmax(fesc_bins[np.isfinite(fesc_bins)]))))
    ax2.set_ylim(0.0, 1.0)
    ax.set_xlabel("Redshift")
    ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}$")
    ax2.set_ylabel(r"${\cal L}_{\rm int}/{\cal L}_{\rm int,tot}$")
    ax.tick_params(direction="in", top=True, right=False)
    ax2.tick_params(direction="in", top=True, right=True)

    shade_handles = [
        Patch(facecolor=color, alpha=0.38, edgecolor="none", label=label)
        for _lo, _hi, label, color in bins
    ]
    line_handles = [
        Line2D([0], [0], color=BLACK, lw=2.0, label=r"Global $f_{\rm esc}$"),
        Line2D([0], [0], color=GRAY, lw=1.35, label=r"$f_{\rm esc}$ in sSFR bins"),
    ]
    leg1 = ax.legend(handles=line_handles, loc="upper left")
    ax.add_artist(leg1)
    ax2.legend(handles=shade_handles, title=r"${\rm sSFR}_{200}$ [Gyr$^{-1}$]", loc="upper right")
    fig.subplots_adjust(left=0.115, right=0.885, bottom=0.15, top=0.96)

    out = OUT_DIR / "fig07f_sphinx_ssfr200_evolution.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_all(force: bool = False) -> list[Path]:
    stats = load_stats(force=force)
    outputs = [plot_threshold_cumulative_grid(stats)]
    outputs.append(plot_threshold_pdf_cdf_grid(stats))
    outputs.append(plot_ssfr_evolution(stats))
    return outputs


def main() -> None:
    plot_all(force=False)


if __name__ == "__main__":
    main()
