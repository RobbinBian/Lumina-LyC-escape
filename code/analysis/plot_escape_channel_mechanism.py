#!/usr/bin/env python3
"""
Representative escape-channel mechanism figure.

For a few massive halos with different LyC escape behavior, combine local gas
projections with the COLT angular escape map.  The gas maps are reconstructed
from the snapshot gas cells inside R_vir; the angular map is read from the
massive-halo LyC catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
from pathlib import Path
import sys

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
RAYTRACE_DIR = Path("/home/yuanbian/orcd/pool/LyC/fig14_raytrace/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SNAP = 80
VARIANT = "dtm"
MASS_BIN = (11.35, 11.85)
NPIX = 112
SMOOTH_PIX = 1.1
F_ESC_CLOUD = 0.18

MSUN_G = 1.98847e33
KPC_CM = 3.0856775814913673e21
M_PROTON_G = 1.67262192369e-24
HYDROGEN_MASSFRAC = 0.76
SIGMA_HI_912 = 6.30e-18
HEI_EDGE_EV = 24.59


@dataclass(frozen=True)
class HaloCase:
    key: str
    title: str
    row: int
    gid: int
    scalar_idx: int
    log_mhalo: float
    log_mstar: float
    log_ndot: float
    fesc: float
    hesc: float
    fhi: float
    fabs: float
    lhat: np.ndarray


@dataclass
class GasProjection:
    rvir_pkpc: float
    n_gas: np.ndarray
    nhi: np.ndarray
    xhi: np.ndarray
    tau: np.ndarray
    source_map: np.ndarray
    n_cells: int
    n_kept: int
    n_sources: int
    tau_lt1_area: float


@dataclass
class RaytracePanel:
    image: np.ndarray
    camera: int
    fesc: float


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.82,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def simpath_for_snap(snap: int) -> Path:
    pipeline_dir = ROOT / "code" / "pipeline"
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from config import get_simpath

    return Path(get_simpath(snap))


def catalog_path(snap: int = SNAP, variant: str = VARIANT) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def snapshot_path(snap: int) -> Path:
    return simpath_for_snap(snap) / f"snap_{snap:03d}.hdf5"


def fof_path(snap: int) -> Path:
    return simpath_for_snap(snap) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def gas_field_path(snap: int, field: str) -> Path:
    return simpath_for_snap(snap) / "PartType0" / f"{field}_{snap:03d}.hdf5"


def read_gas_field(snap: int, field: str, start: int, count: int) -> np.ndarray:
    split = gas_field_path(snap, field)
    slc = slice(start, start + count)
    if split.exists():
        with h5py.File(split, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
            return np.asarray(handle[field][slc])
    with h5py.File(snapshot_path(snap), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        return np.asarray(handle[f"PartType0/{field}"][slc])


def parttype4_path(snap: int) -> Path:
    base = simpath_for_snap(snap)
    direct = base / "PartType4" / f"PartType4_{snap:03d}.hdf5"
    if direct.exists():
        return direct
    return snapshot_path(snap)


def read_star_field(snap: int, field: str, start: int, count: int) -> np.ndarray:
    path = parttype4_path(snap)
    slc = slice(start, start + count)
    with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        if field in handle:
            return np.asarray(handle[field][slc])
        return np.asarray(handle[f"PartType4/{field}"][slc])


def scalar_indices_for_massive(handle: h5py.File) -> np.ndarray:
    gid_ds = handle["gid"]
    massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
    order = np.argsort(massive_gid)
    targets = massive_gid[order]
    matched_sorted = np.full(targets.size, -1, dtype=np.int64)
    chunk_size = 1_000_000

    for start in range(0, int(gid_ds.shape[0]), chunk_size):
        stop = min(start + chunk_size, int(gid_ds.shape[0]))
        gids = np.asarray(gid_ds[start:stop], dtype=np.int64)
        if gids.size == 0:
            continue
        lo = int(np.searchsorted(targets, gids[0], side="left"))
        hi = int(np.searchsorted(targets, gids[-1], side="right"))
        if hi > lo:
            loc = np.searchsorted(gids, targets[lo:hi])
            ok = (loc < gids.size) & (gids[loc] == targets[lo:hi])
            target_pos = np.arange(lo, hi, dtype=np.int64)[ok]
            matched_sorted[target_pos] = start + loc[ok]
        if int(gids[-1]) >= int(targets[-1]):
            break

    unsort = np.empty_like(order)
    unsort[order] = np.arange(order.size)
    idx = matched_sorted[unsort]
    if np.any(idx < 0):
        raise RuntimeError("Could not match all massive_gid entries")
    return idx


def source_table_row_for_gid(handle: h5py.File, gid: int) -> int:
    if "stars" not in handle or "gid" not in handle["stars"]:
        return -1
    gid_ds = handle["stars/gid"]
    target = int(gid)
    chunk_size = 1_000_000
    for start in range(0, int(gid_ds.shape[0]), chunk_size):
        stop = min(start + chunk_size, int(gid_ds.shape[0]))
        values = np.asarray(gid_ds[start:stop], dtype=np.int64)
        hit = np.flatnonzero(values == target)
        if hit.size:
            return int(start + hit[0])
    return -1


def select_cases(snap: int = SNAP) -> tuple[float, list[HaloCase]]:
    with h5py.File(catalog_path(snap), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        scalar_idx = scalar_indices_for_massive(handle)
        massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)

        mhalo = np.asarray(handle["M_200"][scalar_idx], dtype=np.float64) * 1.0e10 / h
        mstar = np.asarray(handle["M_stars"][scalar_idx], dtype=np.float64) * 1.0e10 / h
        ndot = np.asarray(handle["Ndot_int"][scalar_idx], dtype=np.float64)
        fesc = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"][scalar_idx], dtype=np.float64), 0.0, 1.0)
        fhi = np.clip(np.asarray(handle["f_HI"][scalar_idx], dtype=np.float64), 0.0, 1.0)
        fabs = np.clip(np.asarray(handle["f_abs"][scalar_idx], dtype=np.float64), 0.0, 1.0)
        lhat = np.asarray(handle["L_hat"][scalar_idx], dtype=np.float64)

        edges_ev = np.asarray(handle["bin_edges_eV"], dtype=np.float64)
        hard = edges_ev[:-1] >= HEI_EDGE_EV
        bin_ndot = np.asarray(handle["bin_Ndot"], dtype=np.float64)
        bin_fesc = np.clip(np.asarray(handle["bin_f_esc"], dtype=np.float64), 0.0, None)
        ndot_esc_bin = bin_ndot * bin_fesc
        ndot_esc = np.sum(ndot_esc_bin, axis=1)
        hesc = np.divide(
            np.sum(ndot_esc_bin[:, hard], axis=1),
            ndot_esc,
            out=np.full(ndot_esc.shape, np.nan, dtype=np.float64),
            where=ndot_esc > 0.0,
        )

        log_mhalo = np.log10(mhalo)
        log_mstar = np.log10(np.clip(mstar, 1.0, None))
        log_ndot = np.log10(np.clip(ndot, 1.0, None))
        base = (
            (log_mhalo >= MASS_BIN[0])
            & (log_mhalo < MASS_BIN[1])
            & np.isfinite(fesc)
            & np.isfinite(hesc)
            & np.isfinite(ndot)
            & (ndot > 0.0)
        )
        rows = np.flatnonzero(base)
        if rows.size < 20:
            rows = np.flatnonzero(np.isfinite(fesc) & np.isfinite(hesc) & (ndot > 0.0))
        if rows.size < 3:
            raise RuntimeError("Not enough massive spectral halos to select representative cases")

        high = int(rows[np.nanargmax(fesc[rows])])
        low = int(rows[np.nanargmin(fesc[rows])])
        hard_order = rows[np.argsort(hesc[rows])[::-1]]
        high_hard = int(next(row for row in hard_order if row not in {high, low}))

        specs = [
            ("high_fesc", r"high $f_{\rm esc}$", high),
            ("low_fesc", r"low $f_{\rm esc}$", low),
            ("high_hardness", r"high escaped hardness", high_hard),
        ]
        cases = [
            HaloCase(
                key=key,
                title=title,
                row=row,
                gid=int(massive_gid[row]),
                scalar_idx=int(scalar_idx[row]),
                log_mhalo=float(log_mhalo[row]),
                log_mstar=float(log_mstar[row]),
                log_ndot=float(log_ndot[row]),
                fesc=float(fesc[row]),
                hesc=float(hesc[row]),
                fhi=float(fhi[row]),
                fabs=float(fabs[row]),
                lhat=np.asarray(lhat[row], dtype=np.float64),
            )
            for key, title, row in specs
        ]
    return z, cases


def minimal_image(delta: np.ndarray, box_phys_pkpc: float) -> np.ndarray:
    return delta - box_phys_pkpc * np.round(delta / box_phys_pkpc)


def projection_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    if not np.all(np.isfinite(n)) or np.linalg.norm(n) <= 0.0:
        n = np.array([0.0, 0.0, 1.0])
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(n, ref))) > 0.88:
        ref = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, n)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(n, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    return x_axis, y_axis, n


def smooth(values: np.ndarray) -> np.ndarray:
    return gaussian_filter(values.astype(np.float64), SMOOTH_PIX, mode="constant", cval=0.0)


def load_gas_projection(case: HaloCase, snap: int = SNAP) -> GasProjection:
    with h5py.File(snapshot_path(snap), "r", rdcc_nbytes=64 * 1024 * 1024) as fs, h5py.File(
        fof_path(snap), "r", rdcc_nbytes=64 * 1024 * 1024
    ) as fg:
        box_code = float(fs["Header"].attrs["BoxSize"])
        a = float(fs["Header"].attrs["Time"])
        h = float(fs["Parameters"].attrs["HubbleParam"])
        int_scale = float(fs["Header"].attrs.get("IntToCoordFactor", box_code / (2**32)))
        box_phys_pkpc = box_code * a / h
        mass_unit_msun = 1.0e10 / h
        unit_mass_g = float(fs["Parameters"].attrs["UnitMass_in_g"])
        unit_length_cm = float(fs["Parameters"].attrs["UnitLength_in_cm"])
        density_to_cgs = unit_mass_g / unit_length_cm**3

        group = fg["Group"]
        gas_offset = int(group["GroupOffsetType"][case.gid, 0])
        gas_len = int(group["GroupLenType"][case.gid, 0])
        star_offset = int(group["GroupOffsetType"][case.gid, 4])
        star_len = int(group["GroupLenType"][case.gid, 4])
        center = (np.asarray(group["GroupPos"][case.gid], dtype=np.float64) % box_code) * a / h
        rvir = float(group["Group_R_Crit200"][case.gid]) * a / h

    if gas_len <= 0:
        empty = np.full((NPIX, NPIX), np.nan, dtype=np.float64)
        return GasProjection(rvir, empty, empty, empty, empty, empty, 0, 0, 0, np.nan)

    coords = read_gas_field(snap, "IntCoordinates", gas_offset, gas_len).astype(np.float64)
    coords *= int_scale * a / h
    mass = read_gas_field(snap, "Masses", gas_offset, gas_len).astype(np.float64) * mass_unit_msun
    density = read_gas_field(snap, "Density", gas_offset, gas_len).astype(np.float64) * density_to_cgs
    hii = np.clip(read_gas_field(snap, "HII_Fraction", gas_offset, gas_len).astype(np.float64), 0.0, 1.0)

    dr = minimal_image(coords - center, box_phys_pkpc)
    dist = np.linalg.norm(dr, axis=1)
    keep = (
        (dist <= rvir)
        & np.isfinite(mass)
        & (mass > 0.0)
        & np.isfinite(density)
        & (density > 0.0)
    )
    if not np.any(keep):
        empty = np.full((NPIX, NPIX), np.nan, dtype=np.float64)
        return GasProjection(rvir, empty, empty, empty, empty, empty, gas_len, 0, 0, np.nan)

    dr = dr[keep]
    mass = mass[keep]
    density = density[keep]
    xhi = 1.0 - hii[keep]

    x_axis, y_axis, _normal = projection_basis(case.lhat)
    xp = dr @ x_axis
    yp = dr @ y_axis
    edges = np.linspace(-rvir, rvir, NPIX + 1)
    area_cm2 = (2.0 * rvir / NPIX * KPC_CM) ** 2

    mass_g = mass * MSUN_G
    volume_cm3 = np.divide(mass_g, density, out=np.zeros_like(mass_g), where=density > 0.0)
    n_h = HYDROGEN_MASSFRAC * density / M_PROTON_G
    n_hi_atoms = mass_g * HYDROGEN_MASSFRAC * xhi / M_PROTON_G

    hist_vol = smooth(np.histogram2d(xp, yp, bins=[edges, edges], weights=volume_cm3)[0])
    hist_n_vol = smooth(np.histogram2d(xp, yp, bins=[edges, edges], weights=n_h * volume_cm3)[0])
    hist_h_vol = smooth(np.histogram2d(xp, yp, bins=[edges, edges], weights=n_h * volume_cm3)[0])
    hist_hi_vol = smooth(np.histogram2d(xp, yp, bins=[edges, edges], weights=n_h * xhi * volume_cm3)[0])
    hist_hi_atoms = smooth(np.histogram2d(xp, yp, bins=[edges, edges], weights=n_hi_atoms)[0])

    n_gas = np.divide(hist_n_vol, hist_vol, out=np.full_like(hist_vol, np.nan), where=hist_vol > 0.0)
    xhi_map = np.divide(hist_hi_vol, hist_h_vol, out=np.full_like(hist_h_vol, np.nan), where=hist_h_vol > 0.0)
    nhi = np.divide(hist_hi_atoms, area_cm2, out=np.full_like(hist_hi_atoms, np.nan), where=hist_hi_atoms > 0.0)
    tau = SIGMA_HI_912 * nhi
    valid_tau = np.isfinite(tau)
    tau_lt1_area = float(np.count_nonzero(valid_tau & (tau < 1.0)) / np.count_nonzero(valid_tau)) if np.any(valid_tau) else np.nan

    source_map = np.zeros((NPIX, NPIX), dtype=np.float64)
    n_sources = 0
    if star_len > 0:
        with h5py.File(catalog_path(snap), "r", rdcc_nbytes=64 * 1024 * 1024) as cat:
            source_ids = None
            source_weight = None
            source_row = source_table_row_for_gid(cat, case.gid)
            if (
                "stars" in cat
                and "particle_ids" in cat["stars"]
                and "Ndot_int" in cat["stars"]
                and source_row >= 0
                and source_row + 1 < int(cat["stars/offset"].shape[0])
            ):
                src0 = int(cat["stars/offset"][source_row])
                src1 = int(cat["stars/offset"][source_row + 1])
                if src1 > src0:
                    source_ids = np.asarray(cat["stars/particle_ids"][src0:src1], dtype=np.uint64)
                    source_weight = np.asarray(cat["stars/Ndot_int"][src0:src1], dtype=np.float64)

        if source_ids is not None and source_weight is not None and source_ids.size:
            star_ids = read_star_field(snap, "ParticleIDs", star_offset, star_len).astype(np.uint64)
            star_coords = read_star_field(snap, "IntCoordinates", star_offset, star_len).astype(np.float64)
            order = np.argsort(star_ids)
            sorted_ids = star_ids[order]
            loc = np.searchsorted(sorted_ids, source_ids)
            ok = (loc < sorted_ids.size) & (sorted_ids[np.clip(loc, 0, sorted_ids.size - 1)] == source_ids)
            if np.any(ok):
                matched = order[loc[ok]]
                src_coords = star_coords[matched] * int_scale * a / h
                src_dr = minimal_image(src_coords - center, box_phys_pkpc)
                src_dist = np.linalg.norm(src_dr, axis=1)
                src_weight = source_weight[ok]
                src_keep = np.isfinite(src_weight) & (src_weight > 0.0) & (src_dist <= rvir)
                if np.any(src_keep):
                    sx = src_dr[src_keep] @ x_axis
                    sy = src_dr[src_keep] @ y_axis
                    source_map = smooth(np.histogram2d(sx, sy, bins=[edges, edges], weights=src_weight[src_keep])[0])
                    max_src = float(np.nanmax(source_map)) if np.any(np.isfinite(source_map)) else 0.0
                    if max_src > 0.0:
                        source_map = source_map / max_src
                    n_sources = int(np.count_nonzero(src_keep))

    return GasProjection(rvir, n_gas, nhi, xhi_map, tau, source_map, gas_len, int(np.count_nonzero(keep)), n_sources, tau_lt1_area)


def healpix_ring_raster(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    nside = int(round(np.sqrt(vals.size / 12.0)))
    if 12 * nside * nside != vals.size:
        rows = int(np.ceil(np.sqrt(vals.size)))
        out = np.full((rows, rows), np.nan)
        out.ravel()[: vals.size] = vals
        return out

    width = 4 * nside
    nring = 4 * nside - 1
    out = np.full((nring, width), np.nan, dtype=np.float64)
    pos = 0
    for ring in range(1, nring + 1):
        if ring < nside:
            npix_ring = 4 * ring
        elif ring <= 3 * nside:
            npix_ring = 4 * nside
        else:
            npix_ring = 4 * (4 * nside - ring)
        pad = (width - npix_ring) // 2
        out[ring - 1, pad : pad + npix_ring] = vals[pos : pos + npix_ring]
        pos += npix_ring
    return out


def angular_a50(values: np.ndarray) -> float:
    vals = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, None))[::-1]
    total = float(np.sum(vals))
    if total <= 0.0:
        return np.nan
    cdf = np.cumsum(vals) / total
    return float((np.argmax(cdf >= 0.5) + 1) / vals.size)


def load_raytrace_panel(
    case: HaloCase,
    snap: int = SNAP,
    variant: str = VARIANT,
    raytrace_mode: str = "poly8",
    raytrace_dir: Path = RAYTRACE_DIR,
) -> RaytracePanel:
    mode_tag = "" if raytrace_mode == "poly8" else f"_{raytrace_mode}"
    path = raytrace_dir / f"fig14_ray{mode_tag}_s{snap:03d}_g{case.gid}_{variant}.hdf5"
    if not path.exists():
        return RaytracePanel(np.full((NPIX, NPIX), np.nan), -1, np.nan)
    with h5py.File(path, "r", rdcc_nbytes=128 * 1024 * 1024) as handle:
        fescs = np.asarray(handle["f_escs"], dtype=np.float64)
        if "camera_directions" in handle:
            camera_dirs = np.asarray(handle["camera_directions"], dtype=np.float64)
            lhat = np.asarray(case.lhat, dtype=np.float64)
            lhat_norm = float(np.linalg.norm(lhat))
            if np.isfinite(lhat_norm) and lhat_norm > 0.0:
                lhat = lhat / lhat_norm
            camera = int(np.nanargmax(camera_dirs @ lhat))
        else:
            camera = int(np.nanargmax(fescs))
        image = np.asarray(handle["images"][camera], dtype=np.float64)
    image = gaussian_filter(np.where(np.isfinite(image), image, 0.0), 1.0, mode="nearest")
    return RaytracePanel(image, camera, F_ESC_CLOUD * float(fescs[camera]))


def finite_percentile(arrays: list[np.ndarray], pct: tuple[float, float], fallback: tuple[float, float]) -> tuple[float, float]:
    vals = np.concatenate([np.ravel(arr[np.isfinite(arr)]) for arr in arrays if np.any(np.isfinite(arr))])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return fallback
    lo, hi = np.nanpercentile(vals, pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        return fallback
    return float(lo), float(hi)


def finite_positive_percentile(arrays: list[np.ndarray], pct: tuple[float, float], fallback: tuple[float, float]) -> tuple[float, float]:
    vals = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=np.float64).ravel()
        flat = flat[np.isfinite(flat) & (flat > 0.0)]
        if flat.size:
            vals.append(flat)
    if not vals:
        return fallback
    merged = np.concatenate(vals)
    lo, hi = np.nanpercentile(merged, pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0.0 or lo >= hi:
        return fallback
    return float(lo), float(hi)


def plot_mechanism(
    snap: int = SNAP,
    out_name: str = "fig14_escape_channel_mechanism",
    raytrace_mode: str = "poly8",
    raytrace_dir: Path = RAYTRACE_DIR,
) -> Path:
    setup_style()
    z, cases = select_cases(snap)
    projections = [load_gas_projection(case, snap) for case in cases]
    raytrace_panels = [load_raytrace_panel(case, snap, VARIANT, raytrace_mode, raytrace_dir) for case in cases]

    with h5py.File(catalog_path(snap), "r", rdcc_nbytes=64 * 1024 * 1024) as handle:
        angular_maps = [F_ESC_CLOUD * np.asarray(handle["map"][case.row], dtype=np.float64) for case in cases]
        mu_profiles = [np.asarray(handle["mu"][case.row], dtype=np.float64) for case in cases]

    log_ngas = [np.log10(np.clip(p.n_gas, 1.0e-12, None)) for p in projections]
    log_nhi = [np.log10(np.clip(p.nhi, 1.0e10, None)) for p in projections]
    log_xhi = [np.log10(np.clip(p.xhi, 1.0e-5, 1.0)) for p in projections]
    log_tau = [np.log10(np.clip(p.tau, 1.0e-6, None)) for p in projections]

    ngas_lim = finite_percentile(log_ngas, (2.0, 98.0), (-4.0, 0.0))
    nhi_lim = finite_percentile(log_nhi, (2.0, 98.0), (16.0, 22.0))
    xhi_lim = (-4.0, 0.0)
    tau_lim = finite_percentile(log_tau, (2.0, 98.0), (-2.0, 4.0))
    tau_lim = (min(tau_lim[0], -1.5), max(tau_lim[1], 2.0))
    ray_lim = finite_positive_percentile([np.asarray(ray.image, dtype=np.float64) for ray in raytrace_panels], (3.0, 99.7), (1.0e-6, 1.0))

    fig, axes = plt.subplots(3, 6, figsize=(11.2, 7.05))
    columns = [
        r"$\log \langle n_{\rm gas}\rangle_V$",
        r"$\log N_{\rm HI}$",
        r"$\log x_{\rm HI}$",
        r"$\log \tau_{\rm LyC}$",
        r"ray-traced LyC" if raytrace_mode == "poly8" else r"ray-traced LyC ($\hat L$ camera)",
        r"map",
    ]
    cbar_labels = [
        r"$\log_{10}\langle n_{\rm gas}\rangle_V\;({\rm cm}^{-3})$",
        r"$\log_{10}N_{\rm HI}\;({\rm cm}^{-2})$",
        r"$\log_{10}x_{\rm HI}$",
        r"$\log_{10}\tau_{\rm LyC}$",
        r"escaped LyC SB",
        r"$f_{\rm esc}(\Omega)$",
    ]
    for ax, title in zip(axes[0], columns):
        ax.set_title(title, pad=4)

    cmap_ngas = "magma"
    cmap_nhi = "viridis"
    cmap_xhi = "cividis"
    cmap_tau = "inferno"
    cmap_ray = plt.get_cmap("magma").copy()
    cmap_ray.set_bad("black")
    cmap_ray.set_under("black")
    cmap_ang = "plasma"
    images_for_cbar: list[object | None] = [None] * 6

    for row, (case, proj, ray, amap, mu_prof) in enumerate(zip(cases, projections, raytrace_panels, angular_maps, mu_profiles)):
        extent = (-proj.rvir_pkpc, proj.rvir_pkpc, -proj.rvir_pkpc, proj.rvir_pkpc)
        maps = [
            (log_ngas[row], cmap_ngas, ngas_lim, r"${\rm cm}^{-3}$"),
            (log_nhi[row], cmap_nhi, nhi_lim, r"${\rm cm}^{-2}$"),
            (log_xhi[row], cmap_xhi, xhi_lim, ""),
            (log_tau[row], cmap_tau, tau_lim, ""),
        ]
        for col, (data, cmap, lim, _unit) in enumerate(maps):
            ax = axes[row, col]
            im = ax.imshow(
                data.T,
                origin="lower",
                extent=extent,
                cmap=cmap,
                vmin=lim[0],
                vmax=lim[1],
                interpolation="nearest",
                aspect="auto",
                rasterized=True,
            )
            if row == 0:
                images_for_cbar[col] = im
            ax.add_patch(Circle((0.0, 0.0), proj.rvir_pkpc, fill=False, ec="white", lw=0.65, alpha=0.75))
            if col in (1, 3):
                tau_for_contour = proj.tau
                try:
                    ax.contour(
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        tau_for_contour.T,
                        levels=[1.0],
                        colors="white",
                        linewidths=0.55,
                        alpha=0.85,
                    )
                except Exception:
                    pass
            if np.any(np.isfinite(proj.source_map)) and float(np.nanmax(proj.source_map)) > 0.0:
                try:
                    ax.contour(
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        proj.source_map.T,
                        levels=[0.20, 0.55],
                        colors="#66e6ff",
                        linewidths=[0.45, 0.65],
                        alpha=0.88,
                    )
                except Exception:
                    pass
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.65)

        ax0 = axes[row, 0]
        ax0.text(
            0.03,
            0.97,
            case.title + "\n"
            + rf"gid={case.gid}, $\log M_{{\rm halo}}={case.log_mhalo:.2f}$"
            + "\n"
            + rf"$f_{{\rm esc}}={case.fesc:.2f}$, $H_{{\rm esc}}={case.hesc:.2f}$"
            + "\n"
            + rf"$f_{{\rm HI}}={case.fhi:.2f}$, $f_{{\rm dust}}={case.fabs:.2f}$",
            transform=ax0.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
            color="white",
            bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.46, "pad": 1.0},
        )
        if row == 0:
            axes[row, 1].text(
                0.04,
                0.06,
                r"cyan: LyC sources",
                transform=axes[row, 1].transAxes,
                ha="left",
                va="bottom",
                fontsize=6.4,
                color="#66e6ff",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.35, "pad": 0.8},
            )

        ax = axes[row, 4]
        ax.set_facecolor("black")
        ray_image = np.asarray(ray.image, dtype=np.float64)
        ray_image = np.where(np.isfinite(ray_image) & (ray_image > 0.0), ray_image, np.nan)
        im = ax.imshow(
            ray_image.T,
            origin="lower",
            extent=extent,
            cmap=cmap_ray,
            norm=mcolors.LogNorm(vmin=ray_lim[0], vmax=ray_lim[1]),
            interpolation="nearest",
            aspect="auto",
            rasterized=True,
        )
        if row == 0:
            images_for_cbar[4] = im
        ax.add_patch(Circle((0.0, 0.0), proj.rvir_pkpc, fill=False, ec="white", lw=0.65, alpha=0.75))
        if ray.camera >= 0:
            ax.text(
                0.96,
                0.06,
                rf"cam {ray.camera}, $f_{{\rm esc}}={ray.fesc:.2f}$",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.0,
                color="white",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.42, "pad": 0.8},
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)

        ax = axes[row, 5]
        sky = healpix_ring_raster(amap)
        im = ax.imshow(
            sky,
            origin="upper",
            cmap=cmap_ang,
            vmin=0.0,
            vmax=F_ESC_CLOUD,
            interpolation="nearest",
            aspect="auto",
            rasterized=True,
        )
        if row == 0:
            images_for_cbar[5] = im
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)

        inset = ax.inset_axes([0.48, 0.10, 0.47, 0.37])
        mu_prof = np.asarray(mu_prof, dtype=np.float64)
        mu_x = np.linspace(-1.0 + 1.0 / mu_prof.size, 1.0 - 1.0 / mu_prof.size, mu_prof.size)
        mu_mean = float(np.nanmean(mu_prof))
        mu_ratio = np.divide(mu_prof, mu_mean, out=np.full_like(mu_prof, np.nan), where=mu_mean > 0.0)
        good = np.isfinite(mu_ratio)
        if np.any(good):
            inset.plot(mu_x[good], mu_ratio[good], color="black", lw=0.9)
        inset.axhline(1.0, color="0.55", lw=0.45, ls="--")
        inset.axvline(0.0, color="0.65", lw=0.45, ls=":")
        inset.set_xlim(-1.0, 1.0)
        ymax = 2.0
        if np.any(good):
            ymax = float(np.nanpercentile(mu_ratio[good], 96.0))
            ymax = min(max(1.6, ymax * 1.10), 5.0)
        inset.set_ylim(0.0, ymax)
        inset.patch.set_facecolor("white")
        inset.patch.set_alpha(0.78)
        inset.tick_params(colors="black", labelsize=5.2, direction="in", length=2)
        for spine in inset.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.45)
        inset.set_xlabel(r"$\mu$", color="black", fontsize=5.5, labelpad=-1)
        inset.set_ylabel(r"$f_{\rm esc}(\mu)/\langle f_{\rm esc}\rangle$", color="black", fontsize=5.0, labelpad=-3)

    fig.suptitle(
        rf"Escape-channel diagnostics for representative massive halos, $z={z:.2f}$",
        y=0.992,
        fontsize=10.0,
    )
    fig.subplots_adjust(left=0.032, right=0.988, bottom=0.135, top=0.905, wspace=0.0, hspace=0.0)

    for col, (im, label) in enumerate(zip(images_for_cbar, cbar_labels)):
        if im is None:
            continue
        cbar = fig.colorbar(
            im,
            ax=axes[:, col],
            orientation="horizontal",
            fraction=0.045,
            pad=0.035,
            aspect=28,
        )
        cbar.set_label(label, labelpad=1.5)
        cbar.ax.tick_params(labelsize=6.4, direction="in")

    out = OUT_DIR / f"{out_name}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

    lines = [
        "Representative escape-channel mechanism figure",
        f"fesc_cloud_factor {F_ESC_CLOUD:.6f}",
        f"raytrace_mode {raytrace_mode}",
        f"raytrace_dir {raytrace_dir}",
        f"snap {snap:03d}",
        f"z {z:.8f}",
        "case gid logMhalo logMstar logNdot fesc Hesc f_HI f_dust gas_cells gas_cells_in_Rvir source_count projected_tau_lt1_area angular_a50 ray_camera ray_fesc",
    ]
    for case, proj, amap, ray in zip(cases, projections, angular_maps, raytrace_panels):
        lines.append(
            f"{case.key} {case.gid} {case.log_mhalo:.5f} {case.log_mstar:.5f} {case.log_ndot:.5f} "
            f"{case.fesc:.6f} {case.hesc:.6f} {case.fhi:.6f} {case.fabs:.6f} {proj.n_cells:d} {proj.n_kept:d} "
            f"{proj.n_sources:d} {proj.tau_lt1_area:.6f} {angular_a50(amap):.6f} {ray.camera:d} {ray.fesc:.6f}"
        )
    summary = OUT_DIR / f"{out_name}_summary.txt"
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    print(f"[write] {summary}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snap", type=int, default=SNAP)
    parser.add_argument("--out-name", default="fig14_escape_channel_mechanism")
    parser.add_argument(
        "--raytrace-mode",
        default="poly8",
        choices=["poly8", "lhat"],
        help="Read legacy poly8 raytrace outputs or single-camera L_hat outputs.",
    )
    parser.add_argument(
        "--raytrace-dir",
        type=Path,
        default=RAYTRACE_DIR,
        help="Directory containing fig14_ray* HDF5 camera outputs.",
    )
    args = parser.parse_args()
    plot_mechanism(args.snap, args.out_name, args.raytrace_mode, args.raytrace_dir)


if __name__ == "__main__":
    main()
