#!/usr/bin/env python3
"""
Ray-traced escape-channel figure for a few representative massive halos.

This is the camera-image version of Fig. 14, following Aaron's COLT plotting
style: rerun selected halos with ``poly_cameras`` enabled, then compare the
same COLT camera in intrinsic, dusty, and dust-free LyC images.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import types
from typing import Iterable

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT / "code" / "analysis"
PIPELINE_DIR = ROOT / "code" / "pipeline"
POOL_DIR = Path("/home/yuanbian/orcd/pool/LyC")
WORK_DIR = POOL_DIR / "fig14_raytrace"
ICS_DIR = WORK_DIR / "ics"
OUTPUT_DIR = WORK_DIR / "output"
CONFIG_DIR = ROOT / "run_configs_fig14_raytrace"
LOG_DIR = WORK_DIR / "logs"
FIG_DIR = ROOT / "figures" / "modern_astrophysics_series"
DISPLAY_SMOOTH_PIX = 1.15

for path in (str(ANALYSIS_DIR), str(PIPELINE_DIR), str(ROOT / "code")):
    if path not in sys.path:
        sys.path.insert(0, path)

from config import (  # noqa: E402
    BPASS_FILE,
    COLT_TEMPLATE,
    DUST_MODEL,
    RMAX_FACTOR,
    dtm_formula,
    get_ic_path,
    get_simpath,
)
from plot_escape_channel_mechanism import F_ESC_CLOUD, HaloCase, projection_basis, select_cases  # noqa: E402


COLT_CANDIDATES = [
    Path("/orcd/home/002/yuanbian/colt/colt_nompi_live"),
    Path("/orcd/home/002/yuanbian/colt/colt_nompi"),
    Path("/orcd/home/002/yuanbian/colt/colt_mpi"),
    Path("/orcd/home/002/yuanbian/colt/colt"),
]


def load_colt_thesan_module():
    """Load only the COLT IC helper without importing thesan_python.__init__."""
    package_dir = ROOT / "code" / "thesan_python"
    package = types.ModuleType("thesan_python")
    package.__path__ = [str(package_dir)]
    sys.modules["thesan_python"] = package

    def load_submodule(name: str):
        full_name = f"thesan_python.{name}"
        path = package_dir / f"{name}.py"
        spec = importlib.util.spec_from_file_location(full_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {full_name} from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        setattr(package, name, module)
        spec.loader.exec_module(module)
        return module

    load_submodule("util")
    load_submodule("groupcat")
    load_submodule("snapshot")
    load_submodule("ini_THESAN")
    return load_submodule("colt_thesan")


COLT_THESAN = load_colt_thesan_module()


@dataclass(frozen=True)
class RayRun:
    case: HaloCase
    variant: str
    dust_to_metal: float
    camera_mode: str
    config_path: Path
    output_path: Path


@dataclass
class CameraData:
    variant: str
    path: Path
    camera: int
    fescs: np.ndarray
    images: np.ndarray
    images_int: np.ndarray | None
    bin_images: np.ndarray | None
    bin_edges_eV: np.ndarray | None
    image_radius_pkpc: float


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.9,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.dpi": 340,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def choose_colt_exe() -> Path:
    for candidate in COLT_CANDIDATES:
        if candidate.exists() and candidate.is_file():
            return candidate
    raise FileNotFoundError("No usable COLT executable found in the known locations")


def yaml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.12g}"
    return str(value)


def write_colt_config(
    *,
    snap: int,
    gid: int,
    case: HaloCase,
    variant: str,
    ic_path: Path,
    dust_to_metal: float,
    camera_mode: str,
    n_pixels: int,
    n_photons_per_star: int,
    n_photons_max: int,
) -> RayRun:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    mode_tag = "" if camera_mode == "poly8" else f"_{camera_mode}"
    output_base = f"fig14_ray{mode_tag}_s{snap:03d}_g{gid}_{variant}"
    output_path = OUTPUT_DIR / f"{output_base}.hdf5"
    config_path = CONFIG_DIR / f"config_fig14_ray{mode_tag}_s{snap:03d}_g{gid}_{variant}.yaml"
    lhat = np.asarray(case.lhat, dtype=float)
    if not np.all(np.isfinite(lhat)) or np.linalg.norm(lhat) <= 0.0:
        lhat = np.array([0.0, 0.0, 1.0])
    lhat = lhat / np.linalg.norm(lhat)

    camera_replacements: dict[str, object]
    if camera_mode == "poly8":
        camera_replacements = {
            "poly_cameras": "eight",
            "camera_north": f"[{lhat[0]:.10g}, {lhat[1]:.10g}, {lhat[2]:.10g}]",
        }
    elif camera_mode == "lhat":
        _x_axis, y_axis, _normal = projection_basis(lhat)
        camera_replacements = {
            "camera": f"[{lhat[0]:.10g}, {lhat[1]:.10g}, {lhat[2]:.10g}]",
            # Match the gas/tau panel orientation: COLT projects camera_north
            # into the image plane to define the image y-axis.
            "camera_north": f"[{y_axis[0]:.10g}, {y_axis[1]:.10g}, {y_axis[2]:.10g}]",
        }
    else:
        raise ValueError(f"Unsupported camera_mode: {camera_mode}")

    replacements: dict[str, object] = {
        "init_file": ic_path,
        "output_dir": OUTPUT_DIR,
        "output_base": output_base,
        "source_file_Z_age": BPASS_FILE,
        "cached_source_file_Z_age": "/dev/shm/colt_cache/spec_Z_age_cache.hdf5",
        "dust_model": DUST_MODEL,
        "dust_to_metal": dust_to_metal,
        "n_photons_per_star": n_photons_per_star,
        "n_photons_max": n_photons_max,
        "mu_north": f"[{lhat[0]:.10g}, {lhat[1]:.10g}, {lhat[2]:.10g}]",
        "n_pixels": n_pixels,
        "image_radius_bbox": 0.5,
        "output_escape_fractions": True,
        "output_bin_escape_fractions": True,
        "output_images": True,
        "output_bin_images": True,
        "output_mcrt_emission": True,
        "output_map": True,
        "n_side_map": 10,
        "output_mu": True,
        "n_mu": 100,
        "output_mu2": True,
        "output_photons": False,
        "verbose": False,
    }
    replacements.update(camera_replacements)

    used: set[str] = set()
    out_lines: list[str] = []
    key_re = re.compile(r"^#?\s*([A-Za-z0-9_]+)\s*:")
    with open(COLT_TEMPLATE, "r", encoding="utf-8") as handle:
        for line in handle:
            match = key_re.match(line)
            if match and match.group(1) in replacements:
                key = match.group(1)
                out_lines.append(f"{key}: {yaml_value(replacements[key])}\n")
                used.add(key)
            else:
                out_lines.append(line)
    missing = [key for key in replacements if key not in used]
    if missing:
        out_lines.append("\n# Fig. 14 camera-image overrides\n")
        for key in missing:
            out_lines.append(f"{key}: {yaml_value(replacements[key])}\n")

    config_path.write_text("".join(out_lines), encoding="utf-8")
    return RayRun(
        case=case,
        variant=variant,
        dust_to_metal=dust_to_metal,
        camera_mode=camera_mode,
        config_path=config_path,
        output_path=output_path,
    )


def ensure_ic(case: HaloCase, snap: int, rebuild: bool = False) -> Path:
    ICS_DIR.mkdir(parents=True, exist_ok=True)
    ic_path = Path(get_ic_path(str(ICS_DIR), snap, case.gid))
    if rebuild and ic_path.exists():
        ic_path.unlink()
    if ic_path.exists():
        return ic_path
    print(f"[IC] building snap={snap:03d} gid={case.gid}")
    built = COLT_THESAN.build_colt_ic(
        basePath=get_simpath(snap),
        snap=snap,
        gid=case.gid,
        mode="halo",
        rmax_factor=RMAX_FACTOR,
        out_dir=str(ICS_DIR.parent),
        out_tag=f"{snap:03d}_g{case.gid}",
        reader=None,
        verbose=True,
    )
    if built is None:
        raise RuntimeError(f"IC builder skipped gid={case.gid}; no valid source inside emission sphere")
    dest = Path(get_ic_path(str(ICS_DIR), snap, case.gid))
    dest.parent.mkdir(parents=True, exist_ok=True)
    Path(built).replace(dest)
    return dest


def run_colt_job(run: RayRun, colt_exe: Path, rerun: bool = False) -> None:
    if run.output_path.exists() and not rerun:
        print(f"[SKIP] {run.output_path.name}")
        return
    env = {
        **os.environ,
        "HDF5_USE_FILE_LOCKING": "FALSE",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{run.output_path.stem}.log"
    print(f"[COLT] {run.output_path.stem}")
    result = subprocess.run(
        [str(colt_exe), str(run.config_path)],
        cwd=str(WORK_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    log_path.write_text(
        "STDOUT\n======\n"
        + (result.stdout or "")
        + "\nSTDERR\n======\n"
        + (result.stderr or ""),
        encoding="utf-8",
    )
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout or "").splitlines()[-30:])
        raise RuntimeError(f"COLT failed for {run.output_path.name}; see {log_path}\n{tail}")
    if not run.output_path.exists():
        raise FileNotFoundError(f"COLT finished but output is missing: {run.output_path}")


def image_radius_pkpc(handle: h5py.File) -> float:
    if "image_radius" in handle:
        radius_cm = float(np.asarray(handle["image_radius"]))
    elif "image_radius_x" in handle:
        radius_cm = float(np.asarray(handle["image_radius_x"]))
    else:
        return 1.0
    return radius_cm / 3.0856775814913673e21


def read_camera(path: Path, variant: str, camera: int | None = None) -> CameraData:
    with h5py.File(path, "r", rdcc_nbytes=128 * 1024 * 1024) as handle:
        fescs = np.asarray(handle["f_escs"], dtype=np.float64) if "f_escs" in handle else np.array([0.0])
        if camera is None:
            camera = int(np.nanargmax(fescs)) if fescs.size else 0
        images = np.asarray(handle["images"], dtype=np.float64)
        images_int = np.asarray(handle["images_int"], dtype=np.float64) if "images_int" in handle else None
        bin_images = np.asarray(handle["bin_images"], dtype=np.float64) if "bin_images" in handle else None
        bin_edges_eV = np.asarray(handle["bin/edges_eV"], dtype=np.float64) if "bin/edges_eV" in handle else None
        radius = image_radius_pkpc(handle)
    return CameraData(
        variant=variant,
        path=path,
        camera=camera,
        fescs=fescs,
        images=images,
        images_int=images_int,
        bin_images=bin_images,
        bin_edges_eV=bin_edges_eV,
        image_radius_pkpc=radius,
    )


def finite_positive_percentiles(arrays: Iterable[np.ndarray], pct: tuple[float, float]) -> tuple[float, float]:
    vals = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=np.float64).ravel()
        flat = flat[np.isfinite(flat) & (flat > 0.0)]
        if flat.size:
            vals.append(flat)
    if not vals:
        return 1.0e-40, 1.0
    all_vals = np.concatenate(vals)
    lo, hi = np.nanpercentile(all_vals, pct)
    if not np.isfinite(lo) or lo <= 0.0:
        lo = max(float(np.nanmin(all_vals[all_vals > 0.0])), 1.0e-40)
    if not np.isfinite(hi) or hi <= lo:
        hi = lo * 1.0e4
    return float(lo), float(hi)


def display_smooth(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if DISPLAY_SMOOTH_PIX <= 0.0 or arr.size == 0:
        return arr
    finite = np.isfinite(arr)
    if not np.any(finite):
        return arr
    filled = np.where(finite, arr, 0.0)
    weight = gaussian_filter(finite.astype(float), DISPLAY_SMOOTH_PIX, mode="nearest")
    smoothed = gaussian_filter(filled, DISPLAY_SMOOTH_PIX, mode="nearest")
    return np.divide(smoothed, weight, out=np.full_like(smoothed, np.nan), where=weight > 0.0)


def positive_percentile(image: np.ndarray, pct: float, fallback: float = 1.0) -> float:
    arr = np.asarray(image, dtype=np.float64)
    vals = arr[np.isfinite(arr) & (arr > 0.0)]
    if vals.size == 0:
        return fallback
    out = float(np.nanpercentile(vals, pct))
    return out if np.isfinite(out) and out > 0.0 else fallback


def normalize_by_vmax(image: np.ndarray, vmax: float) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if not np.isfinite(vmax) or vmax <= 0.0:
        return np.full_like(arr, np.nan)
    out = arr / vmax
    out = np.where(np.isfinite(out) & (out > 0.0), out, np.nan)
    return np.clip(out, 0.0, 1.0)


def copy_cmap(name: str, bad: str = "#050505"):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(bad)
    cmap.set_under(bad)
    return cmap


def selected_image(data: CameraData, key: str) -> np.ndarray:
    if key == "escaped":
        return np.asarray(data.images[data.camera], dtype=np.float64)
    if key == "intrinsic":
        if data.images_int is not None:
            return np.asarray(data.images_int[data.camera], dtype=np.float64)
        return np.asarray(data.images[data.camera], dtype=np.float64)
    if key == "hardness":
        if data.bin_images is None:
            return np.full_like(data.images[data.camera], np.nan)
        bins = np.asarray(data.bin_images[data.camera], dtype=np.float64)
        if data.bin_edges_eV is not None and data.bin_edges_eV.size == bins.shape[-1] + 1:
            hard_mask = np.asarray(data.bin_edges_eV[:-1] >= 24.59)
            total = np.sum(bins, axis=-1)
            hard = np.sum(bins[..., hard_mask], axis=-1)
        elif data.bin_edges_eV is not None and data.bin_edges_eV.size == bins.shape[0] + 1:
            hard_mask = np.asarray(data.bin_edges_eV[:-1] >= 24.59)
            total = np.sum(bins, axis=0)
            hard = np.sum(bins[hard_mask, ...], axis=0)
        elif bins.ndim == 3 and bins.shape[-1] <= 8:
            total = np.sum(bins, axis=-1)
            hard = np.sum(bins[..., 1:], axis=-1) if bins.shape[-1] > 1 else np.zeros_like(total)
        elif bins.ndim == 3 and bins.shape[0] <= 8:
            total = np.sum(bins, axis=0)
            hard = np.sum(bins[1:, ...], axis=0) if bins.shape[0] > 1 else np.zeros_like(total)
        else:
            total = np.sum(bins, axis=-1)
            hard = np.sum(bins[..., 1:], axis=-1) if bins.shape[-1] > 1 else np.zeros_like(total)
        return np.divide(hard, total, out=np.full_like(total, np.nan), where=total > 0.0)
    raise KeyError(key)


def draw_star_centroid_arrow(ax: plt.Axes, data: CameraData, image: np.ndarray) -> None:
    """Mark the brightest pixel direction within the camera image."""
    if image.size == 0 or not np.any(np.isfinite(image)):
        return
    arr = np.asarray(image, dtype=np.float64)
    if np.nanmax(arr) <= 0.0:
        return
    iy, ix = np.unravel_index(np.nanargmax(arr), arr.shape)
    ny, nx = arr.shape
    x = -data.image_radius_pkpc + (ix + 0.5) * (2.0 * data.image_radius_pkpc / nx)
    y = -data.image_radius_pkpc + (iy + 0.5) * (2.0 * data.image_radius_pkpc / ny)
    ax.plot(x, y, marker="x", ms=3.0, mew=0.75, color="white", alpha=0.9)


def plot_raytraced(
    cases: list[HaloCase],
    runs: dict[tuple[str, str], RayRun],
    snap: int,
    camera_mode: str,
) -> Path:
    setup_style()
    data: dict[tuple[str, str], CameraData] = {}
    for case in cases:
        dtm = read_camera(runs[(case.key, "dtm")].output_path, "dtm")
        dustfree = read_camera(runs[(case.key, "dustfree")].output_path, "dustfree", camera=dtm.camera)
        data[(case.key, "dtm")] = dtm
        data[(case.key, "dustfree")] = dustfree

    fig_height = 1.58 * len(cases) + 0.62
    fig, axes = plt.subplots(len(cases), 5, figsize=(8.35, fig_height), constrained_layout=False)
    if len(cases) == 1:
        axes = axes[None, :]
    column_titles = [
        "Intrinsic",
        "Escaped DTM",
        "Escaped dust-free",
        "Dust attenuation",
        "Camera fesc",
    ]
    for ax, title in zip(axes[0], column_titles):
        ax.set_title(title, pad=2.6, fontsize=8.4)

    norm_sb = mcolors.PowerNorm(gamma=0.50, vmin=0.0, vmax=1.0)
    norm_ratio = mcolors.Normalize(0.0, 1.0)
    cm_sb = copy_cmap("magma")
    cm_ratio = mcolors.LinearSegmentedColormap.from_list(
        "dust_attenuation", ["#050505", "#243b72", "#2aa7b8", "#f6d365", "#fff6a9"]
    )
    cm_ratio.set_bad("#050505")
    last_ims = [None] * 5

    for row, case in enumerate(cases):
        dtm = data[(case.key, "dtm")]
        dustfree = data[(case.key, "dustfree")]
        intrinsic = display_smooth(selected_image(dtm, "intrinsic"))
        escaped_dtm = display_smooth(selected_image(dtm, "escaped"))
        escaped_free = display_smooth(selected_image(dustfree, "escaped"))
        sb_vmax = positive_percentile(np.concatenate([intrinsic.ravel(), escaped_dtm.ravel(), escaped_free.ravel()]), 99.55)
        intrinsic_norm = normalize_by_vmax(intrinsic, sb_vmax)
        escaped_dtm_norm = normalize_by_vmax(escaped_dtm, sb_vmax)
        escaped_free_norm = normalize_by_vmax(escaped_free, sb_vmax)
        transmission = np.divide(
            escaped_dtm,
            escaped_free,
            out=np.full_like(escaped_dtm, np.nan),
            where=np.isfinite(escaped_free) & (escaped_free > 0.0),
        )
        ratio = 1.0 - np.clip(transmission, 0.0, 1.0)
        ratio = np.where(escaped_free > 2.0e-3 * sb_vmax, ratio, np.nan)

        panels = [
            (intrinsic_norm, norm_sb, cm_sb),
            (escaped_dtm_norm, norm_sb, cm_sb),
            (escaped_free_norm, norm_sb, cm_sb),
            (ratio, norm_ratio, cm_ratio),
        ]
        extent = (-dtm.image_radius_pkpc, dtm.image_radius_pkpc, -dtm.image_radius_pkpc, dtm.image_radius_pkpc)
        for col, (image, norm, cmap) in enumerate(panels):
            ax = axes[row, col]
            shown = np.asarray(image, dtype=np.float64)
            if isinstance(norm, mcolors.LogNorm):
                shown = np.where(shown > 0.0, shown, np.nan)
            im = ax.imshow(
                shown.T,
                origin="lower",
                extent=extent,
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
                rasterized=True,
            )
            last_ims[col] = im
            ax.set_facecolor("#050505")
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.55)
                spine.set_color("#c8c8c8")

        axq = axes[row, 4]
        cams = np.arange(dtm.fescs.size)
        f_dtm = F_ESC_CLOUD * np.asarray(dtm.fescs, dtype=np.float64)
        f_free = F_ESC_CLOUD * np.asarray(dustfree.fescs, dtype=np.float64)
        axq.set_facecolor("#fbfbfb")
        axq.plot(cams, f_free, color="#2b6cb0", lw=1.05, marker="o", ms=2.8, mfc="white", label="dust-free")
        axq.plot(cams, f_dtm, color="#c2412d", lw=1.25, marker="o", ms=2.8, label="DTM")
        axq.axvline(dtm.camera, color="0.25", lw=0.6, ls=":", zorder=0)
        axq.set_xlim(-0.3, max(7.3, cams.size - 0.7))
        ymax = max(0.18, 1.08 * float(np.nanmax([np.nanmax(f_dtm), np.nanmax(f_free)])))
        axq.set_ylim(0.0, min(0.205, ymax))
        axq.set_xticks([0, 2, 4, 6])
        axq.set_yticks([0.0, 0.09, 0.18])
        axq.set_yticklabels([])
        if row != len(cases) - 1:
            axq.set_xticklabels([])
        else:
            axq.set_xlabel("camera", labelpad=1.0, fontsize=6.6)
        axq.tick_params(labelsize=5.9, length=2.2, width=0.55)
        for spine in axq.spines.values():
            spine.set_linewidth(0.55)
            spine.set_color("0.35")
        selected_free = f_free[dtm.camera] if dtm.camera < f_free.size else np.nan
        selected_dtm = f_dtm[dtm.camera] if dtm.camera < f_dtm.size else np.nan
        if np.isfinite(selected_free) and selected_free > 0.0 and np.isfinite(selected_dtm):
            loss = max(0.0, float(1.0 - selected_dtm / selected_free))
            loss_label = "dust loss <3%" if loss < 0.03 else f"dust loss {100.0 * loss:.0f}%"
            axq.text(
                0.05,
                0.92,
                loss_label,
                transform=axq.transAxes,
                ha="left",
                va="top",
                fontsize=5.9,
                color="0.15",
            )
        if row == 0:
            axq.legend(loc="lower left", fontsize=5.7, frameon=False, handlelength=1.6, borderaxespad=0.5)

        axes[row, 0].text(
            0.035,
            0.965,
            f"{case.title}\n"
            + rf"gid={case.gid}, $\log M_{{\rm h}}={case.log_mhalo:.2f}$"
            + "\n"
            + rf"global $f_{{\rm esc}}={case.fesc:.3f}$",
            transform=axes[row, 0].transAxes,
            ha="left",
            va="top",
            color="white",
            fontsize=6.25,
            bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.28, "pad": 0.9},
        )
        axes[row, 1].text(
            0.965,
            0.055,
            rf"cam {dtm.camera}, $f_{{\rm esc}}={F_ESC_CLOUD * dtm.fescs[dtm.camera]:.3f}$",
            transform=axes[row, 1].transAxes,
            ha="right",
            va="bottom",
            color="white",
            fontsize=5.9,
            bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.32, "pad": 0.75},
        )

    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.034, right=0.918, top=0.91, bottom=0.065, wspace=0.018, hspace=0.018)
    cbar_specs = [
        (last_ims[1], "SB", 0.932),
        (last_ims[3], "dust", 0.960),
    ]
    for im, label, x0 in cbar_specs:
        if im is None:
            continue
        cax = fig.add_axes([x0, 0.15, 0.012, 0.68])
        cbar = fig.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=5.7, width=0.5, length=2)
        cbar.ax.set_title(label, fontsize=6.2, pad=2.0)
        cbar.set_ticks([0.0, 0.5, 1.0])

    z = None
    try:
        z, _ = select_cases(snap)
    except Exception:
        pass
    suffix = f"_z{z:.2f}".replace(".", "p") if isinstance(z, float) else ""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mode_tag = "" if camera_mode == "poly8" else f"_{camera_mode}"
    out_base = FIG_DIR / f"fig14_escape_channel_mechanism_raytraced{mode_tag}{suffix}"
    fig.savefig(out_base.with_suffix(".png"))
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)

    summary = out_base.with_suffix(".txt")
    with summary.open("w", encoding="utf-8") as handle:
        handle.write("Ray-traced Fig. 14 camera-image summary\n")
        handle.write(f"snap={snap}, z={z}\n")
        handle.write(f"camera_mode={camera_mode}\n")
        for case in cases:
            dtm = data[(case.key, "dtm")]
            free = data[(case.key, "dustfree")]
            handle.write(
                f"{case.key}: gid={case.gid}, camera={dtm.camera}, "
                f"DTM camera fesc={F_ESC_CLOUD * dtm.fescs[dtm.camera]:.6g}, "
                f"dustfree camera fesc={F_ESC_CLOUD * free.fescs[free.camera]:.6g}, "
                f"catalog global fesc={case.fesc:.6g}\n"
            )
    return out_base.with_suffix(".pdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snap", type=int, default=80)
    parser.add_argument("--max-cases", type=int, default=3, help="Use only the first N selected cases")
    parser.add_argument("--n-pixels", type=int, default=160)
    parser.add_argument("--n-photons-per-star", type=int, default=500)
    parser.add_argument("--n-photons-max", type=int, default=3_000_000)
    parser.add_argument("--variants", nargs="+", default=["dtm", "dustfree"], choices=["dtm", "dustfree"])
    parser.add_argument(
        "--camera-mode",
        default="poly8",
        choices=["poly8", "lhat"],
        help="poly8 uses the legacy eight COLT cameras; lhat uses one camera exactly along L_hat.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for COLT camera HDF5 outputs.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for COLT stdout/stderr logs; defaults to OUTPUT_DIR.parent/logs.",
    )
    parser.add_argument("--rerun", action="store_true", help="Rerun COLT even when output files already exist")
    parser.add_argument("--rebuild-ics", action="store_true")
    parser.add_argument("--plot-only", action="store_true", help="Only draw from existing COLT camera outputs")
    return parser.parse_args()


def main() -> None:
    global OUTPUT_DIR, LOG_DIR
    args = parse_args()
    OUTPUT_DIR = Path(args.output_dir).expanduser()
    LOG_DIR = Path(args.log_dir).expanduser() if args.log_dir is not None else OUTPUT_DIR.parent / "logs"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    z, cases_all = select_cases(args.snap)
    cases = cases_all[: max(1, args.max_cases)]
    colt_exe = choose_colt_exe()
    print(f"[INFO] using COLT: {colt_exe}")
    print(f"[INFO] cases: {', '.join(f'{case.key}:g{case.gid}' for case in cases)}")

    runs: dict[tuple[str, str], RayRun] = {}
    for case in cases:
        try:
            ic_path = ensure_ic(case, args.snap, rebuild=args.rebuild_ics)
        except Exception as exc:
            print(f"[WARN] skipping {case.key}:g{case.gid}; IC build failed: {exc}")
            continue
        variants = {}
        if "dtm" in args.variants:
            variants["dtm"] = float(dtm_formula(z))
        if "dustfree" in args.variants:
            variants["dustfree"] = 0.0
        for variant, dust_to_metal in variants.items():
            run = write_colt_config(
                snap=args.snap,
                gid=case.gid,
                case=case,
                variant=variant,
                ic_path=ic_path,
                dust_to_metal=dust_to_metal,
                camera_mode=args.camera_mode,
                n_pixels=args.n_pixels,
                n_photons_per_star=args.n_photons_per_star,
                n_photons_max=args.n_photons_max,
            )
            runs[(case.key, variant)] = run
            if not args.plot_only:
                try:
                    run_colt_job(run, colt_exe, rerun=args.rerun)
                except Exception as exc:
                    runs.pop((case.key, variant), None)
                    print(f"[WARN] skipping {case.key}:g{case.gid} {variant}; COLT failed: {exc}")

    if {"dtm", "dustfree"}.issubset(set(args.variants)):
        output = plot_raytraced(cases, runs, args.snap, args.camera_mode)
        print(f"[DONE] {output}")
    else:
        print("[DONE] COLT camera outputs written; skipped DTM/dustfree comparison plot")


if __name__ == "__main__":
    main()
