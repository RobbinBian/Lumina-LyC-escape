#!/usr/bin/env python3
"""
Figure-12-style sightline anisotropy diagnostics for massive-map halos.

The angular diagnostics use the HEALPix `map` dataset stored for the massive
halo subset.  The z=11.9 snapshot is kept as a requested atlas column, but the
current merged catalog does not contain angular-map datasets for that snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import (
    FixedLocator,
    FixedFormatter,
    FuncFormatter,
    FormatStrFormatter,
    LogFormatterMathtext,
    LogLocator,
    NullFormatter,
)


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "fig12_sightline_anisotropy_dtm_v3_cloud018.npz"

# Use four requested snapshots with available angular-map samples and reasonable
# redshift spacing.  024/036 have no map datasets; 048 has only three maps.
SNAPS = (57, 80, 97, 121)
VARIANT = "dtm"
MASS_UNIT_KEY = "HubbleParam"
F_ESC_CLOUD = 0.18

# A finer x-bin width makes the 2D cells closer to square in display space
# for the current atlas aspect ratio.
LOGM_EDGES = np.arange(11.0, 13.36, 0.04)
M_EDGES = 10.0**LOGM_EDGES
M_CENTERS = 10.0 ** (0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:]))
MIN_LINE_COUNT = 8


@dataclass
class SnapAngularMetrics:
    snap: int
    z: float
    log_mhalo: np.ndarray
    p_above_mean: np.ndarray
    sigma_esc: np.ndarray
    sigma_over_mean: np.ndarray
    half_flux_area: np.ndarray
    gini: np.ndarray


@dataclass(frozen=True)
class MetricSpec:
    key: str
    ylabel: str
    edges: np.ndarray
    log_y: bool
    cmap: str
    tick_values: tuple[float, ...] | None = None
    tick_labels: tuple[str, ...] | None = None


METRICS = (
    MetricSpec(
        key="p_above_mean",
        ylabel=r"$P(f_{\rm esc}>\langle f_{\rm esc}\rangle)$",
        edges=np.logspace(-2.2, 0.0, 56),
        log_y=True,
        cmap="PuBuGn",
        tick_values=(0.45, 0.55, 0.65),
        tick_labels=(r"$0.45$", r"$0.55$", r"$0.65$"),
    ),
    MetricSpec(
        key="sigma_esc",
        ylabel=r"$\sigma_{\rm esc}$",
        edges=np.logspace(-3.0, np.log10(0.08), 76),
        log_y=True,
        cmap="magma",
        tick_values=(0.005, 0.01, 0.03, 0.06),
        tick_labels=(r"$0.005$", r"$0.01$", r"$0.03$", r"$0.06$"),
    ),
    MetricSpec(
        key="sigma_over_mean",
        ylabel=r"$\sigma_{\rm esc}/\langle f_{\rm esc}\rangle$",
        edges=np.logspace(-1.3, 0.7, 51),
        log_y=True,
        cmap="plasma",
        tick_values=(0.06, 0.10, 0.20, 0.30),
        tick_labels=(r"$0.06$", r"$0.10$", r"$0.20$", r"$0.30$"),
    ),
    MetricSpec(
        key="half_flux_area",
        ylabel=r"$A_{50}$",
        edges=np.logspace(-2.2, np.log10(0.62), 51),
        log_y=True,
        cmap="viridis",
        tick_values=(0.38, 0.42, 0.46, 0.48),
        tick_labels=(r"$0.38$", r"$0.42$", r"$0.46$", r"$0.48$"),
    ),
    MetricSpec(
        key="gini",
        ylabel="Gini coefficient",
        edges=np.linspace(0.0, 1.0, 26),
        log_y=False,
        cmap="YlGnBu",
        tick_values=(0.0, 0.1, 0.2),
        tick_labels=(r"$0.0$", r"$0.1$", r"$0.2$"),
    ),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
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


def catalog_path(snap: int, variant: str = VARIANT) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def scalar_indices_for_massive(handle: h5py.File) -> np.ndarray:
    gid = handle["gid"]
    massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
    idx = np.searchsorted(gid, massive_gid)
    ok = (idx < gid.shape[0]) & (gid[idx] == massive_gid)
    if not np.all(ok):
        missing = int(np.count_nonzero(~ok))
        raise RuntimeError(f"Could not match {missing} massive_gid entries")
    return idx.astype(np.int64, copy=False)


def half_flux_area(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 0.0, None)
    sorted_desc = np.sort(clipped, axis=1)[:, ::-1]
    total = sorted_desc.sum(axis=1)
    cumsum = np.cumsum(sorted_desc, axis=1)
    hit = cumsum >= 0.5 * total[:, None]
    first = np.argmax(hit, axis=1) + 1
    return np.divide(first, values.shape[1], out=np.full(total.shape, np.nan), where=total > 0.0)


def gini_rows(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 0.0, None)
    sorted_asc = np.sort(clipped, axis=1)
    total = sorted_asc.sum(axis=1)
    n_pix = values.shape[1]
    ii = np.arange(1, n_pix + 1, dtype=np.float64)
    return np.divide(
        2.0 * (sorted_asc * ii).sum(axis=1),
        n_pix * total,
        out=np.full(total.shape, np.nan),
        where=total > 0.0,
    ) - (n_pix + 1.0) / n_pix


def load_one_snapshot(snap: int) -> SnapAngularMetrics:
    path = catalog_path(snap)
    print(f"[read] snap{snap:03d} {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=384 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        if "map" not in handle or "massive_gid" not in handle:
            print(f"[skip] snap{snap:03d}: no angular map datasets", flush=True)
            empty = np.array([], dtype=np.float64)
            return SnapAngularMetrics(snap, z, empty, empty, empty, empty, empty, empty)

        h = float(handle.attrs[MASS_UNIT_KEY])
        mass_unit = 1.0e10 / h
        idx = scalar_indices_for_massive(handle)
        mhalo = np.asarray(handle["M_200"][idx], dtype=np.float64) * mass_unit
        maps = np.asarray(handle["map"][:], dtype=np.float32)

    maps = F_ESC_CLOUD * np.clip(maps, 0.0, None)
    mean = np.mean(maps, axis=1, dtype=np.float64)
    sigma = np.std(maps, axis=1, dtype=np.float64)
    p_above = np.mean(maps > mean[:, None], axis=1)
    sigma_over = np.divide(sigma, mean, out=np.full_like(mean, np.nan), where=mean > 0.0)

    valid = (
        np.isfinite(mhalo)
        & (mhalo > 0.0)
        & np.isfinite(mean)
        & (mean > 0.0)
        & np.isfinite(sigma)
    )
    return SnapAngularMetrics(
        snap=snap,
        z=z,
        log_mhalo=np.log10(mhalo[valid]),
        p_above_mean=p_above[valid],
        sigma_esc=sigma[valid],
        sigma_over_mean=sigma_over[valid],
        half_flux_area=half_flux_area(maps)[valid],
        gini=gini_rows(maps)[valid],
    )


def save_cache(rows: list[SnapAngularMetrics]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"snaps": np.asarray([row.snap for row in rows], dtype=np.int32)}
    for row in rows:
        prefix = f"snap{row.snap:03d}_"
        payload[prefix + "z"] = np.asarray(row.z, dtype=np.float64)
        payload[prefix + "log_mhalo"] = row.log_mhalo
        payload[prefix + "p_above_mean"] = row.p_above_mean
        payload[prefix + "sigma_esc"] = row.sigma_esc
        payload[prefix + "sigma_over_mean"] = row.sigma_over_mean
        payload[prefix + "half_flux_area"] = row.half_flux_area
        payload[prefix + "gini"] = row.gini
    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)


def load_cache() -> list[SnapAngularMetrics]:
    if not CACHE.exists():
        rows = [load_one_snapshot(snap) for snap in SNAPS]
        save_cache(rows)
        return rows

    with np.load(CACHE, allow_pickle=False) as data:
        if tuple(np.asarray(data["snaps"], dtype=int)) != SNAPS:
            rows = [load_one_snapshot(snap) for snap in SNAPS]
            save_cache(rows)
            return rows
        rows = []
        for snap in np.asarray(data["snaps"], dtype=int):
            prefix = f"snap{snap:03d}_"
            rows.append(
                SnapAngularMetrics(
                    snap=snap,
                    z=float(data[prefix + "z"]),
                    log_mhalo=np.asarray(data[prefix + "log_mhalo"], dtype=np.float64),
                    p_above_mean=np.asarray(data[prefix + "p_above_mean"], dtype=np.float64),
                    sigma_esc=np.asarray(data[prefix + "sigma_esc"], dtype=np.float64),
                    sigma_over_mean=np.asarray(data[prefix + "sigma_over_mean"], dtype=np.float64),
                    half_flux_area=np.asarray(data[prefix + "half_flux_area"], dtype=np.float64),
                    gini=np.asarray(data[prefix + "gini"], dtype=np.float64),
                )
            )
    print(f"[cache] {CACHE}", flush=True)
    return rows


def conditional_histogram(
    log_mhalo: np.ndarray,
    y: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    x = 10.0**log_mhalo
    valid = (
        np.isfinite(x)
        & (x >= M_EDGES[0])
        & (x < M_EDGES[-1])
        & np.isfinite(y)
        & (y >= y_edges[0])
        & (y < y_edges[-1])
    )
    hist = np.histogram2d(x[valid], y[valid], bins=[M_EDGES, y_edges])[0]
    col_sum = hist.sum(axis=1, keepdims=True)
    freq = np.divide(hist, col_sum, out=np.zeros_like(hist), where=col_sum > 0.0)
    return freq


def percentile_ridge(
    log_mhalo: np.ndarray,
    y: np.ndarray,
    *,
    min_count: int = MIN_LINE_COUNT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p16 = np.full(M_CENTERS.size, np.nan)
    med = np.full(M_CENTERS.size, np.nan)
    p84 = np.full(M_CENTERS.size, np.nan)
    count = np.zeros(M_CENTERS.size, dtype=np.int64)
    x = 10.0**log_mhalo
    for i, (lo, hi) in enumerate(zip(M_EDGES[:-1], M_EDGES[1:])):
        sel = (x >= lo) & (x < hi) & np.isfinite(y)
        count[i] = int(np.count_nonzero(sel))
        if count[i] >= min_count:
            p16[i], med[i], p84[i] = np.nanpercentile(y[sel], [16, 50, 84])
    return p16, med, p84, count


def edge_suppressed_log_formatter(col_index: int, n_cols: int) -> FuncFormatter:
    formatter = LogFormatterMathtext(base=10.0)

    def _format(value: float, pos: int | None = None) -> str:
        if col_index > 0 and np.isclose(value, 1.0e11):
            return ""
        if col_index < n_cols - 1 and np.isclose(value, 1.0e13):
            return ""
        return formatter(value)

    return FuncFormatter(_format)


def apply_axis_style(
    ax: plt.Axes,
    spec: MetricSpec,
    *,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    row_index: int,
    col_index: int,
    n_rows: int,
    n_cols: int,
) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*x_limits)
    ax.xaxis.set_major_locator(FixedLocator([1e11, 1e12, 1e13]))
    ax.xaxis.set_major_formatter(edge_suppressed_log_formatter(col_index, n_cols))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_on()
    ax.tick_params(which="major", direction="in", top=True, right=True, length=5.0, width=0.82)
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=2.7, width=0.68)

    if spec.log_y:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_yscale("linear")
    if spec.tick_values is not None:
        ax.yaxis.set_major_locator(FixedLocator(spec.tick_values))
        if spec.tick_labels is not None:
            ax.yaxis.set_major_formatter(FixedFormatter(list(spec.tick_labels)))
        else:
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_ylim(*y_limits)

    if row_index == 0:
        ax.xaxis.set_label_position("top")
        ax.tick_params(labeltop=True, labelbottom=False)
        ax.set_xlabel(r"$M_{\rm halo}\ ({\rm M}_{\odot})$")
    elif row_index == n_rows - 1:
        ax.tick_params(labeltop=False, labelbottom=True)
        ax.set_xlabel(r"$M_{\rm halo}\ ({\rm M}_{\odot})$")
    else:
        ax.tick_params(labeltop=False, labelbottom=False)

    if col_index > 0:
        ax.set_yticklabels([])


def plot(rows: list[SnapAngularMetrics]) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid_rows = [row for row in rows if row.log_mhalo.size > 0]
    all_logm = np.concatenate([row.log_mhalo for row in valid_rows])
    x_limits = (
        10.0**11.0,
        10.0 ** (float(np.nanpercentile(all_logm, 99)) + 0.05),
    )
    y_limits = {
        "p_above_mean": (0.43, 0.70),
        "sigma_esc": (0.004, 0.07),
        "sigma_over_mean": (0.05, 0.34),
        "half_flux_area": (0.37, 0.50),
        "gini": (0.0, 0.22),
    }

    fig, axes = plt.subplots(
        len(METRICS),
        len(SNAPS),
        figsize=(7.3, 7.6),
        sharex=False,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.090, right=0.845, bottom=0.080, top=0.925, wspace=0.0, hspace=0.0)

    row_meshes = [None for _ in METRICS]
    row_norm = LogNorm(vmin=1.0e-3, vmax=1.0)
    rows_by_snap = {row.snap: row for row in rows}

    for col, snap in enumerate(SNAPS):
        row_data = rows_by_snap[snap]
        for r, spec in enumerate(METRICS):
            ax = axes[r, col]
            y = getattr(row_data, spec.key)
            if y.size:
                freq = conditional_histogram(row_data.log_mhalo, y, spec.edges)
                masked = np.ma.masked_where(freq.T <= 0.0, freq.T)
                mesh = ax.pcolormesh(
                    M_EDGES,
                    spec.edges,
                    masked,
                    cmap=spec.cmap,
                    norm=row_norm,
                    shading="auto",
                    rasterized=True,
                )
                row_meshes[r] = mesh
                p16, med, p84, count = percentile_ridge(row_data.log_mhalo, y)
                ok = np.isfinite(med)
                ax.plot(M_CENTERS[ok], med[ok], color="black", lw=1.15)
                ax.plot(M_CENTERS[ok], p16[ok], color="black", lw=0.80, ls="--")
                ax.plot(M_CENTERS[ok], p84[ok], color="black", lw=0.80, ls="--")
            else:
                ax.text(
                    0.50,
                    0.50,
                    "no angular-map\nsample",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    color="0.35",
                )
            apply_axis_style(
                ax,
                spec,
                x_limits=x_limits,
                y_limits=y_limits[spec.key],
                row_index=r,
                col_index=col,
                n_rows=len(METRICS),
                n_cols=len(SNAPS),
            )
            if col == 0:
                ax.set_ylabel(spec.ylabel)
            if r == 0:
                ax.text(
                    0.94,
                    0.12,
                    rf"$z={row_data.z:.1f}$",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                )

    for r, mesh in enumerate(row_meshes):
        if mesh is None:
            continue
        bbox = axes[r, -1].get_position()
        cax = fig.add_axes([bbox.x1 + 0.006, bbox.y0, 0.016, bbox.height])
        cb = fig.colorbar(mesh, cax=cax)
        cb.set_ticks([1.0e-3, 1.0e-2, 1.0e-1, 1.0])
        cb.set_ticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
        cb.set_label("Conditional frequency", fontsize=8.0)
        cb.ax.tick_params(labelsize=7.0, direction="in", length=3.0)

    axes[0, 1].plot([], [], color="black", lw=1.15, label="Median")
    axes[0, 1].plot([], [], color="black", lw=0.80, ls="--", label=r"$16$--$84$ pct.")
    axes[0, 1].legend(loc="lower left", fontsize=7.2, handlelength=1.8, labelspacing=0.20, frameon=False)

    out = OUT_DIR / "fig12_sightline_anisotropy_massive_maps.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def write_summary(rows: list[SnapAngularMetrics]) -> None:
    out = OUT_DIR / "fig12_sightline_anisotropy_massive_maps_summary.txt"
    lines = [
        "Figure 12 sightline anisotropy massive-map sample",
        "=" * 56,
        f"variant: {VARIANT}",
        f"fesc_cloud_factor: {F_ESC_CLOUD:.3f}",
        "metrics are derived from the catalog HEALPix map dataset",
        "",
        "snap  z       Nmap    logMhalo_p16_p50_p84  PgtMean_p50  sigma_p50  sigma/mean_p50  A50_p50  Gini_p50",
    ]
    for row in rows:
        if row.log_mhalo.size == 0:
            lines.append(f"{row.snap:03d}  {row.z:5.2f}       0    no angular map datasets")
            continue
        logm = np.nanpercentile(row.log_mhalo, [16, 50, 84])
        lines.append(
            f"{row.snap:03d}  {row.z:5.2f}  {row.log_mhalo.size:6,d}    "
            f"{logm[0]:5.2f},{logm[1]:5.2f},{logm[2]:5.2f}       "
            f"{np.nanmedian(row.p_above_mean):7.3f}    "
            f"{np.nanmedian(row.sigma_esc):8.3f}       "
            f"{np.nanmedian(row.sigma_over_mean):8.3f}     "
            f"{np.nanmedian(row.half_flux_area):7.3f}   "
            f"{np.nanmedian(row.gini):7.3f}"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)


def main() -> None:
    rows = load_cache()
    plot(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
