#!/usr/bin/env python3
"""Fig. 12 style sightline statistics from merged catalogs plus raw partials.

This is a no-merge fast path for the stratified Fig. 12 supplement.  It reads
available angular `map` datasets from the main merged catalogs and, when
present, directly from `catalogs_fig12_supplement/partial_snapXXX/partial*.hdf5`.
The supplement partials are matched back to the main catalog by gid for Mhalo.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator, NullFormatter


ROOT = Path(__file__).resolve().parents[2]
MAIN_CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
SUPP_CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_fig12_supplement")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "fig12_sightline_anisotropy_direct_partials_v1.npz"

SNAPS = (36, 57, 80, 121)
F_ESC_CLOUD = 0.18
LOGM_EDGES = np.arange(8.0, 12.5 + 0.10, 0.10)
M_EDGES = 10.0**LOGM_EDGES
M_CENTERS = 10.0 ** (0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:]))
MIN_LINE_COUNT = 12


@dataclass
class SnapRows:
    snap: int
    z: float
    gid: np.ndarray
    log_mhalo: np.ndarray
    p_above_mean: np.ndarray
    sigma_esc: np.ndarray
    sigma_over_mean: np.ndarray
    half_flux_area: np.ndarray
    gini: np.ndarray
    source: np.ndarray


@dataclass(frozen=True)
class MetricSpec:
    key: str
    ylabel: str
    edges: np.ndarray
    log_y: bool
    cmap: str
    ylim: tuple[float, float]
    yticks: tuple[float, ...]


METRICS = (
    MetricSpec(
        "p_above_mean",
        r"$P(f_{\rm esc}>\langle f_{\rm esc}\rangle)$",
        np.logspace(-3.0, 0.0, 64),
        True,
        "PuBuGn",
        (1.0e-3, 1.0),
        (1.0e-2, 1.0e-1, 1.0),
    ),
    MetricSpec(
        "sigma_esc",
        r"$\sigma_{\rm esc}$",
        np.logspace(-4.0, np.log10(0.18), 70),
        True,
        "magma",
        (1.0e-4, 0.18),
        (1.0e-3, 1.0e-2, 1.0e-1),
    ),
    MetricSpec(
        "sigma_over_mean",
        r"$\sigma_{\rm esc}/\langle f_{\rm esc}\rangle$",
        np.logspace(-1.0, 1.5, 64),
        True,
        "plasma",
        (1.0e-1, 30.0),
        (1.0e-1, 1.0, 10.0),
    ),
    MetricSpec(
        "half_flux_area",
        r"$A_{50}$",
        np.logspace(-3.0, np.log10(0.65), 64),
        True,
        "viridis",
        (1.0e-3, 0.65),
        (1.0e-2, 1.0e-1, 0.5),
    ),
    MetricSpec(
        "gini",
        "Gini coefficient",
        np.linspace(0.0, 1.0, 64),
        False,
        "YlGnBu",
        (0.0, 1.0),
        (0.0, 0.5, 1.0),
    ),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.80,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.dpi": 330,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main_catalog_path(snap: int) -> Path:
    return MAIN_CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def supplement_partial_dir(snap: int) -> Path:
    return SUPP_CATALOG_DIR / f"partial_snap{snap:03d}"


def catalog_mass_lookup(snap: int) -> tuple[float, np.ndarray, np.ndarray]:
    path = main_catalog_path(snap)
    with h5py.File(path, "r", rdcc_nbytes=384 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        mass_unit = 1.0e10 / float(handle.attrs["HubbleParam"])
        gid = np.asarray(handle["gid"][:], dtype=np.int64)
        mhalo = np.asarray(handle["M_200"][:], dtype=np.float64) * mass_unit
    order = np.argsort(gid)
    return z, gid[order], mhalo[order]


def match_mass(gid_query: np.ndarray, gid_sorted: np.ndarray, mhalo_sorted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.searchsorted(gid_sorted, gid_query)
    ok = (pos < gid_sorted.size) & (gid_sorted[np.minimum(pos, gid_sorted.size - 1)] == gid_query)
    mhalo = np.full(gid_query.shape, np.nan, dtype=np.float64)
    mhalo[ok] = mhalo_sorted[pos[ok]]
    return mhalo, ok


def angular_metrics(maps_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    maps = F_ESC_CLOUD * np.clip(np.asarray(maps_raw, dtype=np.float32), 0.0, None)
    mean = np.mean(maps, axis=1, dtype=np.float64)
    sigma = np.std(maps, axis=1, dtype=np.float64)
    p_above = np.mean(maps > mean[:, None], axis=1)
    sigma_over = np.divide(sigma, mean, out=np.full_like(mean, np.nan), where=mean > 0.0)

    sorted_desc = np.sort(maps, axis=1)[:, ::-1]
    total_desc = np.sum(sorted_desc, axis=1, dtype=np.float64)
    cumsum = np.cumsum(sorted_desc, axis=1, dtype=np.float64)
    hit = cumsum >= 0.5 * total_desc[:, None]
    first = np.argmax(hit, axis=1) + 1
    a50 = np.divide(first, maps.shape[1], out=np.full(total_desc.shape, np.nan), where=total_desc > 0.0)

    sorted_asc = np.sort(maps, axis=1)
    total_asc = np.sum(sorted_asc, axis=1, dtype=np.float64)
    n_pix = maps.shape[1]
    ii = np.arange(1, n_pix + 1, dtype=np.float64)
    gini = np.divide(
        2.0 * (sorted_asc * ii).sum(axis=1),
        n_pix * total_asc,
        out=np.full(total_asc.shape, np.nan),
        where=total_asc > 0.0,
    ) - (n_pix + 1.0) / n_pix
    return p_above, sigma, sigma_over, a50, gini


def read_main_maps(snap: int, gid_sorted: np.ndarray, mhalo_sorted: np.ndarray) -> dict[str, np.ndarray]:
    path = main_catalog_path(snap)
    with h5py.File(path, "r", rdcc_nbytes=384 * 1024 * 1024) as handle:
        if "map" not in handle or "massive_gid" not in handle or handle["map"].shape[0] == 0:
            return {}
        gid = np.asarray(handle["massive_gid"][:], dtype=np.int64)
        maps = np.asarray(handle["map"][:], dtype=np.float32)
    mhalo, ok = match_mass(gid, gid_sorted, mhalo_sorted)
    if not np.all(ok):
        print(f"[warn] snap{snap:03d}: main maps missing mass for {np.count_nonzero(~ok)} gids", flush=True)
    return {"gid": gid[ok], "mhalo": mhalo[ok], "map": maps[ok], "source": np.full(np.count_nonzero(ok), 0, dtype=np.int8)}


def read_partial_maps(snap: int, gid_sorted: np.ndarray, mhalo_sorted: np.ndarray) -> dict[str, np.ndarray]:
    partial_dir = supplement_partial_dir(snap)
    parts = sorted(partial_dir.glob("partial*.hdf5"))
    gid_chunks: list[np.ndarray] = []
    map_chunks: list[np.ndarray] = []
    for part in parts:
        try:
            with h5py.File(part, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
                if "map" not in handle or "massive_gid" not in handle or handle["map"].shape[0] == 0:
                    continue
                gid_chunks.append(np.asarray(handle["massive_gid"][:], dtype=np.int64))
                map_chunks.append(np.asarray(handle["map"][:], dtype=np.float32))
        except (OSError, RuntimeError) as exc:
            print(f"[warn] skip unreadable partial {part.name}: {exc}", flush=True)
    if not gid_chunks:
        return {}
    gid = np.concatenate(gid_chunks)
    maps = np.concatenate(map_chunks, axis=0)
    mhalo, ok = match_mass(gid, gid_sorted, mhalo_sorted)
    if not np.all(ok):
        print(f"[warn] snap{snap:03d}: partial maps missing mass for {np.count_nonzero(~ok)} gids", flush=True)
    return {"gid": gid[ok], "mhalo": mhalo[ok], "map": maps[ok], "source": np.full(np.count_nonzero(ok), 1, dtype=np.int8)}


def combine_unique(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    valid = [part for part in parts if part]
    if not valid:
        return {}
    gid = np.concatenate([part["gid"] for part in valid])
    mhalo = np.concatenate([part["mhalo"] for part in valid])
    maps = np.concatenate([part["map"] for part in valid], axis=0)
    source = np.concatenate([part["source"] for part in valid])

    # Prefer supplement partials over main rows for duplicated massive halos.
    order = np.lexsort((source, gid))
    gid_s = gid[order]
    keep = np.ones(gid_s.size, dtype=bool)
    keep[:-1] = gid_s[:-1] != gid_s[1:]
    chosen = order[keep]
    return {"gid": gid[chosen], "mhalo": mhalo[chosen], "map": maps[chosen], "source": source[chosen]}


def build_rows(include_main: bool = True, include_partials: bool = True) -> list[SnapRows]:
    rows: list[SnapRows] = []
    for snap in SNAPS:
        z, gid_sorted, mhalo_sorted = catalog_mass_lookup(snap)
        pieces = []
        if include_main:
            pieces.append(read_main_maps(snap, gid_sorted, mhalo_sorted))
        if include_partials:
            pieces.append(read_partial_maps(snap, gid_sorted, mhalo_sorted))
        data = combine_unique(pieces)
        if not data:
            empty = np.array([], dtype=np.float64)
            rows.append(SnapRows(snap, z, empty.astype(np.int64), empty, empty, empty, empty, empty, empty, empty.astype(np.int8)))
            print(f"[read] snap{snap:03d} z={z:.3f}: no maps", flush=True)
            continue

        p_above, sigma, sigma_over, a50, gini = angular_metrics(data["map"])
        mhalo = np.asarray(data["mhalo"], dtype=np.float64)
        finite = (
            np.isfinite(mhalo)
            & (mhalo > 0.0)
            & np.isfinite(p_above)
            & np.isfinite(sigma)
            & np.isfinite(sigma_over)
            & np.isfinite(a50)
            & np.isfinite(gini)
        )
        rows.append(
            SnapRows(
                snap=snap,
                z=z,
                gid=np.asarray(data["gid"], dtype=np.int64)[finite],
                log_mhalo=np.log10(mhalo[finite]),
                p_above_mean=p_above[finite],
                sigma_esc=sigma[finite],
                sigma_over_mean=sigma_over[finite],
                half_flux_area=a50[finite],
                gini=gini[finite],
                source=np.asarray(data["source"], dtype=np.int8)[finite],
            )
        )
        n_main = int(np.count_nonzero(rows[-1].source == 0))
        n_part = int(np.count_nonzero(rows[-1].source == 1))
        print(
            f"[read] snap{snap:03d} z={z:.3f}: Nmap={finite.sum():,} "
            f"(main={n_main:,}, partial={n_part:,})",
            flush=True,
        )
    return rows


def save_cache(rows: list[SnapRows]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"snaps": np.asarray([row.snap for row in rows], dtype=np.int32)}
    for row in rows:
        prefix = f"snap{row.snap:03d}_"
        payload[prefix + "z"] = np.asarray(row.z, dtype=np.float64)
        for key in ("gid", "log_mhalo", "p_above_mean", "sigma_esc", "sigma_over_mean", "half_flux_area", "gini", "source"):
            payload[prefix + key] = getattr(row, key)
    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)


def load_or_build_cache(args: argparse.Namespace) -> list[SnapRows]:
    if args.rebuild_cache or not CACHE.exists():
        rows = build_rows(include_main=not args.no_main, include_partials=not args.no_partials)
        save_cache(rows)
        return rows
    with np.load(CACHE, allow_pickle=False) as data:
        rows = []
        for snap in np.asarray(data["snaps"], dtype=np.int32):
            prefix = f"snap{snap:03d}_"
            rows.append(
                SnapRows(
                    snap=int(snap),
                    z=float(data[prefix + "z"]),
                    gid=np.asarray(data[prefix + "gid"], dtype=np.int64),
                    log_mhalo=np.asarray(data[prefix + "log_mhalo"], dtype=np.float64),
                    p_above_mean=np.asarray(data[prefix + "p_above_mean"], dtype=np.float64),
                    sigma_esc=np.asarray(data[prefix + "sigma_esc"], dtype=np.float64),
                    sigma_over_mean=np.asarray(data[prefix + "sigma_over_mean"], dtype=np.float64),
                    half_flux_area=np.asarray(data[prefix + "half_flux_area"], dtype=np.float64),
                    gini=np.asarray(data[prefix + "gini"], dtype=np.float64),
                    source=np.asarray(data[prefix + "source"], dtype=np.int8),
                )
            )
    print(f"[cache] {CACHE}", flush=True)
    return rows


def conditional_histogram(log_mhalo: np.ndarray, y: np.ndarray, y_edges: np.ndarray) -> np.ndarray:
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
    return np.divide(hist, col_sum, out=np.zeros_like(hist), where=col_sum > 0.0)


def percentile_ridge(log_mhalo: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p16 = np.full(M_CENTERS.size, np.nan)
    med = np.full(M_CENTERS.size, np.nan)
    p84 = np.full(M_CENTERS.size, np.nan)
    x = 10.0**log_mhalo
    for i, (lo, hi) in enumerate(zip(M_EDGES[:-1], M_EDGES[1:])):
        sel = (x >= lo) & (x < hi) & np.isfinite(y)
        if np.count_nonzero(sel) >= MIN_LINE_COUNT:
            p16[i], med[i], p84[i] = np.nanpercentile(y[sel], [16, 50, 84])
    return p16, med, p84


def apply_axis_style(ax: plt.Axes, spec: MetricSpec, row_index: int, col_index: int, n_rows: int, n_cols: int) -> None:
    ax.set_xscale("log")
    ax.set_xlim(M_EDGES[0], M_EDGES[-1])
    ax.xaxis.set_major_locator(FixedLocator([1e8, 1e9, 1e10, 1e11, 1e12]))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if spec.log_y:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_yscale("linear")
    ax.set_ylim(*spec.ylim)
    ax.yaxis.set_major_locator(FixedLocator(spec.yticks))
    ax.tick_params(which="major", direction="in", top=True, right=True, length=4.8, width=0.8)
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=2.4, width=0.65)

    if row_index == 0:
        ax.xaxis.set_label_position("top")
        ax.tick_params(labeltop=True, labelbottom=False)
        ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_{\odot}]$", labelpad=2)
    elif row_index == n_rows - 1:
        ax.tick_params(labeltop=False, labelbottom=True)
        ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_{\odot}]$", labelpad=2)
    else:
        ax.tick_params(labeltop=False, labelbottom=False)
    if col_index > 0:
        ax.tick_params(labelleft=False)


def plot(rows: list[SnapRows]) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_rows = len(METRICS)
    n_cols = len(SNAPS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.35, 7.55), constrained_layout=False)
    fig.subplots_adjust(left=0.093, right=0.862, bottom=0.075, top=0.920, wspace=0.0, hspace=0.0)
    norm = LogNorm(vmin=1.0e-3, vmax=1.0)
    row_meshes = [None] * n_rows
    by_snap = {row.snap: row for row in rows}

    for col, snap in enumerate(SNAPS):
        row_data = by_snap[snap]
        for r, spec in enumerate(METRICS):
            ax = axes[r, col]
            y = getattr(row_data, spec.key)
            if row_data.log_mhalo.size > 0:
                freq = conditional_histogram(row_data.log_mhalo, y, spec.edges)
                mesh = ax.pcolormesh(
                    M_EDGES,
                    spec.edges,
                    np.ma.masked_where(freq.T <= 0.0, freq.T),
                    cmap=spec.cmap,
                    norm=norm,
                    shading="auto",
                    rasterized=True,
                )
                row_meshes[r] = mesh
                p16, med, p84 = percentile_ridge(row_data.log_mhalo, y)
                ok = np.isfinite(med)
                ax.plot(M_CENTERS[ok], med[ok], color="black", lw=1.05)
                ax.plot(M_CENTERS[ok], p16[ok], color="black", lw=0.75, ls="--")
                ax.plot(M_CENTERS[ok], p84[ok], color="black", lw=0.75, ls="--")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "no map\nsample",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    color="0.35",
                )
            apply_axis_style(ax, spec, r, col, n_rows, n_cols)
            if col == 0:
                ax.set_ylabel(spec.ylabel)
            if r == 0:
                ax.text(
                    0.93,
                    0.13,
                    rf"$z={row_data.z:.1f}$",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                )
            if r == 0 and col == 0:
                ax.plot([], [], color="black", lw=1.05, label="Median")
                ax.plot([], [], color="black", lw=0.75, ls="--", label=r"$16$--$84$ pct.")
                ax.legend(loc="lower right", fontsize=6.7, frameon=False, handlelength=1.5)

    for r, mesh in enumerate(row_meshes):
        if mesh is None:
            continue
        bbox = axes[r, -1].get_position()
        cax = fig.add_axes([bbox.x1 + 0.004, bbox.y0, 0.014, bbox.height])
        cb = fig.colorbar(mesh, cax=cax)
        cb.set_ticks([1.0e-3, 1.0e-2, 1.0e-1, 1.0])
        cb.set_ticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
        cb.set_label(r"Frequency [dex$^{-1}$]", fontsize=7.4)
        cb.ax.tick_params(labelsize=6.5, direction="in", length=2.8, pad=1.5)

    out = OUT_DIR / "fig12_sightline_anisotropy_direct_partials.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    text_fig = ROOT / "text" / "fig"
    text_fig.mkdir(parents=True, exist_ok=True)
    fig.savefig(text_fig / out.name, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(text_fig / out.with_suffix(".pdf").name, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def write_summary(rows: list[SnapRows]) -> None:
    out = OUT_DIR / "fig12_sightline_anisotropy_direct_partials_summary.txt"
    lines = [
        "Fig12 direct-partial sightline anisotropy",
        "=" * 48,
        "Reads main merged catalog maps plus raw supplement partial maps; no merge required.",
        f"fesc_cloud_factor: {F_ESC_CLOUD:.3f}",
        "",
        "snap z Nmap N_main N_partial logM_p16 logM_p50 logM_p84 Pmed sigmed sig/mean_med A50med Ginimed",
    ]
    for row in rows:
        n_main = int(np.count_nonzero(row.source == 0))
        n_part = int(np.count_nonzero(row.source == 1))
        if row.log_mhalo.size == 0:
            lines.append(f"{row.snap:03d} {row.z:.3f} 0 0 0 nan nan nan nan nan nan nan nan")
            continue
        logm = np.nanpercentile(row.log_mhalo, [16, 50, 84])
        lines.append(
            f"{row.snap:03d} {row.z:.3f} {row.log_mhalo.size:d} {n_main:d} {n_part:d} "
            f"{logm[0]:.3f} {logm[1]:.3f} {logm[2]:.3f} "
            f"{np.nanmedian(row.p_above_mean):.4f} {np.nanmedian(row.sigma_esc):.5f} "
            f"{np.nanmedian(row.sigma_over_mean):.4f} {np.nanmedian(row.half_flux_area):.4f} "
            f"{np.nanmedian(row.gini):.4f}"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "text" / "fig").mkdir(parents=True, exist_ok=True)
    (ROOT / "text" / "fig" / out.name).write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[write] {out}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true", help="re-read main catalogs and partial files")
    parser.add_argument("--no-main", action="store_true", help="ignore main merged catalog maps")
    parser.add_argument("--no-partials", action="store_true", help="ignore supplement partial maps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_or_build_cache(args)
    plot(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
