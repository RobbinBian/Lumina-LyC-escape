#!/usr/bin/env python3
"""Anatomy of massive halos that dominate escaped LyC luminosity.

This candidate figure asks a narrower question than the generic leaker
selection plots: among massive halos with stored angular maps, what makes the
largest escaped-photon contributors important if they are not simply the
highest-fesc objects?
"""

from __future__ import annotations

from pathlib import Path
import shutil

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FixedFormatter, LogFormatterMathtext, LogLocator, NullFormatter

import plot_massive_leaker_morphology_lines as base


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
GEOMETRY_CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "escape_geometry_mechanism"
MORPH_CACHE = CACHE_DIR / "massive_leaker_morphology_lines_v1.npz"

SNAPS = (92, 97, 116)
NESC_BIN_WIDTH = 0.12


def setup_style() -> None:
    base.setup_style()
    plt.rcParams.update(
        {
            "font.size": 8.0,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    shutil.copy2(png, TEXT_FIG_DIR / png.name)
    shutil.copy2(pdf, TEXT_FIG_DIR / pdf.name)
    print(f"[write] {pdf}")


def align_by_gid(source_gid: np.ndarray, target_gid: np.ndarray, values: np.ndarray) -> np.ndarray:
    order = np.argsort(source_gid)
    sorted_gid = source_gid[order]
    loc = np.searchsorted(sorted_gid, target_gid)
    ok = (loc < sorted_gid.size) & (sorted_gid[loc] == target_gid)
    out = np.full(target_gid.size, np.nan, dtype=np.float64)
    out[ok] = np.asarray(values, dtype=np.float64)[order[loc[ok]]]
    return out


def read_indexed_float(handle: h5py.File, key: str, idx: np.ndarray) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64)
    order = np.argsort(idx)
    vals = np.asarray(handle[key][idx[order]], dtype=np.float64)
    out = np.empty(idx.size, dtype=np.float64)
    out[order] = vals
    return out


def read_catalog_absorption(snap: int, gids: np.ndarray) -> np.ndarray:
    path = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        all_gid = np.asarray(handle["gid"][:], dtype=np.int64)
        idx = base.scalar_indices_for_gids(all_gid, gids)
        ok = idx >= 0
        out = np.full(gids.size, np.nan, dtype=np.float64)
        key = "f_HI_corr" if "f_HI_corr" in handle else "f_HI"
        if np.any(ok):
            out[ok] = read_indexed_float(handle, key, idx[ok])
    return np.clip(out, 0.0, 1.0)


def read_source_geometry(snap: int, gids: np.ndarray) -> dict[str, np.ndarray]:
    path = GEOMETRY_CACHE_DIR / f"escape_source_geometry_snap{snap:03d}_v1.npz"
    out = {
        "neff_src": np.full(gids.size, np.nan, dtype=np.float64),
        "r_src_r200": np.full(gids.size, np.nan, dtype=np.float64),
        "d_src": np.full(gids.size, np.nan, dtype=np.float64),
    }
    if not path.exists():
        return out
    with np.load(path, allow_pickle=False) as data:
        src_gid = np.asarray(data["gid"], dtype=np.int64)
        for key in out:
            if key in data:
                out[key] = align_by_gid(src_gid, gids, np.asarray(data[key], dtype=np.float64))
    return out


def row_stats(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centers = 10.0 ** (0.5 * (edges[:-1] + edges[1:]))
    med = np.full(centers.size, np.nan)
    p16 = np.full(centers.size, np.nan)
    p84 = np.full(centers.size, np.nan)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & (x < hi) & np.isfinite(y)
        if np.count_nonzero(m) >= 8:
            p16[i], med[i], p84[i] = np.nanpercentile(y[m], [16, 50, 84])
    return centers, med, p16, p84


def group_summary(rank: np.ndarray, payload: dict[str, np.ndarray], z: float) -> list[str]:
    groups = (("top1", rank <= 1.0), ("top1-5", (rank > 1.0) & (rank <= 5.0)), ("rest", rank > 5.0))
    nesc = payload["nesc"]
    total = np.nansum(nesc)
    rows = [f"# z={z:.3f}  N={rank.size}  total_Nesc={total:.6e}"]
    for name, mask in groups:
        if not np.any(mask):
            continue
        share = np.nansum(nesc[mask]) / total if total > 0 else np.nan
        rows.append(
            "\t".join(
                [
                    name,
                    f"N={np.count_nonzero(mask)}",
                    f"escaped_share={share:.4f}",
                    f"median_fesc={np.nanmedian(payload['fesc'][mask]):.5f}",
                    f"median_logNint={np.nanmedian(np.log10(payload['ndot_int'][mask])):.3f}",
                    f"median_A50={np.nanmedian(payload['a50'][mask]):.4f}",
                    f"median_fHIabs={np.nanmedian(payload['f_hi'][mask]):.4f}",
                    f"median_logNeffSrc={np.nanmedian(np.log10(np.clip(payload['neff_src'][mask], 1.0e-99, None))):.3f}",
                    f"median_rsrcR200={np.nanmedian(payload['r_src_r200'][mask]):.4f}",
                ]
            )
        )
    return rows


def nesc_edges(columns: list[tuple[int, float, dict[str, np.ndarray], np.ndarray]]) -> np.ndarray:
    vals = np.concatenate([payload["nesc"] for _snap, _z, payload, _rank in columns])
    vals = vals[np.isfinite(vals) & (vals > 0.0)]
    lo, hi = np.nanmin(np.log10(vals)), np.nanmax(np.log10(vals))
    lo = np.floor(lo / NESC_BIN_WIDTH) * NESC_BIN_WIDTH
    hi = np.ceil(hi / NESC_BIN_WIDTH) * NESC_BIN_WIDTH
    return np.arange(lo, hi + 0.5 * NESC_BIN_WIDTH, NESC_BIN_WIDTH)


def build_payload(stats: dict[str, np.ndarray], snap: int) -> tuple[float, dict[str, np.ndarray]]:
    prefix = f"snap{snap:03d}"
    gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
    geom = read_source_geometry(snap, gids)
    payload = {
        "gid": gids,
        "fesc": np.asarray(stats[f"{prefix}_fesc_dtm"], dtype=np.float64),
        "ndot_int": np.asarray(stats[f"{prefix}_ndot_int"], dtype=np.float64),
        "nesc": np.asarray(stats[f"{prefix}_nesc_dtm"], dtype=np.float64),
        "a50": np.asarray(stats[f"{prefix}_a50_dtm"], dtype=np.float64),
        "gini": np.asarray(stats[f"{prefix}_gini_dtm"], dtype=np.float64),
        "top10": np.asarray(stats[f"{prefix}_top10_dtm"], dtype=np.float64),
        "dipole": np.asarray(stats[f"{prefix}_dipole_dtm"], dtype=np.float64),
        "f_hi": read_catalog_absorption(snap, gids),
        "neff_src": geom["neff_src"],
        "r_src_r200": geom["r_src_r200"],
        "d_src": geom["d_src"],
    }
    valid = np.ones(gids.size, dtype=bool)
    for key in ("fesc", "ndot_int", "nesc", "a50", "f_hi", "neff_src", "r_src_r200"):
        valid &= np.isfinite(payload[key])
    valid &= (payload["fesc"] > 0.0) & (payload["ndot_int"] > 0.0) & (payload["nesc"] > 0.0) & (payload["neff_src"] > 0.0)
    payload = {key: val[valid] for key, val in payload.items()}
    return float(stats[f"{prefix}_z"]), payload


def plot_anatomy() -> None:
    setup_style()
    with np.load(MORPH_CACHE, allow_pickle=False) as data:
        stats = {key: data[key] for key in data.files}

    columns: list[tuple[int, float, dict[str, np.ndarray], np.ndarray]] = []
    summary: list[str] = []
    for snap in SNAPS:
        z, payload = build_payload(stats, snap)
        order = np.argsort(payload["nesc"])[::-1]
        payload = {key: val[order] for key, val in payload.items()}
        rank = 100.0 * (np.arange(payload["nesc"].size, dtype=np.float64) + 0.5) / payload["nesc"].size
        columns.append((snap, z, payload, rank))
        summary.extend([f"snap{snap:03d}"] + group_summary(rank, payload, z) + [""])
        print(f"[snap{snap:03d}] z={z:.3f} N={payload['nesc'].size} top1={np.count_nonzero(rank <= 1)} top5={np.count_nonzero(rank <= 5)}")

    rows = (
        ("fesc", r"$f_{\rm esc}$", False, (0.055, 0.18)),
        ("ndot_int", r"$\dot{N}_{\rm int}\ [{\rm s}^{-1}]$", True, None),
        ("a50", r"$A_{50}$", False, (0.34, 0.50)),
        ("f_hi", r"$f_{\rm HI,abs}$", False, (0.0, 0.22)),
        ("neff_src", r"$N_{\rm src}^{\rm eff}$", True, None),
        ("r_src_r200", r"$r_{\rm src}/R_{200}$", False, (0.0, 0.30)),
    )

    ylims: dict[str, tuple[float, float]] = {}
    for key, _ylabel, logy, fixed in rows:
        if fixed is not None:
            ylims[key] = fixed
            continue
        vals = np.concatenate([payload[key] for _snap, _z, payload, _rank in columns])
        vals = vals[np.isfinite(vals)]
        if logy:
            lo, hi = np.nanpercentile(vals[vals > 0], [0.5, 99.5])
            ylims[key] = (10 ** np.floor(np.log10(lo)), 10 ** np.ceil(np.log10(hi)))
        else:
            lo, hi = np.nanpercentile(vals, [0.5, 99.5])
            pad = 0.08 * (hi - lo)
            if key in {"a50", "f_hi", "r_src_r200"}:
                lo = max(0.0, lo - pad)
                hi = min(1.0, hi + pad) if key != "a50" else min(0.55, hi + pad)
            ylims[key] = (lo, hi)

    fig, axes = plt.subplots(len(rows), len(columns), figsize=(6.15, 7.15), sharex=True)
    xedges = nesc_edges(columns)
    xlim = (10.0 ** xedges[0], 10.0 ** xedges[-1])
    for col, (snap, z, payload, rank) in enumerate(columns):
        top1_thr = np.nanpercentile(payload["nesc"], 99.0)
        top5_thr = np.nanpercentile(payload["nesc"], 95.0)
        for row_i, (key, ylabel, logy, _fixed) in enumerate(rows):
            ax = axes[row_i, col]
            x = np.log10(np.clip(payload["nesc"], 1.0e-99, None))
            centers, med, p16, p84 = row_stats(x, payload[key], xedges)
            ok = np.isfinite(med)
            ax.axvspan(top5_thr, top1_thr, color="#e5a12e", alpha=0.09, lw=0, zorder=-10)
            ax.axvspan(top1_thr, xlim[1], color="#d94b41", alpha=0.10, lw=0, zorder=-10)
            ax.fill_between(centers[ok], p16[ok], p84[ok], color="0.70", alpha=0.32, lw=0)
            ax.plot(centers[ok], med[ok], color="0.05", lw=1.35)
            ax.axvline(top1_thr, color="0.25", lw=0.65, ls=":")
            ax.axvline(top5_thr, color="0.25", lw=0.65, ls=":")
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(LogFormatterMathtext())
                ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                if key == "fesc":
                    ax.yaxis.set_major_locator(FixedLocator([0.08, 0.12, 0.16]))
                    ax.yaxis.set_major_formatter(FixedFormatter(["0.08", "0.12", "0.16"]))
                elif key == "a50":
                    ax.yaxis.set_major_locator(FixedLocator([0.36, 0.42, 0.48]))
                    ax.yaxis.set_major_formatter(FixedFormatter(["0.36", "0.42", "0.48"]))
                elif key == "f_hi":
                    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.10, 0.20]))
                    ax.yaxis.set_major_formatter(FixedFormatter(["0.05", "0.10", "0.20"]))
                elif key == "r_src_r200":
                    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.15, 0.25]))
                    ax.yaxis.set_major_formatter(FixedFormatter(["0.05", "0.15", "0.25"]))
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylims[key])
            ax.tick_params(which="both", direction="in", top=True, right=True)
            if row_i == 0:
                ax.set_title(rf"$z={z:.2f}$", fontsize=8.8)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if row_i == len(rows) - 1:
                ax.set_xlabel(r"$\dot{N}_{\rm esc}\ [{\rm s}^{-1}]$")
                ax.xaxis.set_major_locator(FixedLocator([1.0e53, 1.0e54, 1.0e55]))
                ax.xaxis.set_major_formatter(LogFormatterMathtext())
                ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(
        handles=[
            Line2D([0], [0], color="0.05", lw=1.35, label="Median"),
            Line2D([0], [0], color="0.70", lw=5.0, alpha=0.32, label="16-84%"),
            Line2D([0], [0], color="#d94b41", lw=5.0, alpha=0.35, label="Top 1%"),
            Line2D([0], [0], color="#e5a12e", lw=5.0, alpha=0.35, label="Top 1-5%"),
        ],
        loc="best",
        handlelength=1.6,
    )
    fig.subplots_adjust(left=0.125, right=0.995, bottom=0.075, top=0.96, hspace=0.0, wspace=0.0)
    save(fig, "fig_massive_dominant_contributor_anatomy")

    summary_path = OUT_DIR / "fig_massive_dominant_contributor_anatomy_summary.txt"
    summary_path.write_text("\n".join(summary), encoding="utf-8")
    shutil.copy2(summary_path, TEXT_FIG_DIR / summary_path.name)
    print(f"[write] {summary_path}")


if __name__ == "__main__":
    plot_anatomy()
