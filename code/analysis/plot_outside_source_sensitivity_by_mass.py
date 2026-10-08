#!/usr/bin/env python3
"""Mass-dependent counterpart of the global outside-R200 sensitivity figure."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import shutil
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator

from plot_outside_source_sensitivity import (
    CACHE as GLOBAL_CACHE, OUT_DIR, TEXT_FIG_DIR, setup_style,
    align_percent_ylabels,
)
from plot_global_emissivity_overview import CATALOG_DIR, F_ESC_CLOUD, CHUNK
from lyc_plot_style import redshift_cmap_norm, paper_redshift_colorbar, redshift_figure_bbox
from lyc_completeness import (
    load_selection_completeness, add_selection_shade, add_selection_marker,
    paper_completeness_colorbar,
)

STEM = "figA_outside_source_sensitivity_by_mass"
CACHE = GLOBAL_CACHE.with_name(STEM + "_v2_dustfree.npz")
# Match fig06c_property_escape_sweep_grid_mhalo_only.pdf.
MHALO_XLIM = (1.0e8, 6.0e12)
LOG_EDGES = np.round(np.arange(8.0, 13.4 + 0.15, 0.3), 8)
# Retain both tails for global conservation, including mass outside the view.
ALL_EDGES = np.r_[-np.inf, LOG_EDGES, np.inf]
MIN_HALOS = 100


def reduce_snapshot(path: Path) -> dict:
    """Match the global budget's processed-row and outside-only selections."""
    nbin = ALL_EDGES.size - 1
    result = {k: np.zeros(nbin) for k in ("total_int", "total_esc", "outside_int")}
    result["counts"] = np.zeros(nbin, dtype=np.int64)
    totals = np.zeros(3)
    unbinned = np.zeros(3)

    def accumulate(mass, intrinsic, escaped, outside):
        values = (intrinsic, escaped, outside)
        mass_ok = np.isfinite(mass) & (mass > 0)
        logm = np.log10(mass[mass_ok])
        result["counts"] += np.histogram(logm, bins=ALL_EDGES)[0]
        for j, (key, rates) in enumerate(zip(("total_int", "total_esc", "outside_int"), values)):
            totals[j] += rates.sum()
            unbinned[j] += rates[~mass_ok].sum()
            # bincount avoids cumulative-sum cancellation in faint mass bins.
            bins = np.searchsorted(ALL_EDGES, logm, side="right") - 1
            result[key] += np.bincount(bins, weights=rates[mass_ok], minlength=nbin)

    with h5py.File(path, "r") as f:
        result["z"] = float(f.attrs["Redshift"])
        mass_unit = 1.e10 / float(f.attrs.get("HubbleParam", 1.0))
        for start in range(0, len(f["Ndot_int"]), CHUNK):
            sl = slice(start, start + CHUNK)
            ndot = np.asarray(f["Ndot_int"][sl], dtype=float)
            fesc = np.asarray(f["f_esc"][sl], dtype=float)
            outside = np.asarray(f["Ndot_outside"][sl], dtype=float) if "Ndot_outside" in f else np.zeros_like(ndot)
            outside = np.where(np.isfinite(outside) & (outside > 0), outside, 0.)
            total = ndot + outside
            valid = np.isfinite(total) & (total > 0) & np.isfinite(fesc)
            mass = np.asarray(f["M_200"][sl], dtype=float)[valid] * mass_unit
            escaped = F_ESC_CLOUD * (ndot[valid] * np.clip(fesc[valid], 0, 1) + outside[valid])
            accumulate(mass, total[valid], escaped, outside[valid])
        if "outside_only" in f:
            group = f["outside_only"]
            for start in range(0, len(group["Ndot_int_corr"]), CHUNK):
                sl = slice(start, start + CHUNK)
                intrinsic = np.asarray(group["Ndot_int_corr"][sl], dtype=float)
                escaped = np.asarray(group["Ndot_esc_corr"][sl], dtype=float)
                valid = np.isfinite(intrinsic) & (intrinsic > 0) & np.isfinite(escaped)
                mass = np.asarray(group["M_200"][sl], dtype=float)[valid] * mass_unit
                np.testing.assert_allclose(escaped[valid], F_ESC_CLOUD * intrinsic[valid], rtol=1e-6)
                accumulate(mass, intrinsic[valid], escaped[valid], intrinsic[valid])
    result["global_totals"] = totals
    result["unbinned_totals"] = unbinned
    np.testing.assert_allclose(
        np.array([result[k].sum() for k in ("total_int", "total_esc", "outside_int")]) + unbinned,
        totals, rtol=1e-10,
    )
    return result


def load_mass_budget(force=False):
    with np.load(GLOBAL_CACHE) as g:
        snaps = np.asarray(g["snap"], dtype=int)
        expected = np.column_stack((g["total_int"], g["total_esc"], g["outside_int"] + g["outside_only_int"]))
        expected_z = g["z"].copy()
    paths = [CATALOG_DIR / f"ion_{s:03d}_dustfree.hdf5" for s in snaps]
    signatures = np.array([[p.stat().st_size, p.stat().st_mtime_ns] for p in paths], dtype=np.int64)
    data = None
    if CACHE.exists() and not force:
        with np.load(CACHE) as d:
            if (np.array_equal(d["snap"], snaps) and np.array_equal(d["catalog_signatures"], signatures)
                    and np.array_equal(d["log_edges"], LOG_EDGES)):
                data = dict(d)
    if data is None:
        rows = []
        print("[reduce] Rebinning all 15 catalogs with three workers", flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            for snap, row in zip(snaps, pool.map(reduce_snapshot, paths)):
                rows.append(row)
                print(f"[done] snap{snap:03d}, z={row['z']:.2f}, "
                      f"{row['counts'].sum():,} sources", flush=True)
        data = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
        data.update(snap=snaps, log_edges=LOG_EDGES, catalog_signatures=signatures)
    # Refuse a companion based on a different catalog vintage than the global figure.
    np.testing.assert_allclose(data["global_totals"], expected, rtol=1e-6)
    np.testing.assert_allclose(data["z"], expected_z, rtol=1e-10)
    outside_esc = F_ESC_CLOUD * data["outside_int"]
    if np.any(outside_esc > data["total_esc"] * (1 + 1e-6)):
        raise ValueError("Outer escaped budget exceeds the fiducial escaped budget")
    np.savez_compressed(CACHE, **data)
    print("[verified] Mass sums reproduce all 15 global-budget snapshots", flush=True)
    return data


def plot(data):
    setup_style()
    mass = 10 ** ((LOG_EDGES[:-1] + LOG_EDGES[1:]) / 2)
    intrinsic = data["total_int"][:, 1:-1]
    escaped = data["total_esc"][:, 1:-1]
    outside = data["outside_int"][:, 1:-1]
    valid = (data["counts"][:, 1:-1] >= MIN_HALOS) & (intrinsic > 0) & (escaped > 0)
    intrinsic_share = np.divide(outside, intrinsic, out=np.full_like(outside, np.nan), where=valid)
    escaped_share = np.divide(F_ESC_CLOUD * outside, escaped, out=np.full_like(outside, np.nan), where=valid)
    delta = F_ESC_CLOUD * intrinsic_share
    cmap, norm = redshift_cmap_norm()
    fig = plt.figure(figsize=(3.42, 4.65))
    grid = fig.add_gridspec(2, 1, height_ratios=(0.055, 2.12), hspace=0.0,
                          left=0.225, right=0.975, bottom=0.12, top=0.855)
    cax = fig.add_subplot(grid[0])
    panels = grid[1].subgridspec(2, 1, height_ratios=(1.12, 1), hspace=0.0)
    upper = fig.add_subplot(panels[0])
    lower = fig.add_subplot(panels[1], sharex=upper)
    for i in np.argsort(data["z"])[::-1]:
        color = cmap(norm(data["z"][i]))
        upper.plot(mass, 100 * intrinsic_share[i], color=color, lw=1.65, ls="--")
        upper.plot(mass, 100 * escaped_share[i], color=color, lw=1.9)
        lower.plot(mass, 100 * delta[i], color=color, lw=1.9)
    upper.legend(handles=[Line2D([], [], color="0.2", ls="--", lw=1.65, label="Intrinsic"),
                          Line2D([], [], color="0.2", lw=1.9, label="Escaped")],
                 loc="upper right", frameon=False)
    upper.set_ylabel("Outer-Source Share [%]")
    upper.tick_params(labelbottom=False)
    lower.set_ylabel(
        r"$\frac{\dot N_{\rm esc}^{\rm all}(f_{\rm esc}^{\rm out}=1)"
        r"-\dot N_{\rm esc}^{\rm all}(f_{\rm esc}^{\rm out}=0)}"
        r"{\dot N_{\rm int}^{\rm all}}$ [%]",
    )
    # Keep the long formula clear of the upper ylabel at the shared seam.
    lower.yaxis.label.set_y(0.42)
    lower.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    for ax in (upper, lower):
        ax.yaxis.labelpad = 1.0
        ax.set_xscale("log")
        ax.set_xlim(*MHALO_XLIM)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.grid(True, which="major", color="0.84", lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(which="major", length=5, width=1.1)
        ax.tick_params(which="minor", length=2.7, width=0.78)
    completeness = load_selection_completeness()
    if completeness is None:
        raise ValueError("The shared selection-completeness cache contains no usable curve")
    for ax in (upper, lower):
        add_selection_shade(ax, completeness)
    add_selection_marker(lower, completeness)
    paper_completeness_colorbar(fig, upper, right=0.94, bottom=0.54)

    fig.align_ylabels((upper, lower))
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    cbar.ax.get_xticklabels()[-1].set_horizontalalignment("right")
    cax.set_zorder(20)
    align_percent_ylabels(fig, upper, lower)
    bbox = redshift_figure_bbox(fig, cbar)
    from lyc_plot_style import compact_figure_bbox
    bbox = compact_figure_bbox(fig, top=bbox.y1)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"{STEM}.{ext}"
        fig.savefig(out, bbox_inches=bbox, pad_inches=0)
        shutil.copy2(out, TEXT_FIG_DIR / out.name)
        print(f"[saved, synced] {out}", flush=True)
    plt.close(fig)
    lines = ["snap z logM_lo logM_hi N intrinsic_outer_share escaped_outer_share delta_fesc"]
    for i, snap in enumerate(data["snap"]):
        for j in range(mass.size):
            lines.append(f"{snap} {data['z'][i]:.8f} {LOG_EDGES[j]:.2f} {LOG_EDGES[j+1]:.2f} "
                         f"{data['counts'][i,j+1]} {intrinsic_share[i,j]:.8e} "
                         f"{escaped_share[i,j]:.8e} {delta[i,j]:.8e}")
    (OUT_DIR / f"{STEM}_summary.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    plot(load_mass_budget(force=args.force))


if __name__ == "__main__":
    main()
