#!/usr/bin/env python3
"""Source-property distributions and median trends for every cached snapshot.

All finite halo records are retained without luminosity matching, quartile
selection, or a minimum star count. The paper figure pools raw counts over
snapshots and overlays a separate median for every epoch. A companion PDF
shows each snapshot separately, with its own distribution and percentiles.
The optional conditional preview leaves the manuscript outputs unchanged.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.cm import ScalarMappable

from lyc_plot_style import redshift_cmap_norm

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
OUT = OUT_DIR / "fig_source_property_density"
STATS = OUT.with_suffix(".npz")
F_ESC_ISM = 0.18
MIN_TREND_COUNT = 50
MASS_EDGES = np.array([-np.inf, 9.5, 10.0, 10.5, 11.0, 11.5, np.inf])
MASS_LABELS = (
    r"$\log_{10}(M_{200}\,/\,M_\odot)<9.5$",
    r"$9.5\leq\log_{10}(M_{200}\,/\,M_\odot)<10$",
    r"$10\leq\log_{10}(M_{200}\,/\,M_\odot)<10.5$",
    r"$10.5\leq\log_{10}(M_{200}\,/\,M_\odot)<11$",
    r"$11\leq\log_{10}(M_{200}\,/\,M_\odot)<11.5$",
    r"$\log_{10}(M_{200}\,/\,M_\odot)\geq11.5$",
)
Y_EDGES = np.linspace(0.0, 0.20, 81)
PROPS = (
    ("r_src", r"$r_{\rm src}\,/\,R_{200}$", "Source displacement", 1.e-3,
     np.r_[np.linspace(0, 1.e-3, 5)[:-1], np.logspace(-3, 2, 26)]),
    ("age_ndot", r"$\langle{\rm age}\rangle_{\dot N}\ [{\rm Myr}]$",
     "Stellar age", 1.0,
     np.r_[np.linspace(0, 1., 5)[:-1], np.logspace(0, 5, 26)]),
    ("neff", r"$n_{\rm eff,src}$", "Effective source count", None,
     np.logspace(0, 5, 26)),
)


def summarize(q, fesc, edges):
    """Count every in-range value; sample size limits only the overlaid trend."""
    if np.any(q < edges[0]) or np.any(q > edges[-1]):
        raise ValueError("Property outside histogram bounds; expand the bounds.")
    if np.any(fesc < Y_EDGES[0]) or np.any(fesc > Y_EDGES[-1]):
        raise ValueError("Escape fraction outside histogram bounds.")
    h, _, _ = np.histogram2d(q, fesc, bins=(edges, Y_EDGES))
    assert int(h.sum()) == q.size
    idx = np.minimum(np.searchsorted(edges, q, side="right") - 1, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1)
    order = np.argsort(idx, kind="stable")
    grouped = fesc[order]
    offsets = np.r_[0, np.cumsum(counts)]
    percentiles = np.full((3, len(edges) - 1), np.nan)
    for i in np.flatnonzero(counts >= MIN_TREND_COUNT):
        percentiles[:, i] = np.percentile(grouped[offsets[i]:offsets[i + 1]],
                                          [16, 50, 84])
    return h.astype(np.int64), percentiles


def compute():
    paths = sorted(CACHE_DIR.glob("full_source_props_snap*_dustfree_v1.npz"))
    if not paths:
        raise FileNotFoundError("No full-catalog source-property caches.")
    records = []
    for path in paths:
        snap = int(path.name.split("snap")[1][:3])
        other = CACHE_DIR / f"full_rsrc_snap{snap:03d}_dustfree_v1.npz"
        if not other.exists():
            raise FileNotFoundError(other)
        with np.load(path) as d, np.load(other) as e:
            if not np.array_equal(d["gid"], e["gid"]):
                raise ValueError(f"gid alignment failed for snapshot {snap}")
            z = float(d["z"])
            mass = d["M_200"]
            fesc = F_ESC_ISM * d["f_esc"]
            valid = np.isfinite(mass) & (mass > 0) & np.isfinite(fesc) & (fesc >= 0)
            mass_bin = np.searchsorted(MASS_EDGES, np.log10(np.maximum(mass, 1.)),
                                       side="right") - 1
            indices = [np.flatnonzero(valid & (mass_bin == row))
                       for row in range(len(MASS_LABELS))]
            rec = {"z": z, "snap": snap, "catalog_count": mass.size,
                   "invalid_base": int((~valid).sum())}
            for key, _label, _title, _linear, edges in PROPS:
                q = d[key] if key == "neff" else e[key]
                h = np.zeros((len(MASS_LABELS), len(edges) - 1, len(Y_EDGES) - 1),
                             dtype=np.int64)
                pct = np.full((len(MASS_LABELS), 3, len(edges) - 1), np.nan)
                excluded = 0
                zeros = 0
                ones = 0
                for row, ind in enumerate(indices):
                    x, y = q[ind], fesc[ind]
                    good = np.isfinite(x) & (x >= edges[0])
                    excluded += int((~good).sum())
                    zeros += int(np.count_nonzero(x[good] == 0))
                    ones += int(np.count_nonzero(x[good] == 1))
                    h[row], pct[row] = summarize(x[good], y[good], edges)
                rec[key + "_hist"] = h
                rec[key + "_percentiles"] = pct
                rec[key + "_excluded"] = excluded
                rec[key + "_zeros"] = zeros
                rec[key + "_ones"] = ones
                print(f"  {key}: {int(h.sum()):,} shown; {excluded:,} invalid; "
                      f"{zeros:,} at zero; {ones:,} at one", flush=True)
            records.append(rec)
            print(f"z={z:.2f}, snapshot {snap}: {mass.size:,} catalog rows; "
                  f"{rec['invalid_base']:,} invalid mass/fesc", flush=True)
    records.sort(key=lambda r: r["z"])
    result = {key: np.asarray([r[key] for r in records]) for key in records[0]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STATS, **result)
    return result


def x_centres(edges, linear):
    centres = np.sqrt(edges[:-1] * edges[1:])
    if linear is not None:
        core = edges[1:] <= linear
        centres[core] = (edges[:-1][core] + edges[1:][core]) / 2
    return centres


def conditional_histogram(counts):
    """Normalize within each property bin, retaining empty bins as zeros."""
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts, dtype=float),
                     where=totals > 0)


def figure(stats, epoch=None, conditional=False):
    zs = stats["z"]
    cmap, znorm = redshift_cmap_norm()
    count_cmap = LinearSegmentedColormap.from_list(
        "source_counts", plt.get_cmap("Greys")(np.linspace(.25, 1., 256)))
    max_count = max(np.max(stats[key + "_hist"].sum(axis=0)
                          if epoch is None else stats[key + "_hist"][epoch])
                    for key, *_ in PROPS)
    count_norm = LogNorm(vmin=1, vmax=max(10, max_count))
    if conditional:
        count_cmap = LinearSegmentedColormap.from_list(
            "source_conditional", plt.get_cmap("Greys")(np.linspace(.08, 1., 256)))
        count_norm = LogNorm(vmin=1.e-3, vmax=1.)
    fig, axes = plt.subplots(len(MASS_LABELS), len(PROPS), figsize=(7.1, 8.15),
                             sharex="col", sharey=True,
                             gridspec_kw={"hspace": 0.08, "wspace": 0.07})
    mesh = None
    for col, (key, label, title, linear, edges) in enumerate(PROPS):
        all_hist = stats[key + "_hist"]
        full = all_hist.sum(axis=0)
        centres = x_centres(edges, linear)
        occupied = np.flatnonzero(full.sum(axis=(0, 2)) > 0)
        right = edges[occupied[-1] + 1] if occupied.size else edges[-1]
        for row, ax in enumerate(axes[:, col]):
            h = full[row] if epoch is None else all_hist[epoch, row]
            if conditional:
                support = h.sum(axis=-1)
                sparse = (support > 0) & (support < MIN_TREND_COUNT)
                h = conditional_histogram(h)
            mesh = ax.pcolormesh(edges, Y_EDGES, np.ma.masked_equal(h.T, 0),
                                 cmap=count_cmap, norm=count_norm, shading="flat",
                                 rasterized=True, alpha=0.60)
            if conditional:
                ax.plot(centres[sparse], np.full(sparse.sum(), .192),
                        linestyle="none", marker="v", markersize=2.5,
                        markerfacecolor="none", markeredgecolor=".35",
                        markeredgewidth=.5)
            epochs = range(len(zs) - 1, -1, -1) if epoch is None else (epoch,)
            for j in epochs:
                p16, median, p84 = stats[key + "_percentiles"][j, row]
                color = cmap(znorm(zs[j]))
                if epoch is not None:
                    ax.plot(centres, p16, color=color, lw=.65, ls="--")
                    ax.plot(centres, p84, color=color, lw=.65, ls="--")
                ax.plot(centres, median, color=color, lw=.85, zorder=3)
            if linear is None:
                ax.set_xscale("log")
                ax.set_xticks([1, 10, 100, 1000])
                ax.set_xticklabels(["1", "10", r"$10^2$", r"$10^3$"])
            else:
                ax.set_xscale("symlog", linthresh=linear, linscale=.35)
                ticks = ([0, .001, .01, .1, 1] if key == "r_src"
                         else [0, 1, 10, 100, 1000])
                ticklabels = (["0", r"$10^{-3}$", r"$10^{-2}$", "0.1", "1"]
                              if key == "r_src"
                              else ["0", "1", "10", r"$10^2$", r"$10^3$"])
                ax.set_xticks(ticks)
                ax.set_xticklabels(ticklabels)
            ax.set_xlim(edges[0], right)
            ax.set_ylim(Y_EDGES[0], Y_EDGES[-1])
            ax.set_yticks([0, .09, .18])
            ax.tick_params(which="both", direction="in", top=True, right=True,
                           labelsize=7, pad=2)
            if row == 0:
                ax.set_title(title, fontsize=8.5, pad=3)
            if row == len(MASS_LABELS) - 1:
                ax.set_xlabel(label, fontsize=8.5, labelpad=3)
            if col == 0:
                ax.set_ylabel(r"$f_{\rm esc}$", fontsize=9, labelpad=3)
                mass_label = MASS_LABELS[row]
                if conditional:
                    low, high = MASS_EDGES[row:row + 2]
                    mass_label = (rf"$m<{high:g}$" if np.isneginf(low) else
                                  rf"$m\geq{low:g}$" if np.isposinf(high) else
                                  "$" + rf"{low:g}\leq m<{high:g}$")
                ax.text(.04, .07, mass_label, transform=ax.transAxes,
                        fontsize=8 if conditional else 6.3, ha="left", va="bottom",
                        bbox={"facecolor": "white", "edgecolor": "none",
                              "alpha": .85, "pad": 1.0})
    fig.subplots_adjust(left=.075, right=.885, bottom=.065, top=.89)
    cax = fig.add_axes([.90, .065, .014, .825])
    cb = fig.colorbar(mesh, cax=cax, extend="min" if conditional else "neither")
    cb.ax.tick_params(labelsize=7, pad=2)
    cb.set_label(r"$P(f_{\rm esc}\mid q)$ per $0.0025$ bin" if conditional else
                 "Halo-snapshot count" if epoch is None else "Halo count",
                 fontsize=8, labelpad=4)
    if epoch is None:
        if conditional:
            fig.text(.075, .943, r"$m=\log_{10}(M_{200}\,/\,M_\odot)$",
                     fontsize=8.5, ha="left", va="center")
            fig.text(.32, .943, r"$\triangledown:\ N_q<50$",
                     fontsize=7.5, ha="left", va="center")
        zax = fig.add_axes([.46, .95, .40, .012] if conditional else
                          [.25, .95, .45, .012])
        zcb = fig.colorbar(ScalarMappable(norm=znorm, cmap=cmap), cax=zax,
                          orientation="horizontal", ticks=[5, 7, 9, 11, 13, 15])
        zcb.set_label("Redshift", fontsize=8, labelpad=2)
        zcb.ax.tick_params(labelsize=7, pad=2, length=2)
    else:
        fig.text(.48, .95, rf"$z={zs[epoch]:.2f}$", fontsize=11,
                 ha="center", va="center")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--conditional-preview", action="store_true",
                        help="Save a separately named conditional background preview only.")
    args = parser.parse_args()
    if args.from_cache:
        with np.load(STATS) as data:
            stats = {key: data[key] for key in data.files}
    else:
        stats = compute()
    if args.conditional_preview:
        preview = OUT.with_name(OUT.name + "_conditional")
        fig = figure(stats, conditional=True)
        for ext in ("png", "pdf"):
            fig.savefig(preview.with_suffix("." + ext), dpi=220)
        plt.close(fig)
        print(f"Saved preview {preview.with_suffix('.pdf')}", flush=True)
        print("Manuscript figure and all-snapshot atlas unchanged.", flush=True)
        return
    fig = figure(stats)
    for ext in ("png", "pdf"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=220)
    plt.close(fig)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT.with_suffix(".pdf"), TEXT_FIG_DIR / OUT.with_suffix(".pdf").name)
    atlas = OUT_DIR / "fig_source_property_all_snapshots.pdf"
    with PdfPages(atlas) as pdf:
        for j in range(len(stats["z"]) - 1, -1, -1):
            fig = figure(stats, epoch=j)
            pdf.savefig(fig, dpi=180)
            plt.close(fig)
    print(f"Saved {OUT.with_suffix('.pdf')} and {atlas}", flush=True)
    print(f"Catalog entries: {stats['catalog_count'].sum():,}; "
          f"invalid mass/fesc: {stats['invalid_base'].sum():,}")
    for key, *_ in PROPS:
        shown = stats[key + "_hist"].sum()
        print(f"{key}: {shown:,} histogram entries; "
              f"{stats[key + '_excluded'].sum():,} invalid properties")
    j = int(np.argmin(abs(stats["z"] - 4.75)))
    print("z=4.75 source-offset endpoint medians, with their sampled x range:")
    edges = PROPS[0][-1]
    centres = x_centres(edges, PROPS[0][-2])
    for row in range(len(MASS_LABELS)):
        med = stats["r_src_percentiles"][j, row, 1]
        ok = np.flatnonzero(np.isfinite(med))
        if ok.size:
            print(MASS_LABELS[row], centres[ok[0]], centres[ok[-1]],
                  med[ok[0]], med[ok[-1]])


if __name__ == "__main__":
    main()
