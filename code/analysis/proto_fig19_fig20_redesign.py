#!/usr/bin/env python3
"""Prototypes for denser redesigns of fig19 (concentration) and fig20 (M_UV).

fig20 proposal: the budget handover in observational coordinates -- a
time x M_UV map of the escaped budget (peak-normalised per epoch, same
grammar as the halo-mass hero figure) with half-budget magnitude curves and
the survey-depth fiducials crossing it.

fig19 proposal: the absolute number of brightest leakers needed to supply
50/90 per cent of the escaped budget vs redshift -- the oligarchy in counts,
unique to the 500 cMpc volume.

Prototype only: PNG output, no text/fig sync, no main.tex changes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from plot_global_emissivity_overview import cosmic_time_gyr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"

MUV_CACHE = CACHE_DIR / "muv_xiion_observational_axis_dustfree.npz"
CONC_CACHE = CACHE_DIR / "budget_concentration_v1_dustfree.npz"
BAD_MUV_SNAPS = (80, 97, 116, 126, 136)
FRAC_GRID = np.logspace(-6.0, 0.0, 241)

Z_TICKS = (5, 6, 7, 8, 10, 12, 15)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.6,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 260,
        }
    )


def style_time_axis(ax) -> None:
    zt = np.asarray(Z_TICKS, dtype=float)
    ax.xaxis.set_major_locator(mticker.FixedLocator(list(-cosmic_time_gyr(zt))))
    ax.set_xticklabels([f"{int(t)}" for t in zt])
    ax.xaxis.set_minor_locator(mticker.FixedLocator([]))
    ax.set_xlabel(r"Redshift $z$")


def proto_fig20() -> Path:
    d = np.load(MUV_CACHE)
    z = np.asarray(d["redshift"], dtype=float)
    snaps = np.asarray(d["snaps"], dtype=int)
    edges = np.asarray(d["muv_edges"], dtype=float)  # ascending: bright -> faint
    sum_esc = np.asarray(d["sum_esc"], dtype=float)
    keep = ~np.isin(snaps, BAD_MUV_SNAPS)
    z, sum_esc = z[keep], sum_esc[keep]
    order = np.argsort(z)
    z, sum_esc = z[order], sum_esc[order]
    x = -cosmic_time_gyr(z)
    xe = np.empty(len(x) + 1)
    xe[1:-1] = 0.5 * (x[:-1] + x[1:])
    xe[0], xe[-1] = x[0] - 0.5 * (x[1] - x[0]), x[-1] + 0.5 * (x[-1] - x[-2])

    width = float(edges[1] - edges[0])
    share = sum_esc / sum_esc.sum(axis=1, keepdims=True) / width
    peak = np.nanmax(share, axis=1, keepdims=True)
    rel = np.where(peak > 0, share / peak, np.nan)
    rel = np.ma.masked_invalid(np.ma.masked_less_equal(rel, 0.0))

    # Brighter-than quantile magnitudes: F(<M) = share from galaxies brighter
    # than M; m_q solves F = q, so m50 is the half-budget magnitude.
    cum_bright = np.cumsum(sum_esc, axis=1) / sum_esc.sum(axis=1, keepdims=True)
    quant = np.stack(
        [np.interp(q, cb, edges[1:]) for cb in cum_bright] for q in ()
    ) if False else np.array(
        [[float(np.interp(q, cb, edges[1:])) for q in (0.5, 0.8, 0.9)] for cb in cum_bright]
    )

    fig, ax = plt.subplots(figsize=(3.55, 3.1))
    fig.subplots_adjust(left=0.15, right=0.83, bottom=0.14, top=0.965)
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_bad("white")
    im = ax.pcolormesh(xe, edges, rel.T, cmap=cmap, vmin=0.0, vmax=1.0, rasterized=True)

    import matplotlib.patheffects as pe

    fx = [pe.Stroke(linewidth=2.6, foreground="0.25"), pe.Normal()]
    ax.plot(x, quant[:, 0], color="w", lw=1.9, path_effects=fx)
    ax.plot(x, quant[:, 1], color="w", lw=1.1, ls=(0, (4.5, 2.0)), path_effects=fx)
    ax.plot(x, quant[:, 2], color="w", lw=0.9, ls=(0, (1.2, 1.6)), path_effects=fx)
    tfx = [pe.Stroke(linewidth=1.5, foreground="0.25"), pe.Normal()]
    for j, name, dy in ((0, r"$M_{\rm UV}^{50}$", -0.75), (1, r"$M_{\rm UV}^{80}$", 0.2), (2, r"$M_{\rm UV}^{90}$", 0.55)):
        ax.annotate(name, (x[0] + 0.05, quant[0, j] + dy), color="w", fontsize=7.0,
                    ha="left", va="center", path_effects=tfx)

    for lim, lab in ((-17.0, "deep blank fields"), (-15.0, "deepest JWST"), (-13.0, "lensing frontier")):
        ax.axhline(lim, color="0.35", lw=0.8, ls=(0, (1.0, 2.2)))
        ax.annotate(lab, (x[-1] - 0.02, lim - 0.12), color="0.35", fontsize=6.2,
                    ha="right", va="bottom")

    ax.set_ylim(-8.5, -23.5)  # faint at bottom, bright at top
    ax.set_ylabel(r"$M_{\rm UV}$")
    style_time_axis(ax)
    cax = fig.add_axes([0.832, 0.14, 0.035, 0.825])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("normalized escaped budget", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.0)
    cb.set_ticks([0.5, 1.0])

    out = OUT_DIR / "proto_fig20_muv_handover_map.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def proto_fig19() -> Path:
    d = np.load(CONC_CACHE)
    keys = set(d.keys())
    snaps = sorted({int(k[4:7]) for k in keys if k.endswith("_z")})
    z = np.array([float(d[f"snap{s:03d}_z"]) for s in snaps])
    order = np.argsort(z)
    snaps = [snaps[i] for i in order]
    z = z[order]
    x = -cosmic_time_gyr(z)

    targets = (0.50, 0.90)
    colors = {0.50: "#2e5f8a", 0.90: "#c85a19"}
    n_needed = {q: [] for q in targets}
    for s in snaps:
        curve = np.asarray(d[f"snap{s:03d}_esc_share_curve"], dtype=float)
        n = float(d[f"snap{s:03d}_esc_n"])
        for q in targets:
            frac = float(np.interp(q, curve, FRAC_GRID))
            n_needed[q].append(max(frac * n, 1.0))

    fig, ax = plt.subplots(figsize=(3.55, 2.95))
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.155, top=0.955)
    for q in targets:
        arr = np.asarray(n_needed[q])
        ax.plot(x, arr, color=colors[q], lw=1.7)
        ax.annotate(f"{int(100 * q)}% of escaped budget",
                    (x[3], arr[3] * 1.6), color=colors[q], fontsize=7.0,
                    ha="left", va="bottom")
        for i in (0, len(x) - 1):
            val = arr[i]
            txt = f"{val:,.0f}" if val < 1.0e4 else rf"${val / 10 ** int(np.log10(val)):.1f} \times 10^{{{int(np.log10(val))}}}$"
            ax.annotate(txt, (x[i], val * (0.55 if i else 1.7)), color=colors[q],
                        fontsize=6.6, ha="center", va="top" if i else "bottom")
        ax.plot([x[0], x[-1]], [arr[0], arr[-1]], ls="none", marker="o", ms=3.0,
                color=colors[q], mec="white", mew=0.5)

    ax.set_yscale("log")
    ax.set_ylabel("brightest leakers needed")
    style_time_axis(ax)
    ax.tick_params(which="both", direction="in", top=True, right=True)

    out = OUT_DIR / "proto_fig19_n_needed.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    print(proto_fig20())
    print(proto_fig19())


if __name__ == "__main__":
    main()
