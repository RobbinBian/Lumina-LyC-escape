#!/usr/bin/env python3
"""Does any source property predict which massive haloes leak?

Follows the presentation the LyC simulation literature has settled on rather
than a summary statistic: escape fraction on the y axis, the property on the
x axis, and the mass control applied by restricting the sample to one narrow
halo-mass window instead of regressing it away. SPHINX (Choustikov et al.
2024, arXiv:2304.08526) lays out f_esc against each candidate property in a
panel grid with a leaker-fraction histogram above; FIRE (Ma et al. 2020,
arXiv:2003.05945) shows secondary properties as separate lines per mass bin.
Both let the reader see the size of the effect, which is the thing that
matters here: the partial rank correlation of r_src with f_esc reaches -0.15
at z = 4.75 and sounds substantial, yet the top and bottom quartiles differ
in median f_esc by 1 per cent. A flat line says that far more plainly.

Top row: median f_esc in bins of each property, one line per redshift, with
16-84 percentile bands on the lowest and highest redshift so the scatter is
visible without burying the medians.
Bottom row: the fraction of haloes in each bin above LEAKER_THRESHOLD, the
SPHINX-style leaker fraction.

Usage:
  python plot_leaker_property_panels.py
  python plot_leaker_property_panels.py --mass-bin 11.5 12.0
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_massive_leaker_morphology_lines as base
import plot_massive_leaker_morphology_series as series
from lyc_plot_style import redshift_cmap_norm

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

VARIANT = "dustfree"
MASS_BIN = (11.0, 11.6)      # dex; the window every panel is restricted to
LEAKER_THRESHOLD = 0.20      # f_esc above which a halo counts as a leaker
N_XBIN = 8
MIN_PER_BIN = 25

QUANTS = (
    ("fN310", r"$f_{\dot N}(3\!-\!10\,{\rm Myr})$", (0.0, 0.65)),
    ("logneff", r"$\log_{10} n_{\rm eff,src}$", None),
    ("rsrc", r"$r_{\rm src}/R_{200}$", (0.0, 0.12)),
)


def binned(x, y, edges):
    """Median and 16-84 range of y, plus leaker fraction, per x bin."""
    idx = np.digitize(x, edges) - 1
    med = np.full(len(edges) - 1, np.nan)
    lo = np.full_like(med, np.nan)
    hi = np.full_like(med, np.nan)
    frac = np.full_like(med, np.nan)
    for i in range(len(edges) - 1):
        m = idx == i
        if np.count_nonzero(m) < MIN_PER_BIN:
            continue
        med[i] = np.median(y[m])
        lo[i], hi[i] = np.percentile(y[m], [16.0, 84.0])
        frac[i] = np.mean(y[m] > LEAKER_THRESHOLD)
    return med, lo, hi, frac


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mass-bin", nargs=2, type=float, default=list(MASS_BIN))
    a = ap.parse_args()
    m_lo, m_hi = a.mass_bin

    stats = base.build_cache(force=False)
    snaps = sorted({int(m.group(1)) for k in stats
                    if (m := re.match(r"snap(\d+)_z$", k))})
    series.setup_style()
    cmap, norm = redshift_cmap_norm()

    data = {}
    for snap in snaps:
        pre = f"snap{snap:03d}"
        gids = np.asarray(stats[f"{pre}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{pre}_fesc_{VARIANT}"], dtype=np.float64)
        logm = np.asarray(stats[f"{pre}_log_mhalo"], dtype=np.float64)
        src = series.read_source_geometry_for_map_gids(snap, gids)
        ages = series.read_source_age_for_map_gids(snap, gids)
        if "neff_src" not in src or "f_ndot_age_lt10" not in ages:
            print(f"  [skip] snap{snap:03d}: cache missing", flush=True)
            continue
        sel = (logm >= m_lo) & (logm < m_hi) & np.isfinite(fesc)
        if np.count_nonzero(sel) < 200:
            print(f"  [skip] snap{snap:03d}: {np.count_nonzero(sel)} haloes in window",
                  flush=True)
            continue
        data[snap] = {
            "z": float(stats[f"{pre}_z"]),
            "fesc": fesc[sel],
            "fN310": (ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"])[sel],
            "logneff": np.log10(np.clip(src["neff_src"], 1e-99, None))[sel],
            "rsrc": src["r_src_r200"][sel],
            "n": int(np.count_nonzero(sel)),
        }
        print(f"  snap{snap:03d} z={data[snap]['z']:.2f}: {data[snap]['n']:,} haloes",
              flush=True)

    if not data:
        raise SystemExit("no snapshot has enough haloes in the mass window")
    snaps = sorted(data, key=lambda s: data[s]["z"])

    fig, axes = plt.subplots(2, len(QUANTS), figsize=(6.9, 3.9), sharex="col",
                             gridspec_kw={"height_ratios": [1.0, 0.62],
                                          "hspace": 0.08, "wspace": 0.28})

    for col, (key, label, xlim) in enumerate(QUANTS):
        ax, axf = axes[0, col], axes[1, col]
        pooled = np.concatenate([data[s][key] for s in snaps])
        pooled = pooled[np.isfinite(pooled)]
        if xlim is None:
            xlim = tuple(np.percentile(pooled, [1.0, 99.0]))
        edges = np.linspace(xlim[0], xlim[1], N_XBIN + 1)
        cen = 0.5 * (edges[:-1] + edges[1:])

        for snap in snaps:
            d = data[snap]
            c = cmap(norm(d["z"]))
            med, lo, hi, frac = binned(d[key], d["fesc"], edges)
            if snap in (snaps[0], snaps[-1]):
                ax.fill_between(cen, lo, hi, color=c, alpha=0.13, lw=0, zorder=1)
            ax.plot(cen, med, color=c, lw=1.4, zorder=3,
                    label=rf"$z={d['z']:.1f}$" if col == 0 else None)
            axf.plot(cen, frac, color=c, lw=1.4, zorder=3)

        ax.set_xlim(*xlim)
        ax.set_ylim(0.0, 0.45)
        ax.tick_params(which="both", direction="in", labelsize=7.2,
                       top=True, right=True)
        axf.set_xlim(*xlim)
        axf.set_ylim(0.0, 0.55)
        axf.tick_params(which="both", direction="in", labelsize=7.2,
                        top=True, right=True)
        axf.set_xlabel(label, fontsize=8.6)
        if col > 0:
            ax.set_yticklabels([])
            axf.set_yticklabels([])

    axes[0, 0].set_ylabel(r"$f_{\rm esc}$", fontsize=9.0)
    axes[1, 0].set_ylabel(rf"$f(f_{{\rm esc}}>{LEAKER_THRESHOLD:.1f})$", fontsize=8.4)
    axes[0, 0].legend(loc="upper left", fontsize=5.8, handlelength=1.2,
                      labelspacing=0.18, borderpad=0.3, ncol=2,
                      columnspacing=0.8, framealpha=0.85)
    axes[0, 1].set_title(
        rf"${m_lo:.1f} \leq \log_{{10}}(M_{{200}}/M_\odot) < {m_hi:.1f}$",
        fontsize=8.4, pad=4.0)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_leaker_property_panels"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print(f"\nmass window {m_lo}-{m_hi}; median f_esc across each property's range")
    for key, label, _ in QUANTS:
        print(f"  {key}:")
        for snap in snaps:
            d = data[snap]
            q = d[key]
            good = np.isfinite(q)
            if good.sum() < 4 * MIN_PER_BIN:
                continue
            lo_q = q <= np.percentile(q[good], 25)
            hi_q = q >= np.percentile(q[good], 75)
            f_lo, f_hi = np.median(d["fesc"][lo_q]), np.median(d["fesc"][hi_q])
            print(f"    z={d['z']:.2f}  low-quartile {f_lo:.4f}  "
                  f"high-quartile {f_hi:.4f}  ratio {f_hi / max(f_lo, 1e-12):.3f}")


if __name__ == "__main__":
    main()
