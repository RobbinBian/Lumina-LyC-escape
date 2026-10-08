#!/usr/bin/env python3
"""What distinguishes a massive leaker from a matched non-leaker.

Matched-control analysis: halos of the massive map subsample are binned in
0.15-dex cells of both M200 and Ndot_int, and within each populated cell the
top and bottom quartiles of the total escape fraction are compared, so neither
halo mass nor ionizing luminosity can drive the differences.

Presented as effect sizes rather than five separate slopegraphs, for two
reasons.  With one panel per quantity each carrying its own y-range, a reader
cannot tell whether the +0.04 shift in A_50 is larger or smaller than the
-0.02 shift in f_HI,abs, and that ranking is the point.  And the slopegraph
expressed no uncertainty, so a coherent shift and a noisy one looked alike.

The x position is the median per-cell (high - low) difference divided by the
robust scatter of that quantity across the whole massive sample: how far the
leaker/non-leaker distinction moves a property, relative to how much it varies
anyway.  Bars are bootstrap 16-84 per cent intervals.

Two of the five are separated at the bottom because they are not independent
of the selection: measured across the massive sample, A_50 correlates with
f_esc at +0.97 and f_HI,abs at -0.95, so their large shifts largely restate
the quartile cut rather than explaining it.  The three independent source
properties above them move by only a few tenths of the population scatter,
which is the honest headline and is consistent with the weak single-property
predictive power reported in Section 4.

Escape fractions and A_50 use the dust-free variant, matching the rest of the
paper (this figure previously read the dtm columns).
"""

from __future__ import annotations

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
# Every snapshot the massive-map cache carries, not the three it used to
# show. snap116/121 hold the largest massive samples by far (36,645 and
# 48,234 haloes) and were also the two whose stars/ labels were almost
# entirely scrambled before the 2026-08-24 repair, so leaving them out both
# threw away the best statistics and hid the epochs most worth rechecking.
# snap057 is dropped, not forgotten: its massive map holds 68 haloes, and the
# matched-cell test (0.15 dex in both M200 and Ndot_int, min 4 per cell)
# returns no populated cell for any of the five quantities. Including it would
# add a legend entry with nothing plotted under it.
SNAPS = (80, 92, 97, 116, 121)
# Rows are ordered by the physical chain they describe: which stars are
# shining, how the sources sit in the halo, what the sky looks like, and what
# the gas does to the photons.
# Split by whether the quantity is an independent halo/source property or is
# tied to the selection variable by construction.  Selecting on f_esc and then
# reporting that f_HI,abs fell and A_50 rose is close to circular: measured
# against f_esc across the massive sample they correlate at -0.95 and +0.97.
# They are kept because a reader will ask, but they are separated and their
# correlation is printed so they cannot be read as mechanisms.
QUANTS = (
    ("fN310", r"$f_{\dot N}(3{-}10\,{\rm Myr})$", "photons from 3--10 Myr stars", True),
    ("logneff", r"$\log_{10}N_{\rm src}^{\rm eff}$", "effective source count", True),
    ("rsrc", r"$r_{\rm src}/R_{200}$", "source offset from centre", True),
    ("a50", r"$A_{50}$", "escape-sky covering fraction", False),
    ("fhi", r"$f_{\rm HI,abs}$", "HI absorbed fraction", False),
)
N_BOOT = 2000
SEED = 20260728


def robust_scatter(values: np.ndarray) -> float:
    """1.4826 * MAD -- a Gaussian-consistent SD that a few odd cells cannot set."""
    med = np.median(values)
    return 1.4826 * float(np.median(np.abs(values - med)))


def effect_size(lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator, scale: float):
    """Paired shift in units of the quantity's population scatter.

    The denominator is the spread of the quantity across the whole massive
    sample, not the spread of the paired differences: the question the figure
    answers is "how far does the leaker/non-leaker distinction move this
    property compared with how much it varies anyway", and dividing by the
    difference scatter instead would score a tiny but perfectly repeatable
    shift as enormous.
    """
    d = np.asarray(hi, float) - np.asarray(lo, float)
    d = d[np.isfinite(d)]
    if d.size < 4 or not np.isfinite(scale) or scale <= 0.0:
        return None
    point = float(np.median(d)) / scale
    idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
    draws = np.median(d[idx], axis=1) / scale
    lo_ci, hi_ci = np.percentile(draws, [16.0, 84.0])
    return {
        "point": point,
        "lo": float(lo_ci),
        "hi": float(hi_ci),
        "n": int(d.size),
        "frac_same_sign": float(np.mean(np.sign(d) == np.sign(np.median(d)))),
        "raw_lo": float(np.median(lo)),
        "raw_hi": float(np.median(hi)),
    }


def main() -> None:
    stats = base.build_cache(force=False)
    series.setup_style()
    rng = np.random.default_rng(SEED)

    results: dict[tuple[int, str], dict] = {}
    z_by_snap: dict[int, float] = {}
    for snap in SNAPS:
        prefix = f"snap{snap:03d}"
        z_by_snap[snap] = float(stats[f"{prefix}_z"])
        gids = np.asarray(stats[f"{prefix}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{prefix}_fesc_{VARIANT}"], dtype=np.float64)
        log_mhalo = np.asarray(stats[f"{prefix}_log_mhalo"], dtype=np.float64)
        log_ndot = np.log10(
            np.clip(np.asarray(stats[f"{prefix}_ndot_int"], dtype=np.float64), 1.0e-99, None)
        )
        a50 = np.asarray(stats[f"{prefix}_a50_{VARIANT}"], dtype=np.float64)
        ages = series.read_source_age_for_map_gids(snap, gids)
        src = series.read_source_geometry_for_map_gids(snap, gids)
        gas = series.read_gas_opacity_for_map_gids(snap, gids, stats)
        qdata = {
            "fN310": ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"],
            "logneff": np.log10(np.clip(src["neff_src"], 1.0e-99, None)),
            "rsrc": src["r_src_r200"],
            "a50": a50,
            "fhi": gas["f_hi"],
        }
        for key, _label, _desc, _indep in QUANTS:
            q = np.asarray(qdata[key], dtype=np.float64)
            tab = series.matched_bin_arrow_table(log_mhalo, log_ndot, fesc, q, q, min_per_bin=4)
            res = effect_size(tab["x0"], tab["x1"], rng, robust_scatter(q[np.isfinite(q)]))
            if res is not None:
                good = np.isfinite(q) & np.isfinite(fesc)
                res["corr_fesc"] = float(np.corrcoef(fesc[good], q[good])[0, 1])
                results[(snap, key)] = res

    n_row = len(QUANTS)
    fig, ax = plt.subplots(figsize=(3.45, 3.75))
    ax.axvline(0.0, color="0.55", lw=0.9, ls="--", zorder=1)
    # Colour by redshift on the paper's shared scale rather than an arbitrary
    # palette, so this figure reads against fig19 and fig06c.
    cmap, norm = redshift_cmap_norm()
    offsets = np.linspace(0.30, -0.30, len(SNAPS))
    for snap, off in zip(SNAPS, offsets):
        color = cmap(norm(z_by_snap[snap]))
        xs, ys = [], []
        for j, (key, _label, _desc, _indep) in enumerate(QUANTS):
            res = results.get((snap, key))
            if res is None:
                continue
            y = n_row - 1 - j + off
            ax.plot([res["lo"], res["hi"]], [y, y], color=color, lw=1.2,
                    solid_capstyle="butt", zorder=2)
            xs.append(res["point"])
            ys.append(y)
        ax.scatter(xs, ys, s=11, color=color, zorder=3, edgecolor="white", linewidth=0.4,
                   label=rf"$z={z_by_snap[snap]:.1f}$")

    n_indep = sum(1 for q in QUANTS if q[3])
    divider = n_row - n_indep - 0.5
    ax.axhline(divider, color="0.7", lw=0.7, ls="-")
    ax.set_yticks(range(n_row))
    ax.set_yticklabels([q[1] for q in QUANTS][::-1], fontsize=8.0)
    ax.set_ylim(-0.95, n_row - 0.25)
    ax.set_xlabel("shift per population scatter, high $-$ low $f_{\\rm esc}$")
    ax.legend(loc="upper left", fontsize=6.0, handlelength=1.0, labelspacing=0.2,
              borderpad=0.3, ncol=2, columnspacing=0.9, framealpha=0.85)
    ax.tick_params(which="both", direction="in", labelsize=7.4, top=True, right=True)

    # flag the two rows that are not independent of the selection variable
    x0, x1 = ax.get_xlim()
    ax.text(x0 + 0.025 * (x1 - x0), divider - 0.22,
            "restates the $f_{\\rm esc}$ cut:",
            fontsize=6.0, color="0.4", ha="left", va="center")
    for j, (key, _label, _desc, indep) in enumerate(QUANTS):
        if indep:
            continue
        res = results.get((SNAPS[-1], key))
        if res is None:
            continue
        # annotate on whichever side the markers are not
        left = res["point"] > 0.0
        ax.text(x0 + 0.025 * (x1 - x0) if left else x1 - 0.025 * (x1 - x0),
                n_row - 1 - j,
                rf"$r(f_{{\rm esc}})={res['corr_fesc']:+.2f}$",
                fontsize=6.0, color="0.4",
                ha="left" if left else "right", va="center")

    fig.subplots_adjust(left=0.30, right=0.985, bottom=0.135, top=0.985)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_leaker_mechanism_slopegraph.png"
    fig.savefig(out, dpi=320, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}", flush=True)

    print(f"\nvariant={VARIANT}; standardized shift = median(paired diff) / (1.4826*MAD)")
    for snap in SNAPS:
        print(f"  z={z_by_snap[snap]:.1f}")
        for key, _label, desc, _indep in QUANTS:
            r = results.get((snap, key))
            if r is None:
                print(f"    {key:8s} insufficient cells")
                continue
            print(f"    {key:8s} {r['point']:+6.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]  "
                  f"n={r['n']:3d}  same-sign={100*r['frac_same_sign']:4.0f}%  "
                  f"raw {r['raw_lo']:.4g}->{r['raw_hi']:.4g}  r(fesc)={r['corr_fesc']:+.2f}  ({desc})")


if __name__ == "__main__":
    main()
