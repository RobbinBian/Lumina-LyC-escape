#!/usr/bin/env python3
"""What still tracks f_esc once halo mass and ionizing output are held fixed.

Replaces the matched-cell slopegraph. That figure binned the massive-map
sample in 0.15 dex cells of both M200 and Ndot_int, kept only cells holding at
least four haloes in each of the top and bottom f_esc quartiles, and compared
cell medians. The control was sound but the accounting was brutal: on snap080
ten of forty-four cells survived and the curve rested on 310 of 2,432 haloes,
and because sparse cells sit in the tails, every epoch lost its whole
high-mass end (logM > 12 never appeared at any redshift). A reader is right to
ask what the discarded three quarters would have said, and to ask whether the
answer moves with the bin width.

Here the control is a regression rather than a partition. For each quantity q
a smooth trend surface is fitted over (log M200, log Ndot_int) and subtracted
from both q and f_esc; what remains is Spearman rank correlation between the
two sets of residuals. Same question, every halo answering it:

  rho(q, f_esc | M200, Ndot_int)

Three properties follow from that:

  * no halo is dropped, no quartile cut is taken, and the high-mass end is
    represented at its true weight
  * the uncertainty is a bootstrap over haloes (thousands to tens of
    thousands), not over surviving cells (ten to forty)
  * rank correlation does not care that f_esc is strongly skewed, so nothing
    needs logging or clipping first

The one free choice is how smooth the trend surface is. --converge refits at
several resolutions and prints the spread, so the claim that the result does
not hinge on the binning can be checked rather than asserted.

a50 and f_HI stay in the figure and stay separated: measured across the
massive sample they correlate with f_esc at about +0.95 and -0.9, so their
large residual correlations restate the selection rather than explain it.

Usage:
  python plot_leaker_partial_correlation.py
  python plot_leaker_partial_correlation.py --converge
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

import plot_massive_leaker_morphology_lines as base
import plot_massive_leaker_morphology_series as series
from lyc_plot_style import redshift_cmap_norm

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

VARIANT = "dustfree"
SEED = 20260825
N_BOOT = 400
# Trend-surface resolution: cells per axis. 8 is the default; --converge walks
# the list so the reader can see the answer settle.
N_GRID = 8
CONVERGE_GRIDS = (2, 4, 8, 16, 32)
MIN_HALOES = 200

QUANTS = (
    ("fN310", r"$f_{\dot N}(3\!-\!10\,{\rm Myr})$", "photons from 3--10 Myr stars", True),
    ("logneff", r"$\log_{10} n_{\rm eff,src}$", "effective source count", True),
    ("rsrc", r"$r_{\rm src}/R_{200}$", "source offset from centre", True),
    ("a50", r"$A_{50}$", "escape-sky covering fraction", False),
    ("fhi", r"$f_{\rm HI,abs}$", "HI absorbed fraction", False),
)


def detrend(values: np.ndarray, u: np.ndarray, v: np.ndarray,
            n_grid: int) -> np.ndarray:
    """Subtract the median of `values` within each (u, v) cell.

    A median rather than a mean, and a grid rather than a polynomial, so the
    trend surface cannot be dragged around by the tail of haloes that the old
    figure was discarding. Cells holding fewer than four haloes fall back to
    the global median, which leaves those haloes' residuals intact instead of
    removing them.
    """
    out = values - np.nanmedian(values)
    iu = np.clip(((u - u.min()) / max(u.ptp(), 1e-12) * n_grid).astype(int), 0, n_grid - 1)
    iv = np.clip(((v - v.min()) / max(v.ptp(), 1e-12) * n_grid).astype(int), 0, n_grid - 1)
    flat = iu * n_grid + iv
    for cell in np.unique(flat):
        m = flat == cell
        if np.count_nonzero(m) >= 4:
            out[m] = values[m] - np.nanmedian(values[m])
    return out


def partial_spearman(q: np.ndarray, fesc: np.ndarray, logm: np.ndarray,
                     logn: np.ndarray, n_grid: int, rng, n_boot: int = N_BOOT):
    good = np.isfinite(q) & np.isfinite(fesc) & np.isfinite(logm) & np.isfinite(logn)
    if np.count_nonzero(good) < MIN_HALOES:
        return None
    q, fesc, logm, logn = q[good], fesc[good], logm[good], logn[good]
    # rank first, so the trend surface is removed in rank space and the result
    # is a genuine Spearman partial correlation rather than a Pearson one on
    # ranked inputs
    rq = rankdata(q) / q.size
    rf = rankdata(fesc) / fesc.size
    eq = detrend(rq, logm, logn, n_grid)
    ef = detrend(rf, logm, logn, n_grid)
    point = float(np.corrcoef(eq, ef)[0, 1])
    n = eq.size
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = np.corrcoef(eq[idx], ef[idx])[0, 1]
    lo, hi = np.percentile(boot, [16.0, 84.0])
    raw = float(np.corrcoef(rq, rf)[0, 1])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n": int(n),
            "raw": raw}


def gather(snaps, n_grid, rng):
    stats = base.build_cache(force=False)
    results, z_by_snap, n_by_snap = {}, {}, {}
    for snap in snaps:
        pre = f"snap{snap:03d}"
        if f"{pre}_gid" not in stats:
            print(f"  [skip] snap{snap:03d} absent from lines cache", flush=True)
            continue
        z_by_snap[snap] = float(stats[f"{pre}_z"])
        gids = np.asarray(stats[f"{pre}_gid"], dtype=np.int64)
        fesc = np.asarray(stats[f"{pre}_fesc_{VARIANT}"], dtype=np.float64)
        logm = np.asarray(stats[f"{pre}_log_mhalo"], dtype=np.float64)
        logn = np.log10(np.clip(np.asarray(stats[f"{pre}_ndot_int"], dtype=np.float64), 1e-99, None))
        try:
            ages = series.read_source_age_for_map_gids(snap, gids)
            src = series.read_source_geometry_for_map_gids(snap, gids)
            gas = series.read_gas_opacity_for_map_gids(snap, gids, stats)
        except (FileNotFoundError, KeyError) as exc:
            print(f"  [skip] snap{snap:03d}: {exc}", flush=True)
            continue
        # read_source_geometry_for_map_gids returns {} when its cache is
        # absent, and read_source_age_for_map_gids does the same when the
        # catalog has no stars group, so the KeyError would land outside the
        # try block above rather than inside it.
        missing = [n for n, d, k in (("geometry", src, "neff_src"),
                                     ("source age", ages, "f_ndot_age_lt10"),
                                     ("gas opacity", gas, "f_hi"))
                   if k not in d]
        if missing:
            print(f"  [skip] snap{snap:03d}: no {', '.join(missing)} cache", flush=True)
            continue
        qdata = {
            "fN310": ages["f_ndot_age_lt10"] - ages["f_ndot_age_lt3"],
            "logneff": np.log10(np.clip(src["neff_src"], 1e-99, None)),
            "rsrc": src["r_src_r200"],
            "a50": np.asarray(stats[f"{pre}_a50_{VARIANT}"], dtype=np.float64),
            "fhi": gas["f_hi"],
        }
        n_by_snap[snap] = int(np.isfinite(fesc).sum())
        for key, _lab, _desc, _indep in QUANTS:
            res = partial_spearman(np.asarray(qdata[key], dtype=np.float64),
                                   fesc, logm, logn, n_grid, rng)
            if res is not None:
                results[(snap, key)] = res
    return results, z_by_snap, n_by_snap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snaps", nargs="+", type=int, default=None)
    ap.add_argument("--converge", action="store_true",
                    help="refit at several trend-surface resolutions and print the spread")
    a = ap.parse_args()

    stats = base.build_cache(force=False)
    import re
    avail = sorted({int(m.group(1)) for k in stats
                    if (m := re.match(r"snap(\d+)_z$", k))})
    snaps = a.snaps if a.snaps else avail
    print(f"[data] snapshots available in lines cache: {avail}")
    print(f"[data] using: {snaps}")

    rng = np.random.default_rng(SEED)
    series.setup_style()
    results, z_by_snap, n_by_snap = gather(snaps, N_GRID, rng)
    # z_by_snap is set before the MIN_HALOES check inside partial_spearman,
    # so a snapshot can be "present" there with zero surviving quantities
    # (snap057: 68 haloes, under the 200 floor). Filtering on z_by_snap alone
    # left a legend entry with no plotted points. Require at least one result.
    snaps = [s for s in snaps
             if s in z_by_snap and any((s, key) in results for key, *_ in QUANTS)]

    if a.converge:
        print("\n[converge] rho at several trend-surface resolutions")
        for key, _lab, desc, _indep in QUANTS:
            line = f"  {key:8s}"
            for g in CONVERGE_GRIDS:
                r2, _z, _n = gather(snaps, g, np.random.default_rng(SEED))
                vals = [r2[(s, key)]["point"] for s in snaps if (s, key) in r2]
                line += f"  n={g:<2d}:{np.median(vals):+.3f}"
            print(line + f"   ({desc})")
        return

    # Redshift on the x axis, one line per quantity. The first version put
    # the correlation on x and stacked quantities as rows, which buried the
    # two things actually worth seeing: that the source properties sit near
    # zero at every epoch, and that r_src changes sign around z = 5.5. With
    # tens of thousands of haloes the bootstrap intervals are narrower than
    # the markers, so they are drawn as a band rather than as error bars.
    zs = np.array([z_by_snap[s_] for s_ in snaps])
    zorder_ = np.argsort(zs)
    zs = zs[zorder_]
    snaps_z = [snaps[i] for i in zorder_]

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.08})
    palette = {"fN310": "#2f6fb2", "logneff": "#e0952a", "rsrc": "#12796b",
               "a50": "#8d5bb5", "fhi": "#c0403c"}
    marks = {"fN310": "o", "logneff": "s", "rsrc": "D", "a50": "o", "fhi": "s"}

    for ax, indep_wanted in zip(axes, (True, False)):
        ax.axhline(0.0, color="0.6", lw=0.8, ls="--", zorder=1)
        for key, label, _desc, indep in QUANTS:
            if indep is not indep_wanted:
                continue
            pts = [(z, results[(s_, key)]) for z, s_ in zip(zs, snaps_z)
                   if (s_, key) in results]
            if not pts:
                continue
            zz = np.array([a for a, _ in pts])
            yy = np.array([b["point"] for _, b in pts])
            lo = np.array([b["lo"] for _, b in pts])
            hi = np.array([b["hi"] for _, b in pts])
            c = palette[key]
            ax.fill_between(zz, lo, hi, color=c, alpha=0.22, lw=0, zorder=2)
            ax.plot(zz, yy, color=c, lw=1.3, zorder=3)
            ax.plot(zz, yy, marks[key], color=c, ms=3.4, mec="white", mew=0.5,
                    zorder=4, label=label)
        ax.tick_params(which="both", direction="in", labelsize=7.4,
                       top=True, right=True)
        ax.set_xlim(zs.max() + 0.25, zs.min() - 0.25)

    axes[0].set_ylim(-0.30, 0.30)
    axes[0].set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    axes[0].legend(loc="upper left", fontsize=6.6, handlelength=1.4,
                   labelspacing=0.25, borderpad=0.35, framealpha=0.85)
    axes[0].text(0.975, 0.06, "independent source properties",
                 transform=axes[0].transAxes, fontsize=6.4, color="0.35",
                 ha="right", va="bottom")
    axes[1].set_ylim(-1.12, 1.12)
    axes[1].set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axes[1].legend(loc="center left", fontsize=6.6, handlelength=1.4,
                   labelspacing=0.25, borderpad=0.35, framealpha=0.85)
    # off the zero line, which the label used to sit on top of
    axes[1].text(0.975, 0.30, r"restates the $f_{\rm esc}$ cut",
                 transform=axes[1].transAxes, fontsize=6.4, color="0.35",
                 ha="right", va="center")
    axes[1].set_xlabel(r"redshift $z$")
    # A shared ylabel via supylabel landed on the tick numbers; place it on the
    # figure by hand instead, after tight_layout has fixed the axes positions.
    fig.tight_layout(rect=(0.10, 0.0, 1.0, 1.0))
    fig.text(0.008, 0.55,
             r"$\rho\,(q,\ f_{\rm esc}\ \vert\ M_{200},\ \dot{N}_{\rm int})$",
             fontsize=8.4, rotation=90, ha="left", va="center")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_leaker_partial_correlation"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print(f"\nvariant={VARIANT}; partial Spearman, trend surface {N_GRID}x{N_GRID}")
    for snap in snaps:
        print(f"  z={z_by_snap[snap]:.1f}  ({n_by_snap[snap]:,} haloes)")
        for key, _lab, desc, _indep in QUANTS:
            r = results.get((snap, key))
            if r is None:
                print(f"    {key:8s} too few haloes")
                continue
            print(f"    {key:8s} rho={r['point']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]"
                  f"  n={r['n']:>6,}  uncontrolled={r['raw']:+.3f}  ({desc})")


if __name__ == "__main__":
    main()
