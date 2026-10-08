#!/usr/bin/env python3
"""Logarithmic sensitivity of f_esc to each source property, at fixed mass.

Earlier versions of this figure summarised each (property, mass, redshift)
cell either as a curve of median f_esc against the property, or as the ratio
of median f_esc between the top and bottom quartiles of that property. Both
have the same weakness: the quartile ratio depends on an arbitrary choice of
split, and the binned curve cannot be compared between properties that carry
different units and dynamic ranges. Worse, quartile splitting silently
assumes a continuous distribution, which fails for the zero-inflated
age-window shares.

The logarithmic slope

    beta = d ln f_esc / d ln q

removes all three problems. It is dimensionless, so r_src, stellar age and
the effective source count can be read on one axis; it uses every halo rather
than the top and bottom quarters; and beta = 0 is an unambiguous statement of
"this property carries no information about f_esc at fixed mass", needing no
reference value to compare against.

Two slopes are drawn per (property, mass window):

  solid   d ln f_esc / d ln q, halo mass fixed by the window
  dashed  the same coefficient with ln Ndot_int as a second regressor, i.e.
          the sensitivity at fixed mass AND fixed intrinsic photon rate.

The dashed line is the honest one wherever a property correlates with
luminosity: the top-vs-bottom-quartile companion test showed the apparent
n_eff effect at logM 11.0-11.6, z=4.75 falling from 1.8 to 1.3 once Ndot_int
was held fixed, and the gap between solid and dashed shows that luminosity
echo directly.

Slopes are OLS fits of ln f_esc on ln q (equal halo weight). Standard errors
at these sample sizes (1e5-1e7 haloes per point) are smaller than the plotted
line width, so error bars are not drawn; snapshot-to-snapshot wiggles are the
real noise floor. Two robustness checks run per cell and are printed, not
plotted: the slope refit through medians of ~12 quantile bins of ln q (guards
against leverage from the ln f_esc tail), and separate slopes above and below
the median q (guards against a non-monotonic dependence hiding behind one
number). Cells failing either check are flagged with '!'.

The dtm (dust-attenuated) variant is recomputed for comparison and printed;
the stellar-side quantities are variant-independent, so only f_esc changes.

Usage:
  python plot_source_property_slopes.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

VARIANT = "dustfree"
MIN_HALOES = 2000
N_ROBUST_BINS = 12

# (key, label, min stars for the property to be defined)
PROPS = (
    ("r_src", r"$r_{\rm src}/R_{200}$", 1),
    ("age_ndot", r"$\langle {\rm age}\rangle_{\dot N}$", 1),
    ("neff", r"$n_{\rm eff,src}$", 10),
)

# 0.5-dex bins nested inside the three bands of the AGN figure (fig21c:
# <10.5, 10.5-11.5, >=11.5), matching the main-text r_src figure.
MASS_WINDOWS = (
    (9.0,  9.5,  "#8c2d04"),
    (9.5, 10.0,  "#cc4c02"),
    (10.0, 10.5, "#ec7014"),
    (10.5, 11.0, "#3690c0"),
    (11.0, 11.5, "#045a8d"),
    (11.5, 13.5, "#08306b"),
)


def load_all():
    out = {}
    for p in sorted(CACHE_DIR.glob(f"full_source_props_snap*_{VARIANT}_v1.npz")):
        snap = int(p.name.split("snap")[1][:3])
        r = CACHE_DIR / f"full_rsrc_snap{snap:03d}_{VARIANT}_v1.npz"
        if not r.exists():
            print(f"  [skip] snap{snap:03d}: no r_src cache", flush=True)
            continue
        d, e = np.load(p), np.load(r)
        if not np.array_equal(d["gid"], e["gid"]):
            print(f"  [skip] snap{snap:03d}: gid mismatch", flush=True)
            continue
        rec = {
            "snap": snap,
            "logm": np.log10(np.clip(d["M_200"], 1.0, None)),
            "fesc": d["f_esc"],
            "ndot": d["Ndot_int"],
            "n_star": d["n_star"],
            "neff": d["neff"],
            "r_src": e["r_src"],
            "age_ndot": e["age_ndot"],
        }
        # dtm f_esc for the printed comparison; stellar-side quantities are
        # identical between variants, only the transfer differs
        pd = CACHE_DIR / f"full_source_props_snap{snap:03d}_dtm_v1.npz"
        if pd.exists():
            dd = np.load(pd)
            if np.array_equal(dd["gid"], d["gid"]):
                rec["fesc_dtm"] = dd["f_esc"]
        out[float(d["z"])] = rec
    return out


def _clean(q, fesc, ndot=None):
    good = np.isfinite(q) & np.isfinite(fesc) & (q > 0.0) & (fesc > 0.0)
    if ndot is not None:
        good &= np.isfinite(ndot) & (ndot > 0.0)
    if np.count_nonzero(good) < MIN_HALOES:
        return None
    x = np.log(q[good])
    if x.std() < 1e-6:
        return None
    y = np.log(fesc[good])
    if ndot is None:
        return x, y
    return x, y, np.log(ndot[good])


def log_slope(q, fesc):
    got = _clean(q, fesc)
    if got is None:
        return None
    x, y = got
    return float(np.cov(x, y, bias=True)[0, 1] / x.var())


def partial_log_slope(q, fesc, ndot):
    """Coefficient of ln q in the OLS fit ln f_esc ~ ln q + ln Ndot_int."""
    got = _clean(q, fesc, ndot)
    if got is None:
        return None
    x1, y, x2 = got
    if x2.std() < 1e-6:
        return log_slope(q, fesc)
    X = np.column_stack([x1 - x1.mean(), x2 - x2.mean()])
    coef, *_ = np.linalg.lstsq(X, y - y.mean(), rcond=None)
    return float(coef[0])


def robustness(q, fesc, ols):
    """(binned-median slope, low-half slope, high-half slope, flag)."""
    got = _clean(q, fesc)
    if got is None or ols is None:
        return None, None, None, ""
    x, y = got
    edges = np.quantile(x, np.linspace(0.0, 1.0, N_ROBUST_BINS + 1))
    xm, ym = [], []
    for i in range(N_ROBUST_BINS):
        m = (x >= edges[i]) & (x <= edges[i + 1] if i == N_ROBUST_BINS - 1
                               else x < edges[i + 1])
        if np.count_nonzero(m) < 50:
            continue
        xm.append(np.median(x[m]))
        ym.append(np.median(y[m]))
    b_bin = None
    if len(xm) >= 6:
        xm, ym = np.array(xm), np.array(ym)
        if xm.std() > 1e-9:
            b_bin = float(np.cov(xm, ym, bias=True)[0, 1] / xm.var())
    med = np.median(x)
    b_lo = b_hi = None
    lo, hi = x <= med, x > med
    if lo.sum() > 200 and x[lo].std() > 1e-6:
        b_lo = float(np.cov(x[lo], y[lo], bias=True)[0, 1] / x[lo].var())
    if hi.sum() > 200 and x[hi].std() > 1e-6:
        b_hi = float(np.cov(x[hi], y[hi], bias=True)[0, 1] / x[hi].var())
    flag = ""
    if b_bin is not None and abs(b_bin - ols) > 0.3 * max(abs(ols), 0.02):
        flag = "!"
    if (b_lo is not None and b_hi is not None
            and b_lo * b_hi < 0 and min(abs(b_lo), abs(b_hi)) > 0.02):
        flag = "!"
    return b_bin, b_lo, b_hi, flag


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()

    data = load_all()
    if not data:
        raise SystemExit(f"no paired caches under {CACHE_DIR}")
    zs = np.array(sorted(data))
    n_dtm = sum(1 for z in zs if "fesc_dtm" in data[z])
    print(f"[data] {zs.size} snapshots, z = {zs.min():.2f}-{zs.max():.2f}; "
          f"dtm available for {n_dtm}")

    fig, axes = plt.subplots(1, len(PROPS), figsize=(7.1, 2.6), sharey=True)
    flagged = []

    for col, (key, label, min_star) in enumerate(PROPS):
        ax = axes[col]
        ax.axhline(0.0, color="0.6", lw=0.9, ls=":", zorder=1)
        for m_lo, m_hi, colour in MASS_WINDOWS:
            zz, bb, pp = [], [], []
            for z in zs:
                d = data[z]
                sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                       & (d["n_star"] >= min_star))
                if np.count_nonzero(sel) < MIN_HALOES:
                    continue
                q, fe, nd = d[key][sel], d["fesc"][sel], d["ndot"][sel]
                b = log_slope(q, fe)
                if b is None:
                    continue
                _bin, _lo, _hi, flg = robustness(q, fe, b)
                if flg:
                    flagged.append((key, m_lo, m_hi, z, b, _bin, _lo, _hi))
                p_ = partial_log_slope(q, fe, nd)
                zz.append(z)
                bb.append(b)
                pp.append(p_ if p_ is not None else np.nan)
            if len(zz) < 3:
                continue
            ax.plot(zz, bb, "-o", color=colour, lw=1.5, ms=2.8, zorder=3,
                    label=(f"≥{m_lo:.1f}" if m_hi > 13 else f"{m_lo:.1f}–{m_hi:.1f}")
                    if col == 0 else None)
            ax.plot(zz, pp, "--", color=colour, lw=1.1, zorder=2, alpha=0.85)
        ax.set_xlim(zs.max() + 0.4, zs.min() - 0.3)
        ax.tick_params(which="both", direction="in", labelsize=7.6,
                       top=True, right=True)
        ax.set_title(label, fontsize=9.0, pad=4.0)
        ax.set_xlabel("Redshift", fontsize=8.8)
        if col == 0:
            ax.set_ylabel(r"$\mathrm{d}\ln f_{\rm esc}\,/\,\mathrm{d}\ln q$",
                          fontsize=8.8)

    handles, labels = axes[0].get_legend_handles_labels()
    leg1 = fig.legend(handles, labels, loc="upper center",
                      bbox_to_anchor=(0.40, 0.995), fontsize=6.8,
                      handlelength=1.6, labelspacing=0.25, borderpad=0.3,
                      ncol=6, columnspacing=1.0, framealpha=0.9, frameon=True,
                      title=r"$\log_{10}(M_{200}/M_\odot)$",
                      title_fontsize=6.8)
    style_handles = [
        Line2D([], [], color="0.25", ls="-", lw=1.5),
        Line2D([], [], color="0.25", ls="--", lw=1.1),
    ]
    fig.legend(style_handles,
               ["fixed mass", r"fixed mass and $\dot{N}_{\rm int}$"],
               loc="upper center", bbox_to_anchor=(0.845, 0.995), fontsize=6.4,
               handlelength=1.8, labelspacing=0.25, borderpad=0.3, ncol=1,
               framealpha=0.9, frameon=True)
    fig.add_artist(leg1)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.185, top=0.76,
                        wspace=0.09)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_source_property_slopes"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    # ---- printed diagnostics ------------------------------------------
    print("\nfull slope table  (ols / partial ; '!'=failed robustness)")
    for key, _lab, min_star in PROPS:
        print(f"  {key}:")
        for m_lo, m_hi, _c in MASS_WINDOWS:
            row = []
            for z in zs:
                d = data[z]
                sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                       & (d["n_star"] >= min_star))
                if np.count_nonzero(sel) < MIN_HALOES:
                    row.append(f"{z:.1f}:--")
                    continue
                q, fe, nd = d[key][sel], d["fesc"][sel], d["ndot"][sel]
                b = log_slope(q, fe)
                if b is None:
                    row.append(f"{z:.1f}:--")
                    continue
                p_ = partial_log_slope(q, fe, nd)
                *_r, flg = robustness(q, fe, b)
                row.append(f"{z:.1f}:{b:+.3f}/{p_:+.3f}{flg}")
            print(f"    {m_lo:.1f}-{m_hi:.1f}  " + " ".join(row))

    if flagged:
        print("\nrobustness failures (ols vs binned-median vs half-slopes):")
        for key, m_lo, m_hi, z, b, b_bin, b_lo, b_hi in flagged:
            print(f"  {key} logM {m_lo:.1f}-{m_hi:.1f} z={z:.2f}: "
                  f"ols={b:+.3f} binned={b_bin if b_bin is None else f'{b_bin:+.3f}'} "
                  f"halves=({b_lo if b_lo is None else f'{b_lo:+.3f}'},"
                  f"{b_hi if b_hi is None else f'{b_hi:+.3f}'})")
    else:
        print("\nrobustness: all cells pass (binned-median within 30% of OLS,"
              " no sign-opposed half-slopes)")

    if n_dtm:
        print("\ndtm vs dustfree (ols slope, z=4.75 and z~7.0)")
        for key, _lab, min_star in PROPS:
            for m_lo, m_hi, _c in MASS_WINDOWS:
                cells = []
                for z_t in (4.75, 6.99):
                    z = zs[np.argmin(np.abs(zs - z_t))]
                    d = data[z]
                    if "fesc_dtm" not in d:
                        continue
                    sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                           & (d["n_star"] >= min_star))
                    if np.count_nonzero(sel) < MIN_HALOES:
                        continue
                    b_df = log_slope(d[key][sel], d["fesc"][sel])
                    b_dt = log_slope(d[key][sel], d["fesc_dtm"][sel])
                    if b_df is None or b_dt is None:
                        continue
                    cells.append(f"z={z:.1f}: df={b_df:+.3f} dtm={b_dt:+.3f}")
                if cells:
                    print(f"  {key} logM {m_lo:.1f}-{m_hi:.1f}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
