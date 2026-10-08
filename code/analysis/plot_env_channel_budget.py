#!/usr/bin/env python3
"""Which absorption channel carries the environmental f_esc effect? (fig24)

fig22 measures an excess escape fraction in overdense regions at fixed halo
mass, and fig23 shows that conditioning on the local ionizing energy density
absorbs it while conditioning on the reionization redshift does not. That is
a statistical argument. This figure is the physical one.

COLT solves the radiative transfer inside 2 R_200, which for the log M ~ 9.4
haloes carrying the signal is 0.09 cMpc, a hundred times smaller than the
10 cMpc top-hat defining the environment. The surrounding IGM therefore
cannot absorb these photons itself: whatever environment does, it must act
on the gas INSIDE the COLT domain. Since

    f_esc + f_HI + f_HeI + f_HeII + f_abs = 1

holds per halo to 2e-3 (verified on the catalogs), any environmental change
in f_esc must appear as an equal and opposite change in one of the
absorption channels. Splitting the difference by channel says which.

Top: the difference between the densest and sparsest overdensity tertiles at
fixed halo mass, channel by channel. The escape excess and the neutral
hydrogen deficit lie on top of each other, mirrored about zero, and the
other three channels are flat.
Bottom: the share of the escape excess each channel accounts for.

Reads the caches written by _env_channels.py (SLURM job env_channels.slurm).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import CACHE_DIR, OUT_DIR  # noqa: E402
from plot_env_ratio_curves import (  # noqa: E402
    FRAME_LW,
    LINE_LW,
    PANEL_GRID,
    line_outline,
    setup_style,
)
from plot_global_emissivity_overview import cosmic_time_gyr  # noqa: E402

SNAPS = (36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# The mass bin the text quotes for the transient, and each epoch's peak.
SUMMARY_LOGM = 9.4
# A tertile of the mass bin's halos must hold at least this many to be used.
MIN_COUNT = 2000

CHANNELS = (
    ("f_esc", r"$\Delta f_{\rm esc}$", "#111111", "-", 1.00),
    ("f_HI", r"$-\Delta f_{\rm HI}$", "#c43a3a", "--", 0.80),
    ("f_HeI", r"$-\Delta f_{\rm HeI}$", "#d89c27", ":", 0.80),
    ("f_HeII", r"$-\Delta f_{\rm HeII}$", "#2f9e44", "-.", 0.62),
    ("f_abs", r"$-\Delta f_{\rm abs}$ (dust)", "#3182bd", (0, (1, 3)), 0.62),
)
# Every channel except f_esc is plotted with its sign flipped, so a channel
# that gives up exactly what escape gains lands on top of the f_esc curve
# instead of mirroring it across zero. Stated in the legend and the caption.


def deltas_for(snap: int, variant: str):
    """(z, {channel: high-tertile minus low-tertile mean}) at SUMMARY_LOGM.

    Environment tertiles are cut on the halo counts within this one mass bin,
    so the split is at fixed halo mass exactly as in fig22, not on the
    volume-wide overdensity distribution.
    """
    path = CACHE_DIR / f"env_channels_snap{snap:03d}_r10_grid256_{variant}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as d:
        z = float(np.asarray(d["z"]))
        count = np.asarray(d["count"], dtype=np.float64)
        mass_edges = np.asarray(d["mass_edges"], dtype=np.float64)
        sums = {k: np.asarray(d[f"sum_{k}"], dtype=np.float64)
                for k, *_ in CHANNELS if f"sum_{k}" in d}

    centers = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    j = int(np.argmin(np.abs(centers - SUMMARY_LOGM)))
    row = count[j]
    if row.sum() <= 0:
        return None
    cdf = np.cumsum(row) / row.sum()
    lo_mask, hi_mask = cdf <= 1.0 / 3.0, cdf >= 2.0 / 3.0
    n_lo, n_hi = row[lo_mask].sum(), row[hi_mask].sum()
    if n_lo < MIN_COUNT or n_hi < MIN_COUNT:
        return None

    out = {}
    for key in sums:
        s = sums[key][j]
        out[key] = s[hi_mask].sum() / n_hi - s[lo_mask].sum() / n_lo
    return z, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for snap in SNAPS:
        got = deltas_for(snap, args.variant)
        if got is None:
            print(f"[skip] snap{snap:03d}")
            continue
        rows.append(got)
        print(f"[cache] snap{snap:03d}  z={got[0]:.2f}")
    rows.sort(key=lambda r: r[0])

    z = np.asarray([r[0] for r in rows])
    x = -cosmic_time_gyr(z)
    d_esc = np.asarray([r[1].get("f_esc", np.nan) for r in rows])

    fig, (ax_d, ax_s) = plt.subplots(figsize=(3.9, 5.15), nrows=2, sharex=True,
                                     gridspec_kw={"height_ratios": [1.0, 0.62]})
    fig.subplots_adjust(left=0.215, right=0.965, bottom=0.105, top=0.975,
                        hspace=0.0)

    # --- top: the channel decomposition ------------------------------------
    ax_d.axhline(0.0, color="0.45", lw=0.9, ls=":", zorder=2)
    for key, label, color, ls, lwf in CHANNELS:
        vals = np.asarray([r[1].get(key, np.nan) for r in rows])
        if not np.any(np.isfinite(vals)):
            continue
        # f_esc keeps its sign; absorption channels are negated so that a
        # perfectly compensating channel overlies it.
        vals = vals if key == "f_esc" else -vals
        lw = LINE_LW * lwf
        ax_d.plot(x, vals, color=color, ls=ls, lw=lw,
                  path_effects=line_outline(lw, extra=0.9),
                  zorder=3.9 if key == "f_esc" else 3.5)
    # Headroom above the peak so the legend and the annotation clear it.
    ax_d.set_ylim(-0.032, 0.178)
    ax_d.set_ylabel(r"$\Delta$ (densest $-$ sparsest tertile)")
    ax_d.legend(
        handles=[Line2D([], [], color=c, ls=ls, lw=LINE_LW * lwf, label=lab)
                 for _k, lab, c, ls, lwf in CHANNELS],
        # Lower left: the curves rise out of zero on the high-z side and the
        # peak sits mid-panel, so the bottom-left corner is the only region
        # empty at every epoch. Upper left overlapped the z ~ 6 peak.
        loc="lower left", handlelength=2.0, borderpad=0.32, labelspacing=0.22,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.82,
    )
    ax_d.annotate(rf"$\log_{{10}} M_{{\rm halo}} \approx {SUMMARY_LOGM:g}$",
                  (0.965, 0.955), xycoords="axes fraction", ha="right",
                  va="top", fontsize=10.6, color="0.25")

    # --- bottom: share of the escape excess each channel carries -----------
    ax_s.axhline(0.0, color="0.45", lw=0.9, ls=":", zorder=2)
    ax_s.axhline(1.0, color="0.45", lw=0.9, ls=":", zorder=2)
    # Only where the escape excess is big enough that a share is meaningful;
    # below this the denominator is comparable to the run-to-run scatter.
    big = np.abs(d_esc) > 0.01
    for key, label, color, ls, lwf in CHANNELS:
        if key == "f_esc":
            continue
        vals = np.asarray([r[1].get(key, np.nan) for r in rows])
        share = np.where(big, -vals / d_esc, np.nan)
        if not np.any(np.isfinite(share)):
            continue
        lw = LINE_LW * lwf
        ax_s.plot(x, share, color=color, ls=ls, lw=lw,
                  path_effects=line_outline(lw, extra=0.9), zorder=3.5)
    ax_s.set_ylim(-0.08, 1.08)
    ax_s.set_ylabel("Share of $\\Delta f_{\\rm esc}$")

    z_ticks = np.asarray([5, 6, 7, 8, 10, 12], dtype=float)
    for ax in (ax_d, ax_s):
        ax.set_xticks(list(-cosmic_time_gyr(z_ticks)))
        ax.set_xlim(float(x.min()) - 0.02, float(x.max()) + 0.02)
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
        ax.tick_params(which="both", direction="in", top=False, right=False,
                       color="black", labelcolor="black")
        ax.tick_params(which="major", length=5.0, width=1.10)
        ax.tick_params(which="minor", length=2.7, width=0.78)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LW)
    ax_s.set_xticklabels([f"{t:g}" for t in z_ticks])
    ax_s.set_xlabel("Redshift")

    out = OUT_DIR / f"fig24_env_channel_budget_{args.variant}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    if args.variant == env.VARIANT:
        import shutil

        root = Path(__file__).resolve().parents[2]
        text_fig = root / "text" / "fig" / "fig24_env_channel_budget.pdf"
        text_fig.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out.with_suffix(".pdf"), text_fig)
        print(f"[sync] {text_fig}", flush=True)

    print(f"\nchannel decomposition at log10 M ~ {SUMMARY_LOGM:g}:")
    print("   z    d_f_esc    d_f_HI   HI share   HeI share   sum of all")
    for (zz, dd), is_big in zip(rows, big):
        tot = sum(dd.values())
        hi_s = -dd.get("f_HI", np.nan) / dd["f_esc"] if is_big else np.nan
        he_s = -dd.get("f_HeI", np.nan) / dd["f_esc"] if is_big else np.nan
        print(f" {zz:5.2f}  {dd['f_esc']:+.4f}  {dd.get('f_HI', np.nan):+.4f}   "
              f"{hi_s:6.3f}     {he_s:6.3f}     {tot:+.6f}")


if __name__ == "__main__":
    main()
