#!/usr/bin/env python3
"""Mechanism of the environmental f_esc effect (fig25), companion to fig22.

fig22 establishes the phenomenon: at fixed halo mass the densest tertile of
the volume is more transparent than the sparsest, peaking at a ratio of 1.45
near z = 6.3 and vanishing once overlap completes. It does not say why.

This figure answers that from DIRECT MEASUREMENTS only. Nothing here is
conditioned, stratified or matched: every curve is a difference of means
between the two extreme tertiles at fixed halo mass, or a tertile's own
value. The earlier stratified controls ("at fixed u_ion", "at fixed
z_reion") are deliberately excluded, since their numbers depend on the
stratification, and they live in plot_env_control_curves.py instead.

Three panels on a shared mass axis; the argument is the comparison of their
shapes, and the effect needs the first and third together:

  (a) DRIVER   Delta log10 u_ion, the environmental contrast in the local
               ionizing energy density. Peaks near 1e9 (a factor ~20) and
               decays to ~0.1 dex by 1e11: massive haloes sit inside their
               own ionized bubbles, so their own radiation drowns out any
               environmental difference and there is no lever to pull.
  (b) EFFECT   Delta f_esc (solid) against -Delta f_HI (dashed), same colour
               per epoch. They overlie each other at every epoch, so the
               extra escaping photons are, to 92-97%, photons that neutral
               hydrogen no longer absorbs. HeI carries the remaining few per
               cent; HeII and dust are identically zero (a correctness check,
               these are the dust-free runs).
  (c) HEADROOM each tertile's own f_HI, i.e. how much of its budget neutral
               hydrogen is still taking and therefore how much room the
               driver has to work in. All three are drawn: the sparsest is
               the un-irradiated baseline, the densest shows the same
               quantity after the environment has acted, and the middle one
               confirms the ordering is monotonic in environment. The
               baseline falls from ~0.6 to near zero, which is why the effect
               dies at the massive end even where (a) is still non-zero.

Tertiles throughout are the ones fig22 and Section~5 use: a single pair of
thresholds in log10 Delta_10 per snapshot, from the 1/3 and 2/3 quantiles of
the pooled halo population (plot_miralda_environment_density.py). They are
NOT re-cut within each mass bin, so the tertiles do not hold equal numbers at
every mass -- massive haloes genuinely prefer dense environments, and at
log M = 11.5 the densest tertile holds 71% of that bin.

Reads the caches from _env_uion.py (v2, for u_ion) and _env_channels.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import CACHE_DIR, OUT_DIR  # noqa: E402
from plot_env_ratio_curves import (  # noqa: E402
    FRAME_LW,
    LINE_LW,
    MASS_LIMITS,
    PANEL_GRID,
    REF_BAND,
    line_outline,
    setup_style,
)
from lyc_plot_style import REDSHIFT_TICKS, redshift_cmap_norm  # noqa: E402

# Defined here rather than imported from plot_env_control_curves, so this
# figure carries no dependency on the stratified analysis it deliberately
# leaves out. snap024 is absent because ren_320 has no output at its
# redshift (nearest is z = 15.046 against the catalog's 15.016).
SNAPS = (36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
MIN_COUNT = 2000


def uion_contrast(snap: int, variant: str):
    """(log-mass centers, Delta log10 u_ion between the extreme tertiles)."""
    p = CACHE_DIR / f"env_uion_v2_snap{snap:03d}_r10_grid256_{variant}.npz"
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as d:
        if "sum_log_uion" not in d:
            return None
        s = np.asarray(d["sum_log_uion"], dtype=np.float64)
        n = np.asarray(d["count_cell"], dtype=np.float64)
        edges = np.asarray(d["mass_edges"], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / n, np.nan)
    ok = (n[0] >= MIN_COUNT) & (n[2] >= MIN_COUNT)
    delta = np.where(ok, mean[2] - mean[0], np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), delta


def global_tertiles(snap: int, variant: str) -> np.ndarray:
    """The paper's tertile thresholds in log10 Delta_10, from fig22's cache.

    One pair of thresholds for the whole snapshot, computed over all haloes
    at once (plot_miralda_environment_density.py, `nanquantile` on the pooled
    log-overdensity). Not a per-mass-bin split: massive haloes really do live
    in denser environments, and that bias is part of what "densest tertile"
    means in fig22 and in Section~5 of the paper.
    """
    p = CACHE_DIR / f"miralda_env_density_snap{snap:03d}_r10_grid256_{variant}.npz"
    with np.load(p, allow_pickle=False) as d:
        return np.asarray(d["delta_tertiles"], dtype=np.float64)


def channel_profile(snap: int, variant: str):
    """(log-mass centers, {channel: hi-lo difference}, per-tertile f_HI).

    2026-08-22: this used to cut tertiles by halo count WITHIN each mass bin,
    which forces 33/33/33 everywhere and is NOT the split fig22 uses. The two
    disagree badly where it matters least for the effect but most for the
    eye: at log M = 11.5 the global cut puts 71% of that bin's haloes in the
    dense tertile and 3.9% in the sparse one, against 33/33 for the per-bin
    cut. Panel (a) reads the global cut out of the u_ion cache, so mixing the
    two put three panels of one figure on two different definitions. Now all
    three use the global thresholds.
    """
    p = CACHE_DIR / f"env_channels_snap{snap:03d}_r10_grid256_{variant}.npz"
    if not p.exists():
        return None
    keys = ("f_esc", "f_HI", "f_HeI", "f_HeII", "f_abs")
    with np.load(p, allow_pickle=False) as d:
        count = np.asarray(d["count"], dtype=np.float64)
        edges = np.asarray(d["mass_edges"], dtype=np.float64)
        delta_edges = np.asarray(d["delta_edges"], dtype=np.float64)
        sums = {k: np.asarray(d[f"sum_{k}"], dtype=np.float64) for k in keys
                if f"sum_{k}" in d}

    # The cache resolves overdensity in 0.1 dex bins, so the global threshold
    # is applied at bin-centre resolution. The thresholds sit near
    # log Delta = 0, where the bins are densely populated, so a halo is
    # mis-assigned only if it lies within 0.05 dex of a threshold.
    t_lo, t_hi = global_tertiles(snap, variant)
    dcen = 0.5 * (delta_edges[:-1] + delta_edges[1:])
    masks = (dcen < t_lo, (dcen >= t_lo) & (dcen < t_hi), dcen >= t_hi)

    n_m = count.shape[0]
    diff = {k: np.full(n_m, np.nan) for k in sums}
    # f_HI of each tertile in its own right, not a difference: panel (c).
    base = np.full((3, n_m), np.nan)
    for j in range(n_m):
        row = count[j]
        n_ter = [row[m].sum() for m in masks]
        if n_ter[0] < MIN_COUNT or n_ter[2] < MIN_COUNT:
            continue
        for k, s in sums.items():
            diff[k][j] = (s[j][masks[2]].sum() / n_ter[2]
                          - s[j][masks[0]].sum() / n_ter[0])
        if "f_HI" in sums:
            for t in range(3):
                if n_ter[t] >= MIN_COUNT:
                    base[t, j] = sums["f_HI"][j][masks[t]].sum() / n_ter[t]
    return 0.5 * (edges[:-1] + edges[1:]), diff, base


def style_panel(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlim(10.0 ** MASS_LIMITS[0], 10.0 ** MASS_LIMITS[1])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LW)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmap, norm = redshift_cmap_norm()

    rows, zs = [], []
    for snap in SNAPS:
        prof = channel_profile(snap, args.variant)
        uio = uion_contrast(snap, args.variant)
        if prof is None or uio is None:
            print(f"[skip] snap{snap:03d}")
            continue
        centers, diff, base = prof
        c_u, dlog = uio
        # The two caches bin mass independently (MASS_EDGES in both cases,
        # but written by different scripts), so this is checked rather than
        # assumed before the two are drawn on one axis.
        if not np.allclose(centers, c_u):
            raise RuntimeError(f"snap{snap:03d}: mass grids disagree between caches")
        path = CACHE_DIR / f"env_uion_v2_snap{snap:03d}_r10_grid256_{args.variant}.npz"
        with np.load(path, allow_pickle=False) as d:
            z = float(np.asarray(d["z"]))
        rows.append((snap, z, centers, diff, base, dlog))
        zs.append(z)
    print(f"[data] {len(rows)} epochs", flush=True)

    panel_left, panel_right, panel_top = 0.205, 0.965, 0.928
    fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(3.9, 7.4), sharex=True)
    fig.subplots_adjust(left=panel_left, right=panel_right, bottom=0.070,
                        top=panel_top, hspace=0.0)
    for ax in (ax_a, ax_b, ax_c):
        style_panel(ax)

    def inrange(centers, vals):
        m = (np.isfinite(vals) & (centers >= MASS_LIMITS[0])
             & (centers <= MASS_LIMITS[1]))
        return 10.0 ** centers[m], vals[m]

    def tag(ax, text):
        ax.annotate(text, (0.030, 0.945), xycoords="axes fraction", ha="left",
                    va="top", fontsize=11.4, color="0.12",
                    bbox=dict(boxstyle="round,pad=0.26", facecolor="white",
                              edgecolor="none", alpha=0.82))

    # High z first so the large-amplitude late curves sit on top, as in fig22.
    ordered = sorted(rows, key=lambda r: -r[1])

    # --- (a) the driver's own environmental contrast ------------------------
    ax_a.axhline(0.0, color="0.45", lw=0.9, ls=":", zorder=2)
    for _snap, z, centers, _diff, _base, dlog in ordered:
        x, y = inrange(centers, dlog)
        if x.size:
            ax_a.plot(x, y, color=cmap(norm(z)), lw=LINE_LW,
                      path_effects=line_outline(LINE_LW, extra=1.0), zorder=3.5)
    ax_a.set_ylabel(r"$\Delta \log_{10} u_{\rm ion}$")
    tag(ax_a, "(a) Driver")

    # --- (b) the effect and the channel that pays for it --------------------
    # Same colour for the pair at each epoch: the two lying on top of each
    # other IS the result, so they must not be separable by colour.
    ax_b.axhline(0.0, color="0.45", lw=0.9, ls=":", zorder=2)
    for _snap, z, centers, diff, _base, _dlog in ordered:
        col = cmap(norm(z))
        if "f_esc" in diff:
            x, y = inrange(centers, diff["f_esc"])
            if x.size:
                ax_b.plot(x, y, color=col, lw=LINE_LW,
                          path_effects=line_outline(LINE_LW, extra=1.0), zorder=3.5)
        if "f_HI" in diff:
            x, y = inrange(centers, -diff["f_HI"])
            if x.size:
                ax_b.plot(x, y, color=col, lw=LINE_LW * 0.52, ls="--",
                          path_effects=line_outline(LINE_LW * 0.52, extra=0.7),
                          zorder=3.7)
    ax_b.set_ylabel(r"$\Delta$ (hi $-$ lo tertile)")
    ax_b.legend(
        handles=[Line2D([], [], color="0.2", lw=LINE_LW,
                        label=r"$\Delta f_{\rm esc}$"),
                 Line2D([], [], color="0.2", lw=LINE_LW * 0.52, ls="--",
                        label=r"$-\Delta f_{\rm HI}$")],
        loc="upper right", handlelength=1.8, borderpad=0.28, labelspacing=0.18,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.82,
    )
    tag(ax_b, "(b) Effect")

    # --- (c) how much room the driver has to work in ------------------------
    # All three tertiles, not just the sparsest: the sparse curve alone is
    # the baseline, but showing the dense one beside it puts the effect on
    # the same axis in absolute terms, and the middle one confirms the
    # ordering is monotonic in environment rather than an extremes-only
    # artefact. Line weight decreases with density so the three are
    # separable at a glance without a third colour dimension.
    for _snap, z, centers, _diff, base, _dlog in ordered:
        col = cmap(norm(z))
        for t, (lw_f, ls) in enumerate(((1.00, "-"), (0.42, (0, (1, 2))),
                                        (0.62, "--"))):
            x, y = inrange(centers, base[t])
            if x.size:
                ax_c.plot(x, y, color=col, lw=LINE_LW * lw_f, ls=ls,
                          path_effects=line_outline(LINE_LW * lw_f, extra=0.7),
                          zorder=3.5 + 0.1 * t)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.set_ylabel(r"$f_{\rm HI}$ per tertile")
    ax_c.legend(
        handles=[Line2D([], [], color="0.2", lw=LINE_LW, label="sparsest"),
                 Line2D([], [], color="0.2", lw=LINE_LW * 0.42,
                        ls=(0, (1, 2)), label="middle"),
                 Line2D([], [], color="0.2", lw=LINE_LW * 0.62, ls="--",
                        label="densest")],
        loc="lower left", handlelength=1.8, borderpad=0.28, labelspacing=0.18,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.82,
    )
    tag(ax_c, "(c) Headroom")
    ax_c.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([panel_left, panel_top, panel_right - panel_left, 0.016])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    z_lo, z_hi = min(zs), max(zs)
    cb.ax.set_xlim(z_lo, z_hi)
    zt = np.arange(np.ceil(z_lo), np.floor(z_hi) + 0.5, 1.0)
    if zt.size < 2:
        zt = np.asarray([t for t in REDSHIFT_TICKS if z_lo <= t <= z_hi], dtype=float)
    cb.set_ticks(list(zt))
    cb.set_ticklabels([f"{t:g}" for t in zt])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Redshift", labelpad=4)
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(FRAME_LW)
    cb.ax.tick_params(which="major", direction="in", color="black",
                      labelcolor="black", length=5.0, width=1.05)

    out = OUT_DIR / f"fig25_env_mechanism_{args.variant}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    if args.variant == env.VARIANT:
        import shutil

        root = Path(__file__).resolve().parents[2]
        text_fig = root / "text" / "fig" / "fig25_env_mechanism.pdf"
        text_fig.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out.with_suffix(".pdf"), text_fig)
        print(f"[sync] {text_fig}", flush=True)

    # Quantitative backing for the caption. Pooled over every (mass, epoch)
    # cell, so it is a statement about the whole figure and not one epoch.
    du, de, prod = [], [], []
    for _snap, _z, centers, diff, base, dlog in rows:
        if "f_esc" not in diff:
            continue
        # base[0] is the sparsest tertile, the un-irradiated baseline.
        base_lo = base[0]
        ok = (np.isfinite(dlog) & np.isfinite(diff["f_esc"]) & np.isfinite(base_lo)
              & (centers >= MASS_LIMITS[0]) & (centers <= MASS_LIMITS[1]))
        du.append(dlog[ok])
        de.append(diff["f_esc"][ok])
        prod.append(dlog[ok] * base_lo[ok])
    du, de, prod = np.concatenate(du), np.concatenate(de), np.concatenate(prod)
    print(f"\npooled over {du.size} (mass, epoch) cells:")
    print(f"  r(Delta log u_ion,              Delta f_esc) = {np.corrcoef(du, de)[0, 1]:.3f}")
    print(f"  r(Delta log u_ion * f_HI(lo),   Delta f_esc) = {np.corrcoef(prod, de)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
