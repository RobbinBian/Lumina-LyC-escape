#!/usr/bin/env python3
"""Environmental f_esc enhancement across the (M_200, z) plane.

Replaces two slice-figures with one map.  The mass-resolved figure showed the
high/low overdensity ratio vs mass at a handful of redshifts; the timing
figure showed it vs redshift at a single mass.  Both are slices through the
same 2D surface, which is what panel (a) shows directly: where in mass and
redshift the environmental effect turns on at all.

Panel (b) keeps the one result those slices could not express -- that two
natural explanations for the effect both fail.  Restricting to halos inside
ionized bubbles, or reweighting the tertiles onto a common local
reionization redshift, each leaves the ratio essentially unchanged.

Colour is diverging about the null value ratio=1 (two hues, neutral midpoint,
midpoint pinned to 1.0 rather than to the middle of the data range).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_global_emissivity_overview import cosmic_time_gyr  # noqa: E402
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    OUT_DIR,
    hist_quantile_from_edges,
    setup_style,
)

SNAPS = (24, 36, 57, 74, 80, 92, 97, 111, 116, 121, 126)
MECH_SNAPS = (57, 74, 92, 97, 111)
TARGET_LOGM = 9.38
MIN_COUNT = 200          # per tertile, per (mass, z) cell
MASS_LIMITS = (7.75, 12.0)
Z_TICKS = (4.5, 5, 6, 7, 8, 10, 12, 15)
CMAP = "RdBu_r"          # two hues, neutral (white) midpoint -- not a rainbow
# Diverging limits are pinned to the null value (1.0) at the midpoint but are
# deliberately ASYMMETRIC: the ratio never falls below ~0.94, so a symmetric
# range would spend half the ramp on empty values and compress the real
# signal.  vmin is set well below the observed floor so that the sub-unity
# scatter reads as near-neutral noise rather than as a blue "deficit" signal.
RATIO_MIN, RATIO_MAX = 0.80, 1.45


def variant_cache(name: str, snap: int, variant: str) -> Path:
    return CACHE_DIR / f"{name}_snap{snap:03d}_r10_grid256_{variant}.npz"


def load_grid(variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (z array, mass centers, ratio grid[z, mass]) with gaps masked."""
    zs, rows = [], []
    mass_centers = None
    for snap in SNAPS:
        path = variant_cache("miralda_env_density", snap, variant)
        if not path.exists():
            # Emit an explicitly masked column instead of dropping the
            # snapshot.  Dropping it lets pcolormesh widen the neighbouring
            # cells across the gap, which paints a value we never measured --
            # here that would hide the z=6.99 peak behind a pale ~1.05 cell.
            for alt in ("dtm", "dustfree"):
                alt_path = variant_cache("miralda_env_density", snap, alt)
                if alt_path.exists():
                    with np.load(alt_path, allow_pickle=False) as d:
                        zs.append(float(np.asarray(d["z"])))
                        rows.append(np.full(np.asarray(d["mass_centers"]).shape, np.nan))
                    print(f"  [missing->masked] {path.name}", flush=True)
                    break
            else:
                print(f"  [missing, no z available] {path.name}", flush=True)
            continue
        with np.load(path, allow_pickle=False) as d:
            mc = np.asarray(d["mass_centers"], dtype=np.float64)
            mf = np.asarray(d["median_fesc"], dtype=np.float64)
            cnt = np.asarray(d["count"], dtype=np.float64)
            if mass_centers is None:
                mass_centers = mc
            ok = (cnt[0] >= MIN_COUNT) & (cnt[2] >= MIN_COUNT) & (mf[0] > 0) & np.isfinite(mf[2])
            ratio = np.where(ok, mf[2] / np.where(mf[0] > 0, mf[0], np.nan), np.nan)
            zs.append(float(np.asarray(d["z"])))
            rows.append(ratio)
    order = np.argsort(zs)[::-1]
    return np.asarray(zs)[order], mass_centers, np.asarray(rows)[order]


def load_mechanism(variant: str) -> dict[str, np.ndarray]:
    z, r_all, r_bub, r_zre = [], [], [], []
    for snap in MECH_SNAPS:
        base = variant_cache("miralda_env_density", snap, variant)
        if not base.exists():
            continue
        with np.load(base, allow_pickle=False) as d:
            mc = np.asarray(d["mass_centers"], dtype=np.float64)
            i = int(np.argmin(np.abs(mc - TARGET_LOGM)))
            mf = np.asarray(d["median_fesc"], dtype=np.float64)
            zz = float(np.asarray(d["z"]))
            all_ratio = mf[2, i] / mf[0, i]

        bub = variant_cache("env_bubble_membership", snap, variant)
        zre = variant_cache("env_zreion", snap, variant)
        if not (bub.exists() and zre.exists()):
            continue
        with np.load(bub, allow_pickle=False) as d:
            fe = np.asarray(d["fesc_edges"], dtype=np.float64)
            h_in = np.asarray(d["fesc_hist_in"], dtype=np.float64)
            q = [hist_quantile_from_edges(fe, h_in[e, i][None, :], 0.5, MIN_COUNT)[0] for e in (0, 2)]
            bub_ratio = q[1] / q[0]
        with np.load(zre, allow_pickle=False) as d:
            fe = np.asarray(d["fesc_edges"], dtype=np.float64)
            hist = np.asarray(d["hist"], dtype=np.float64)[:, i]
            w_ref = hist[0].sum(axis=-1)
            med = []
            for e in (0, 2):
                n_zr = hist[e].sum(axis=-1)
                scale = np.divide(w_ref, n_zr, out=np.zeros_like(w_ref), where=n_zr > 0)
                med.append(hist_quantile_from_edges(
                    fe, (hist[e] * scale[:, None]).sum(axis=0)[None, :], 0.5, MIN_COUNT)[0])
            zre_ratio = med[1] / med[0]

        z.append(zz)
        r_all.append(all_ratio)
        r_bub.append(bub_ratio)
        r_zre.append(zre_ratio)
    order = np.argsort(z)[::-1]
    return {
        "z": np.asarray(z)[order],
        "all": np.asarray(r_all)[order],
        "bubble": np.asarray(r_bub)[order],
        "zreion": np.asarray(r_zre)[order],
    }


def edges_from_centers(x: np.ndarray) -> np.ndarray:
    mid = 0.5 * (x[1:] + x[:-1])
    return np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()

    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"variant = {args.variant}", flush=True)
    zs, mass_centers, grid = load_grid(args.variant)
    mech = load_mechanism(args.variant)

    x = -cosmic_time_gyr(zs)
    x_edges = edges_from_centers(x)
    y_edges = edges_from_centers(mass_centers)
    masked = np.ma.masked_invalid(grid.T)  # (mass, z)

    fig, (ax_m, ax_b) = plt.subplots(
        2, 1, figsize=(4.6, 5.5), sharex=True,
        gridspec_kw={"height_ratios": (1.0, 0.52), "hspace": 0.06},
    )

    norm = TwoSlopeNorm(vcenter=1.0, vmin=RATIO_MIN, vmax=RATIO_MAX)
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad("0.92")
    mesh = ax_m.pcolormesh(x_edges, y_edges, masked, cmap=cmap, norm=norm, shading="flat")
    ax_m.set_ylabel(r"$\log_{10}(M_{200}/M_\odot)$")
    ax_m.set_ylim(*MASS_LIMITS)
    ax_m.axhline(TARGET_LOGM, color="0.25", lw=0.7, ls=":")
    ax_m.text(
        min(x_edges), TARGET_LOGM + 0.08, " panel (b)", fontsize=6.4, color="0.25",
        ha="left", va="bottom",
    )
    # label the masked column so the grey stripe reads as "not measured"
    for k, zz in enumerate(zs):
        if np.all(~np.isfinite(grid[k])):
            ax_m.text(
                x[k], MASS_LIMITS[1] - 0.15, "no group catalog",
                rotation=90, fontsize=5.8, color="0.4", ha="center", va="top",
            )

    cbar = fig.colorbar(mesh, ax=ax_m, pad=0.015, aspect=26, extend="max")
    cbar.set_label(r"high/low $\Delta_{10}$ ratio of median $f_{\rm esc}$")
    cbar.ax.axhline(1.0, color="0.25", lw=0.7)

    ax_b.axhline(1.0, color="0.6", lw=0.8, ls="--")
    ax_b.plot(-cosmic_time_gyr(mech["z"]), mech["all"], color="0.15", lw=1.7,
              marker="o", ms=3.4, label="all halos", zorder=3)
    ax_b.plot(-cosmic_time_gyr(mech["z"]), mech["bubble"], color="#7b3294", lw=1.3,
              ls="--", marker="s", ms=3.4, mfc="none", label="in-bubble only")
    ax_b.plot(-cosmic_time_gyr(mech["z"]), mech["zreion"], color="#008837", lw=1.3,
              ls=":", marker="^", ms=3.8, mfc="none", label=r"at fixed $z_{\rm reion}$")
    ax_b.set_ylabel(r"ratio at $\log_{10}M_{200}\!\approx\!9.4$")
    ax_b.legend(loc="upper left")

    tick_x = -cosmic_time_gyr(np.asarray(Z_TICKS, dtype=np.float64))
    for ax in (ax_m, ax_b):
        ax.set_xticks(tick_x)
    ax_b.set_xticklabels([f"{zt:g}" for zt in Z_TICKS])
    ax_b.set_xlabel("Redshift")
    # low z on the left, matching the convention of the other redshift figures
    ax_b.set_xlim(min(x_edges), max(x_edges))

    out = OUT_DIR / f"fig_env_ratio_map_{args.variant}.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    print("\nratio grid (rows=z, cols=logM):")
    sel = (mass_centers >= 8.0) & (mass_centers <= 11.5)
    print("  z     " + " ".join(f"{m:5.1f}" for m in mass_centers[sel]))
    for k, zz in enumerate(zs):
        cells = " ".join(
            f"{grid[k, j]:5.2f}" if np.isfinite(grid[k, j]) else "    ."
            for j in np.where(sel)[0]
        )
        print(f"{zz:6.2f}  {cells}")


if __name__ == "__main__":
    main()
