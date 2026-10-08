#!/usr/bin/env python3
"""Redshift-evolution and mechanism test for the environmental f_esc effect.

The 3xN mass-resolved layout of plot_miralda_environment_density.py shows the
effect vs MASS at fixed redshift; this figure shows it vs REDSHIFT at fixed
mass, and adds the mechanism test that the mass-resolved view cannot express.

Three things this figure establishes:

1. (top) At fixed halo mass all three overdensity tertiles trace the same
   V-shaped f_esc(z) -- a factor ~2.3 decline from z=15 to a minimum near
   z~6, then recovery.  The environmental signal is a second-order splitting
   of this shared curve, and the tertiles reach their minima at DIFFERENT
   times (high-density bottoms out at z~6.3, low-density at z~6.0), which is
   what makes the high/low ratio look jagged.

2. (middle) The ratio is unity to <0.2% at z>=8.9 and z<=5.2 and departs from
   it only in a narrow window, z~7.5-6.0.

3. (bottom + middle dashed) The instantaneous-ionization explanation FAILS.
   Halo-weighted bubble covering fractions (bottom) are far higher than the
   volume-weighted ones -- halos live in overdense gas that ionizes early, so
   by z<7 nearly every halo of every tertile is already inside a bubble.
   Conditioning the ratio on in-bubble halos only (middle, dashed) leaves it
   essentially unchanged, removing just 1-5% of the excess at the two signal
   peaks.  Bubble membership is therefore NOT what makes the tertiles differ.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_global_emissivity_overview import cosmic_time_gyr  # noqa: E402
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    VARIANT,
    ENV_COLORS,
    ENV_LABELS,
    OUT_DIR,
    bootstrap_ratio_band,
    hist_quantile_from_edges,
    setup_style,
)

SNAPS = (24, 36, 57, 74, 80, 92, 97, 111, 116, 121, 126)
# Halo-level bubble membership needs halo positions from the FoF tab.  snap 80
# (z=6.99, the first ratio peak) is absent because its FoF tab lived in the
# vanished 500cMpc_new_subfind_above_z_4p75 tree -- a real gap in the
# mechanism test, annotated in the middle panel.
MEMBERSHIP_SNAPS = (57, 74, 92, 97, 111)
GAP_Z = 6.991  # snap 80's redshift; inserted as NaN so lines break, not bridge
TARGET_LOGM = 9.38  # 0.25-dex bin with the largest counts (1-2.5M halos/tertile)
MIN_COUNT = 50
Z_TICKS = (4.5, 5, 6, 7, 8, 10, 12, 15)
RATIO_COLOR = "#7b3294"


def _mass_index(mass_centers: np.ndarray) -> int:
    return int(np.argmin(np.abs(mass_centers - TARGET_LOGM)))


def load_tertile_series() -> dict[str, np.ndarray]:
    z, fesc, ratio, lo, hi = [], [], [], [], []
    for snap in SNAPS:
        path = CACHE_DIR / f"miralda_env_density_snap{snap:03d}_r10_grid256_{VARIANT}.npz"
        with np.load(path, allow_pickle=False) as d:
            mc = np.asarray(d["mass_centers"], dtype=np.float64)
            i = _mass_index(mc)
            mf = np.asarray(d["median_fesc"], dtype=np.float64)
            count = np.asarray(d["count"], dtype=np.float64)
            if count[0, i] < MIN_COUNT or count[2, i] < MIN_COUNT:
                continue
            z.append(float(np.asarray(d["z"])))
            fesc.append(mf[:, i])
            ratio.append(mf[2, i] / mf[0, i])
            b_lo, b_hi = bootstrap_ratio_band(
                np.asarray(d["fesc_hist"], dtype=np.float64),
                np.asarray(d["fesc_edges"], dtype=np.float64),
                count, min_count=MIN_COUNT,
            )
            lo.append(b_lo[i])
            hi.append(b_hi[i])
    order = np.argsort(z)[::-1]
    return {
        "z": np.asarray(z)[order],
        "fesc": np.asarray(fesc)[order],
        "ratio": np.asarray(ratio)[order],
        "band_lo": np.asarray(lo)[order],
        "band_hi": np.asarray(hi)[order],
    }


def load_membership_series() -> dict[str, np.ndarray]:
    """Halo-weighted covering fractions and the in-bubble-only ratio."""
    z, cover, ratio_in = [], [], []
    for snap in MEMBERSHIP_SNAPS:
        path = CACHE_DIR / f"env_bubble_membership_snap{snap:03d}_r10_grid256_{VARIANT}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as d:
            me = np.asarray(d["mass_edges"], dtype=np.float64)
            fe = np.asarray(d["fesc_edges"], dtype=np.float64)
            mc = 0.5 * (me[:-1] + me[1:])
            i = _mass_index(mc)
            h_in = np.asarray(d["fesc_hist_in"], dtype=np.float64)
            h_out = np.asarray(d["fesc_hist_out"], dtype=np.float64)
            n_in = h_in[:, i].sum(axis=-1)
            n_out = h_out[:, i].sum(axis=-1)
            q_in = np.asarray([
                hist_quantile_from_edges(fe, h_in[e, i][None, :], 0.5, MIN_COUNT)[0]
                for e in range(3)
            ])
            z.append(float(np.asarray(d["z"])))
            cover.append(n_in / np.where(n_in + n_out > 0, n_in + n_out, np.nan))
            ratio_in.append(q_in[2] / q_in[0])
    # Break the lines across the missing snap 80 rather than interpolating
    # over it -- a solid segment spanning z=6.99 would imply data we lack.
    z.append(GAP_Z)
    cover.append(np.full(3, np.nan))
    ratio_in.append(np.nan)
    order = np.argsort(z)[::-1]
    return {
        "z": np.asarray(z)[order],
        "cover": np.asarray(cover)[order],
        "ratio_in": np.asarray(ratio_in)[order],
    }


def load_zreion_series() -> dict[str, np.ndarray] | None:
    """High/low ratio at FIXED reionization redshift, if the caches exist yet.

    Reweights every tertile onto the LOW tertile's z_reion distribution, so
    the comparison holds constant when each halo's patch was reionized.
    """
    z, ratio_fixed = [], []
    for snap in MEMBERSHIP_SNAPS:
        path = CACHE_DIR / f"env_zreion_snap{snap:03d}_r10_grid256_{VARIANT}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as d:
            me = np.asarray(d["mass_edges"], dtype=np.float64)
            fe = np.asarray(d["fesc_edges"], dtype=np.float64)
            mc = 0.5 * (me[:-1] + me[1:])
            i = _mass_index(mc)
            hist = np.asarray(d["hist"], dtype=np.float64)[:, i]  # (env, zr, fesc)
            w_ref = hist[0].sum(axis=-1)  # low tertile z_reion distribution
            if w_ref.sum() <= 0:
                continue
            med = []
            for e in range(3):
                n_zr = hist[e].sum(axis=-1)
                # reweight this tertile's z_reion bins to match the low tertile
                scale = np.divide(w_ref, n_zr, out=np.zeros_like(w_ref), where=n_zr > 0)
                stacked = (hist[e] * scale[:, None]).sum(axis=0)
                med.append(hist_quantile_from_edges(fe, stacked[None, :], 0.5, MIN_COUNT)[0])
            z.append(float(np.asarray(d["z"])))
            ratio_fixed.append(med[2] / med[0])
    if not z:
        return None
    z.append(GAP_Z)  # same snap-80 gap as the membership series
    ratio_fixed.append(np.nan)
    order = np.argsort(z)[::-1]
    return {"z": np.asarray(z)[order], "ratio_fixed": np.asarray(ratio_fixed)[order]}


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tert = load_tertile_series()
    mem = load_membership_series()
    zre = load_zreion_series()

    x = -cosmic_time_gyr(tert["z"])
    x_mem = -cosmic_time_gyr(mem["z"]) if mem["z"].size else np.empty(0)

    fig, (ax_f, ax_r, ax_c) = plt.subplots(
        3, 1, figsize=(4.5, 6.8), sharex=True,
        gridspec_kw={"height_ratios": (1.0, 0.72, 0.78), "hspace": 0.0},
    )

    # --- top: the shared V, split by environment -------------------------
    for e, (color, label) in enumerate(zip(ENV_COLORS, ENV_LABELS)):
        ax_f.plot(x, tert["fesc"][:, e], color=color, lw=1.7, marker="o", ms=3.0, label=label)
    ax_f.set_ylabel(rf"median $f_{{\rm esc}}$  ($\log_{{10}}M_{{200}}\!\approx\!{TARGET_LOGM:.1f}$)")
    ax_f.legend(loc="upper right")

    # --- middle: the ratio, and what fails to explain it -----------------
    ax_r.axhline(1.0, color="0.6", lw=0.8, ls="--")
    ax_r.fill_between(x, tert["band_lo"], tert["band_hi"], color="0.15", alpha=0.18, lw=0.0)
    ax_r.plot(x, tert["ratio"], color="0.15", lw=1.7, marker="o", ms=3.0, label="all halos")
    if x_mem.size:
        ax_r.plot(
            x_mem, mem["ratio_in"], color=RATIO_COLOR, lw=1.4, ls="--",
            marker="s", ms=3.2, mfc="none", label="in-bubble halos only",
        )
    if zre is not None:
        ax_r.plot(
            -cosmic_time_gyr(zre["z"]), zre["ratio_fixed"], color="#008837", lw=1.4, ls=":",
            marker="^", ms=3.6, mfc="none", label=r"at fixed $z_{\rm reion}$",
        )
    ax_r.set_ylabel(r"high/low $\Delta_{10}$ ratio")
    ax_r.legend(loc="upper left")

    # --- bottom: halo-weighted covering fraction -------------------------
    if x_mem.size:
        for e, color in enumerate(ENV_COLORS):
            ax_c.plot(x_mem, mem["cover"][:, e], color=color, lw=1.7, marker="o", ms=3.0)
    ax_c.axhline(1.0, color="0.75", lw=0.7, ls=":")
    ax_c.set_ylabel("halo-weighted\nbubble covering fraction")
    ax_c.set_ylim(0.35, 1.06)

    # snap 80 (z=6.99) has no halo-level data: FoF tab lost with the V2 tree
    x80 = -cosmic_time_gyr(6.991)
    for ax in (ax_r, ax_c):
        ax.axvline(x80, color="0.55", lw=0.7, ls=(0, (1.5, 1.5)), alpha=0.8)
    ax_c.text(
        x80, 0.40, " no halo-level\n data (lost FoF)", fontsize=6.0, color="0.4",
        ha="left", va="bottom",
    )

    tick_x = -cosmic_time_gyr(np.asarray(Z_TICKS, dtype=np.float64))
    for ax in (ax_f, ax_r, ax_c):
        ax.set_xticks(tick_x)
    ax_c.set_xticklabels([f"{zt:g}" for zt in Z_TICKS])
    ax_c.set_xlabel("Redshift")
    ax_c.set_xlim(-cosmic_time_gyr(4.35), -cosmic_time_gyr(15.5))

    out = OUT_DIR / "fig_env_fesc_timing.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    print("\nz       f_lo    f_mid   f_hi    ratio_all  ratio_inbub  ratio_fixed_zreion")
    mem_lookup = {round(zz, 3): r for zz, r in zip(mem["z"], mem["ratio_in"])}
    zre_lookup = {} if zre is None else {round(zz, 3): r for zz, r in zip(zre["z"], zre["ratio_fixed"])}
    for k in range(tert["z"].size):
        zz = round(float(tert["z"][k]), 3)
        a = mem_lookup.get(zz)
        b = zre_lookup.get(zz)
        print(
            f"{tert['z'][k]:6.3f} {tert['fesc'][k,0]:.4f}  {tert['fesc'][k,1]:.4f}  "
            f"{tert['fesc'][k,2]:.4f}  {tert['ratio'][k]:9.4f}  "
            f"{('%.4f' % a) if a is not None else '     -   '}     "
            f"{('%.4f' % b) if b is not None else '   -   '}"
        )


if __name__ == "__main__":
    main()
