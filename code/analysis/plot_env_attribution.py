#!/usr/bin/env python3
"""What carries the environmental f_esc difference, and what does not.

COLT records escape at 2 R_200 -- ~0.09 cMpc for the log M ~ 9.4 halos that
carry the signal, two orders of magnitude inside the 10 cMpc top-hat that
defines the environment -- so the surrounding IGM cannot absorb these photons
directly.  Whatever the environment does, it acts on gas within the halo.

Plotting the low-to-high overdensity change in each quantity against redshift
settles which one:

The absorption-channel decomposition is deliberately NOT shown.  Because
f_esc + f_HI + f_HeI + f_HeII + f_abs = 1 identically, with f_abs = 0 in the
dust-free runs and f_HeII ~ 2e-4, the statement "the f_esc gain equals the
neutral-absorption loss" is forced by that closure and carries no information.

The informative comparison is between the two panels.  The f_esc offset (top)
spikes by a factor ~5 at z = 5.99 and is small at every other redshift, while
the halo gas MASS offset (bottom) is a featureless 4-15% throughout and is
LARGER at z = 5.23 and z = 4.50 -- redshifts where the f_esc offset has
collapsed to ~0 -- than it is at z = 5.99.  Gas content therefore cannot be
what drives the spike: at fixed halo mass the environment barely changes how
much gas a halo holds, yet at overlap it changes the opacity of that gas
enormously.  What is left is the ionization state (or spatial arrangement) of
the gas rather than its amount.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_global_emissivity_overview import cosmic_time_gyr  # noqa: E402
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import CACHE_DIR, OUT_DIR, setup_style  # noqa: E402

SNAPS = (24, 36, 57, 74, 92, 97, 111, 116, 121, 126)
TARGET_LOGM = 9.38
MIN_COUNT = 20000
Z_TICKS = (4.5, 5, 6, 7, 8, 10, 12, 15)
Z_REION_END = 5.99


def tertile_means(path: Path) -> dict[str, float] | None:
    with np.load(path, allow_pickle=False) as d:
        me = np.asarray(d["mass_edges"], float)
        de = np.asarray(d["delta_edges"], float)
        cnt = np.asarray(d["count"], float)
        mc = 0.5 * (me[:-1] + me[1:])
        dc = 0.5 * (de[:-1] + de[1:])
        i = int(np.argmin(np.abs(mc - TARGET_LOGM)))
        c = cnt[i]
        if c.sum() < MIN_COUNT:
            return None
        cum = np.cumsum(c) / c.sum()
        lo = dc <= np.interp(1 / 3, cum, dc)
        hi = dc >= np.interp(2 / 3, cum, dc)
        out = {"z": float(np.asarray(d["z"]))}
        for key in ("f_esc", "f_HI", "f_HeI", "M_gas"):
            k = f"sum_{key}"
            if k not in d.files:
                return None
            s = np.asarray(d[k], float)[i]
            out[f"{key}_lo"] = s[lo].sum() / max(c[lo].sum(), 1)
            out[f"{key}_hi"] = s[hi].sum() / max(c[hi].sum(), 1)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for snap in SNAPS:
        p = CACHE_DIR / f"env_channels_snap{snap:03d}_r10_grid256_{args.variant}.npz"
        if not p.exists():
            continue
        r = tertile_means(p)
        if r is not None:
            rows.append(r)
    if not rows:
        raise SystemExit("no channel caches -- run _env_channels.py first")
    rows.sort(key=lambda r: -r["z"])

    z = np.array([r["z"] for r in rows])
    x = -cosmic_time_gyr(z)
    d_fesc = np.array([r["f_esc_hi"] - r["f_esc_lo"] for r in rows])
    d_neut = np.array([(r["f_HI_hi"] + r["f_HeI_hi"]) - (r["f_HI_lo"] + r["f_HeI_lo"]) for r in rows])
    r_gas = np.array([r["M_gas_hi"] / r["M_gas_lo"] - 1.0 for r in rows])

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(3.4, 3.9), sharex=True,
        gridspec_kw={"height_ratios": (1.0, 0.62), "hspace": 0.0},
    )

    # Only the effect itself goes here.  The channel decomposition is NOT
    # plotted: with f_abs = 0 in the dust-free runs and f_HeII ~ 2e-4, the
    # identity f_esc + f_HI + f_HeI + f_HeII = 1 forces
    # Delta f_esc = -Delta(f_HI + f_HeI) exactly, so showing both curves
    # mirroring each other would present bookkeeping as evidence.
    ax.axhline(0.0, color="0.6", lw=0.8, ls="--")
    ax.plot(x, d_fesc, color="#d95f0e", lw=1.8, marker="o", ms=3.6)
    ax.set_ylabel(r"$\Delta f_{\rm esc}$  (high $-$ low $\Delta_{10}$)")

    ax2.axhline(0.0, color="0.6", lw=0.8, ls="--")
    ax2.plot(x, 100 * r_gas, color="#238b45", lw=1.8, marker="D", ms=3.2)
    ax2.set_ylabel(r"$M_{\rm gas}$ offset [per cent]")
    ax2.set_ylim(0, 16)

    for a in (ax, ax2):
        a.axvline(-cosmic_time_gyr(Z_REION_END), color="0.55", lw=0.8, ls=(0, (1.5, 1.5)))
        a.set_xticks(-cosmic_time_gyr(np.asarray(Z_TICKS, float)))
    ax.text(-cosmic_time_gyr(Z_REION_END), ax.get_ylim()[1], " overlap ",
            fontsize=6.2, color="0.35", ha="left", va="top")
    ax2.set_xticklabels([f"{t:g}" for t in Z_TICKS])
    ax2.set_xlabel("Redshift")
    ax2.set_xlim(min(x) - 0.02, max(x) + 0.02)

    out = OUT_DIR / f"fig_env_attribution_{args.variant}.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    print("\n   z    d_fesc    d_neutral    sum      M_gas offset")
    for k in range(z.size):
        print(f"{z[k]:6.2f}  {d_fesc[k]:+8.4f}  {d_neut[k]:+8.4f}  {d_fesc[k]+d_neut[k]:+8.4f}"
              f"   {100*r_gas[k]:+6.1f}%")


if __name__ == "__main__":
    main()
