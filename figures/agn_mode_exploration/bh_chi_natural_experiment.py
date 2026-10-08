#!/usr/bin/env python3
"""Two exploratory checks on the AGN-mode / LyC-escape association of fig21c.

Check A ("natural experiment"): TNG's kinetic<->quasar switch is not a fixed
lambda_Edd threshold, it is lambda_Edd = chi(M_BH), with
chi = min(0.002*(M_BH/1e8 Msun)^2, 0.1) (coefficient confirmed against the
MTNG arepo param.txt at /nfs/mvogelsblab002/Lab/MTNG/code/param.txt --
QuasarThreshold = 0.002 -- Lumina's own value is assumed identical pending
confirmation from the flagship paper's methods). At FIXED lambda_Edd, chi
increasing with M_BH means small-M_BH halos are predicted quasar-mode and
large-M_BH halos are predicted kinetic-mode. If f_esc still separates by
predicted mode after lambda is held fixed, "burst strength" (which lambda
approximately tracks) cannot be the explanation -- only black-hole mass
(hence the model's internal state variable) can.

Check B (mechanism): using the chi-based mode (not the paper's fixed
lambda=0.01 line), compare f_HI (opacity) and M_gas (mass) between the two
modes in the same halo-mass bins as fig21c/fig21f. If f_HI drops in quasar
mode while M_gas does not, the mechanism is ionization-state, not mechanical
gas removal.
"""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable

ROOT = Path("/home/yuanbian/project/LyC")
sys.path.insert(0, str(ROOT / "code" / "analysis"))
sys.path.insert(0, str(ROOT / "code" / "pipeline"))
from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm  # noqa: E402
from config import get_simpath  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
OUT_DIR = Path("/tmp/claude-214322/-orcd-home-002-yuanbian/99526132-fd9a-4694-a19a-9d23c68da4d0/scratchpad")
CACHE = OUT_DIR / "bh_chi_cache.npz"

SNAPS = (57, 74, 92, 97, 111, 116, 121)
LOGM_MIN = 9.5
MDOT_UNIT_MSUN_PER_YR = 1.0e10 / 0.978e9
EDD_COEFF_MSUN_PER_YR = 2.2e-8  # eps_r = 0.1, same convention as fig21c/fig21f
CHI_COEFF = 0.002              # TNG QuasarThreshold, confirmed in MTNG param.txt
CHI_CAP = 0.1
MIN_PER_SIDE = 25

REF_MASS = (10.75, 11.25)  # same reference band as the paper's left panel
MASS_GRID_BANDS = (
    (9.50, 10.50, r"$M_{\rm halo} < 10^{10.5}\,{\rm M}_\odot$"),
    (10.50, 11.50, r"$M_{\rm halo} = 10^{10.5}$--$10^{11.5}\,{\rm M}_\odot$"),
    (11.50, 13.50, r"$M_{\rm halo} \geq 10^{11.5}\,{\rm M}_\odot$"),
)


def group_table_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def chi_of_mbh(mbh_msun: np.ndarray) -> np.ndarray:
    return np.minimum(CHI_COEFF * (mbh_msun / 1.0e8) ** 2, CHI_CAP)


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        with np.load(CACHE) as d:
            return dict(d)
    payload: dict[str, np.ndarray] = {}
    for snap in SNAPS:
        cat = CATALOG_DIR / f"ion_{snap:03d}_dustfree.hdf5"
        with h5py.File(cat, "r") as f:
            z = float(f.attrs["Redshift"])
            h = float(f.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            gid = np.asarray(f["gid"][:], dtype=np.int64)
            m200 = np.asarray(f["M_200"][:], dtype=np.float64) * mass_unit
            fesc = np.clip(np.asarray(f["f_esc"][:], dtype=np.float64), 0.0, 1.0)
            fhi = np.clip(np.asarray(f["f_HI"][:], dtype=np.float64), 0.0, 1.0)
            mgas = np.asarray(f["M_gas"][:], dtype=np.float64) * mass_unit
        sel = m200 >= 10.0 ** LOGM_MIN
        gid, m200, fesc, fhi, mgas = gid[sel], m200[sel], fesc[sel], fhi[sel], mgas[sel]

        with h5py.File(group_table_path(snap), "r") as g:
            bh_mdot = np.asarray(g["Group/GroupBHMdot"][: int(gid.max()) + 1], dtype=np.float64)
            bh_mass = np.asarray(g["Group/GroupBHMass"][: int(gid.max()) + 1], dtype=np.float64)
        mdot = bh_mdot[gid] * MDOT_UNIT_MSUN_PER_YR
        mbh = bh_mass[gid] * mass_unit

        print(f"[snap{snap:03d}] z={z:.3f}: {gid.size} halos, "
              f"{np.count_nonzero(mbh > 0)} with a black hole", flush=True)

        payload[f"snap{snap:03d}_z"] = np.asarray(z)
        payload[f"snap{snap:03d}_logm"] = np.log10(m200).astype(np.float32)
        payload[f"snap{snap:03d}_fesc"] = fesc.astype(np.float32)
        payload[f"snap{snap:03d}_fhi"] = fhi.astype(np.float32)
        payload[f"snap{snap:03d}_mgas"] = mgas.astype(np.float32)
        payload[f"snap{snap:03d}_mdot"] = mdot.astype(np.float32)
        payload[f"snap{snap:03d}_mbh"] = mbh.astype(np.float32)
    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def lam_of(payload, snap):
    md = payload[f"snap{snap:03d}_mdot"].astype(np.float64)
    mb = payload[f"snap{snap:03d}_mbh"].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = md / (EDD_COEFF_MSUN_PER_YR * mb)
    live = np.isfinite(lam) & (lam > 0) & (mb > 0)
    return lam, mb, live


# ---------------------------------------------------------------------------
# Check A: fixed-lambda, split by M_BH tercile (empirical, chi-formula-free)
# ---------------------------------------------------------------------------
#
# 2026-08-14 finding: the literal TNG chi(M_BH) = min(0.002*(M_BH/1e8)^2, 0.1)
# is DEGENERATE for Lumina's actual black holes in the AGN-relevant mass
# range. In the REF_MASS band their M_BH sits at 1.2-1.5e6 Msun at every
# redshift here -- essentially the seed mass (SeedBlackHoleMass = 8e-5 code
# units = 1.18e6 Msun, confirmed in the MTNG arepo param.txt) -- two orders
# of magnitude below the M_BH ~ 2.2e8 Msun the standard coefficient needs to
# produce chi = 0.01. Applying that formula here predicts quasar mode for
# >99.9% of halos at every mass and epoch tested (9.5-13.5 dex), which
# directly contradicts the substantial kinetic-mode population fig21c/fig21f
# actually show under the paper's fixed lambda=0.01 cut. So either Lumina's
# chi(M_BH) normalization is very different from stock TNG, or the fixed
# lambda=0.01 is doing the real work and isn't literally chi(M_BH) at these
# masses -- unverified either way. The chi-predicted-mode design is therefore
# dropped; this test instead asks a formula-agnostic question: at FIXED
# lambda, does f_esc still depend on M_BH itself (empirical top/bottom
# tercile within each lambda bin), or is lambda alone sufficient?

LAMBDA_BINS = np.logspace(-2.7, -0.3, 9)


def plot_natural_experiment(payload: dict[str, np.ndarray]) -> None:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.1),
                                      gridspec_kw={"wspace": 0.28})

    lam_c = np.sqrt(LAMBDA_BINS[1:] * LAMBDA_BINS[:-1])
    any_line = False
    for snap in SNAPS:
        z = float(payload[f"snap{snap:03d}_z"])
        lm = payload[f"snap{snap:03d}_logm"].astype(np.float64)
        fe = payload[f"snap{snap:03d}_fesc"].astype(np.float64)
        lam, mb, live = lam_of(payload, snap)
        base = (lm >= REF_MASS[0]) & (lm < REF_MASS[1]) & live
        if np.count_nonzero(base) < 200:
            continue
        color = cmap(norm(z))

        lo_med = np.full(lam_c.size, np.nan)  # bottom tercile of M_BH within this lambda bin
        hi_med = np.full(lam_c.size, np.nan)  # top tercile of M_BH within this lambda bin
        n_lo = np.zeros(lam_c.size)
        n_hi = np.zeros(lam_c.size)
        for i, (a_, b_) in enumerate(zip(LAMBDA_BINS[:-1], LAMBDA_BINS[1:])):
            in_bin = base & (lam >= a_) & (lam < b_)
            if np.count_nonzero(in_bin) < 3 * MIN_PER_SIDE:
                continue
            q33, q67 = np.percentile(mb[in_bin], [33.3, 66.7])
            lo = in_bin & (mb <= q33)
            hi = in_bin & (mb >= q67)
            if np.count_nonzero(lo) >= MIN_PER_SIDE and np.count_nonzero(hi) >= MIN_PER_SIDE:
                lo_med[i] = np.median(fe[lo])
                hi_med[i] = np.median(fe[hi])
                n_lo[i], n_hi[i] = np.count_nonzero(lo), np.count_nonzero(hi)

        ok = np.isfinite(lo_med) & np.isfinite(hi_med)
        if np.count_nonzero(ok) >= 2:
            any_line = True
            ax_a.plot(lam_c[ok], lo_med[ok], "-", lw=1.6, color=color)
            ax_a.plot(lam_c[ok], hi_med[ok], "--", lw=1.6, color=color)
            ax_a.scatter(lam_c[ok], lo_med[ok], s=np.clip(2.2 * np.sqrt(n_lo[ok]), 6, 40),
                         color=color, lw=0, zorder=3, marker="o")
            ax_a.scatter(lam_c[ok], hi_med[ok], s=np.clip(2.2 * np.sqrt(n_hi[ok]), 6, 40),
                         color=color, lw=0, zorder=3, marker="s")
            ax_b.plot(lam_c[ok], (hi_med - lo_med)[ok], "-o", lw=1.6, ms=3.4, color=color)

    ax_a.set_xscale("log")
    ax_a.set_xlabel(r"$\lambda_{\rm Edd}$ (fixed within each point pair)")
    ax_a.set_ylabel(r"median $f_{\rm esc}$ (resolved)")
    ax_a.set_title(rf"$10^{{{REF_MASS[0]:.2f}}}$--$10^{{{REF_MASS[1]:.2f}}}\,M_\odot$, "
                    "split by $M_{\\rm BH}$ tercile at fixed $\\lambda$", fontsize=8.4)
    handles = [
        plt.Line2D([], [], color="0.25", lw=1.6, ls="--", marker="s", ms=4,
                    label=r"top tercile $M_{\rm BH}$"),
        plt.Line2D([], [], color="0.25", lw=1.6, ls="-", marker="o", ms=4,
                    label=r"bottom tercile $M_{\rm BH}$"),
    ]
    ax_a.legend(handles=handles, loc="upper left", fontsize=6.6, frameon=False,
                handlelength=2.0, borderpad=0.3)
    ax_a.tick_params(which="both", direction="in", top=True, right=True)

    ax_b.axhline(0.0, color="0.5", lw=0.8)
    ax_b.set_xscale("log")
    ax_b.set_xlabel(r"$\lambda_{\rm Edd}$")
    ax_b.set_ylabel(r"$\Delta f_{\rm esc}$ (top $-$ bottom $M_{\rm BH}$ tercile)")
    ax_b.set_title("residual $M_{\\rm BH}$ dependence at fixed burst strength", fontsize=8.0)
    ax_b.tick_params(which="both", direction="in", top=True, right=True)

    if not any_line:
        fig.text(0.5, 0.5, "insufficient counts", ha="center", va="center")

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.82)
    pos = ax_b.get_position()
    cax = fig.add_axes([pos.x0, pos.y1 + 0.02, pos.width, 0.025])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS); cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top"); cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)

    out = OUT_DIR / "check_A_natural_experiment.png"
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)


# ---------------------------------------------------------------------------
# Check B: f_HI and M_gas by mode, across mass bins.
#
# Mode is assigned via the paper's own fixed lambda_Edd = 0.01 cut (the only
# definition shown, in fig21c/fig21f, to actually split this population into
# two populated branches -- see the chi(M_BH) degeneracy note above check A).
# ---------------------------------------------------------------------------

TNG_MODE_LAMBDA = 0.01


def mode_diff_generic(logm, val, lam, mbh, live, ratio=False):
    cent_edges = np.linspace(9.5, 12.5, 13)
    cent = 0.5 * (cent_edges[1:] + cent_edges[:-1])
    diff = np.full(cent.size, np.nan)
    n_kin = np.zeros(cent.size)
    finite = np.isfinite(val)
    quasar = live & (lam >= TNG_MODE_LAMBDA)
    kinetic = live & (lam < TNG_MODE_LAMBDA)
    for i, (lo_e, hi_e) in enumerate(zip(cent_edges[:-1], cent_edges[1:])):
        in_bin = (logm >= lo_e) & (logm < hi_e) & finite
        hi_l = in_bin & quasar
        lo_l = in_bin & kinetic
        if np.count_nonzero(hi_l) < MIN_PER_SIDE or np.count_nonzero(lo_l) < MIN_PER_SIDE:
            continue
        if ratio:
            diff[i] = np.median(val[hi_l]) / np.median(val[lo_l])
        else:
            diff[i] = np.median(val[hi_l]) - np.median(val[lo_l])
        n_kin[i] = np.count_nonzero(lo_l)
    return cent, diff, n_kin


def plot_mechanism_check(payload: dict[str, np.ndarray]) -> None:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    fig, (ax_hi, ax_gas) = plt.subplots(1, 2, figsize=(7.2, 3.1),
                                          gridspec_kw={"wspace": 0.30})

    for snap in SNAPS:
        z = float(payload[f"snap{snap:03d}_z"])
        lm = payload[f"snap{snap:03d}_logm"].astype(np.float64)
        fhi = payload[f"snap{snap:03d}_fhi"].astype(np.float64)
        mgas = payload[f"snap{snap:03d}_mgas"].astype(np.float64)
        lam, mbh, live = lam_of(payload, snap)
        color = cmap(norm(z))

        cent, dhi, n_kin = mode_diff_generic(lm, fhi, lam, mbh, live, ratio=False)
        ok = np.isfinite(dhi)
        xx = 10.0 ** cent
        ax_hi.plot(xx[ok], dhi[ok], "-", lw=1.5, color=color)
        solid = ok & (n_kin >= 100)
        thin = ok & (n_kin < 100)
        ax_hi.plot(xx[solid], dhi[solid], "o", ms=3.2, lw=0, color=color)
        ax_hi.plot(xx[thin], dhi[thin], "o", ms=3.2, lw=0, mfc="white", mec=color, mew=0.9)

        cent, rgas, n_kin2 = mode_diff_generic(lm, mgas, lam, mbh, live, ratio=True)
        ok2 = np.isfinite(rgas)
        ax_gas.plot(xx[ok2], rgas[ok2], "-", lw=1.5, color=color)
        solid2 = ok2 & (n_kin2 >= 100)
        thin2 = ok2 & (n_kin2 < 100)
        ax_gas.plot(xx[solid2], rgas[solid2], "o", ms=3.2, lw=0, color=color)
        ax_gas.plot(xx[thin2], rgas[thin2], "o", ms=3.2, lw=0, mfc="white", mec=color, mew=0.9)

    ax_hi.axhline(0.0, color="0.5", lw=0.8)
    ax_hi.set_xscale("log")
    ax_hi.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax_hi.set_ylabel(r"$\Delta f_{\rm HI}$ (quasar $-$ kinetic mode, fixed $\lambda=0.01$)")
    ax_hi.set_title("opacity channel", fontsize=8.6)
    ax_hi.tick_params(which="both", direction="in", top=True, right=True)

    ax_gas.axhline(1.0, color="0.5", lw=0.8)
    ax_gas.set_xscale("log")
    ax_gas.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax_gas.set_ylabel(r"$M_{\rm gas}^{\rm quasar}/M_{\rm gas}^{\rm kinetic}$ (fixed $\lambda=0.01$)")
    ax_gas.set_title("gas-mass channel", fontsize=8.6)
    ax_gas.tick_params(which="both", direction="in", top=True, right=True)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.82)
    pos = ax_gas.get_position()
    cax = fig.add_axes([pos.x0, pos.y1 + 0.02, pos.width, 0.025])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS); cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top"); cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)

    out = OUT_DIR / "check_B_mechanism.png"
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.0,
        "axes.linewidth": 1.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": False,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
    })


def main() -> None:
    payload = build_cache(force=False)
    plot_natural_experiment(payload)
    plot_mechanism_check(payload)


if __name__ == "__main__":
    main()
