#!/usr/bin/env python3
"""
Diagnostic plots for high-mass f_esc behavior:
1. Median vs Ndot-weighted f_esc vs M_star (dustfree)
2. f_esc distribution in specific M_star bins (dustfree)
3. Photon budget binned by M_star (not M_200) for dustfree
"""

import os
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

SIMPATH = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
DUSTFREE_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dustfree.hdf5")
DTM_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dtm.hdf5")
SNAP = 121
H = 0.6766
REDSHIFT = 4.753
OUTDIR = "/home/yuanbian/project/LyC/figures/yeh2023"

plt.rcParams.update({
    "figure.figsize": (7, 5.5),
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 150,
})


def load_catalog(path):
    print(f"Loading {path}...")
    cat = {}
    with h5py.File(path, "r") as f:
        for key in ["gid", "f_esc", "f_abs", "f_HI", "f_HeI", "L_int", "Ndot_int"]:
            if key in f:
                cat[key] = f[key][:]
    print(f"  {len(cat['gid']):,} halos")
    return cat


def load_halo_properties(gids):
    gc_path = os.path.join(SIMPATH, f"fof_subhalo_tab_{SNAP:03d}.hdf5")
    print(f"Loading group catalog...")
    with h5py.File(gc_path, "r") as f:
        grp = f["Group"]
        n_read = min(int(gids.max()) + 1, grp["Group_M_Crit200"].shape[0])
        M200_raw = grp["Group_M_Crit200"][:n_read]
        Mstar_raw = grp["GroupMassType"][:n_read, 4]
    conv = 1e10 / H
    M200 = M200_raw[gids].astype(np.float64) * conv
    Mstar = Mstar_raw[gids].astype(np.float64) * conv
    return M200, Mstar


# ── Plot 1: Median vs Ndot-weighted f_esc vs M_star ──────────────────────
def plot_median_vs_weighted(cat, Mstar, label, outdir):
    valid = (Mstar > 0) & (cat["Ndot_int"] > 0) & np.isfinite(cat["f_esc"])
    logMs = np.log10(Mstar[valid])
    fesc = cat["f_esc"][valid]
    Ndot = cat["Ndot_int"][valid]

    bins = np.arange(5.5, 12, 0.3)
    bc = 0.5 * (bins[:-1] + bins[1:])
    idx = np.digitize(logMs, bins) - 1

    medians = np.full(len(bc), np.nan)
    wmeans = np.full(len(bc), np.nan)
    p16 = np.full(len(bc), np.nan)
    p84 = np.full(len(bc), np.nan)
    counts = np.zeros(len(bc), dtype=int)

    for i in range(len(bc)):
        sel = idx == i
        n = sel.sum()
        counts[i] = n
        if n < 5:
            continue
        ysel = fesc[sel]
        medians[i] = np.median(ysel)
        p16[i] = np.percentile(ysel, 16)
        p84[i] = np.percentile(ysel, 84)
        w = Ndot[sel]
        if w.sum() > 0:
            wmeans[i] = np.average(ysel, weights=w)

    good = counts >= 10

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})

    ax.fill_between(bc[good], p16[good], p84[good], alpha=0.15, color="C0")
    ax.plot(bc[good], medians[good], "s-", color="C0", ms=5, lw=1.5, label="Median (16-84%)")
    ax.plot(bc[good], wmeans[good], "o-", color="C3", ms=5, lw=1.5,
            label=r"$\langle f_{\rm esc}\rangle_{\dot{N}}$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left")
    ax.set_title(f"Median vs Ndot-weighted $f_{{\\rm esc}}$ vs $M_\\star$  [{label}]")
    ax.grid(alpha=0.2)

    # Ratio panel
    ratio = wmeans / medians
    axr.plot(bc[good], ratio[good], "o-", color="k", ms=4, lw=1.5)
    axr.axhline(1.0, color="gray", ls="--", lw=1)
    axr.set_xlabel(r"$\log_{10}(M_\star \;/\; M_\odot)$")
    axr.set_ylabel(r"Weighted / Median")
    axr.set_xlim(5.5, 12)
    axr.set_ylim(0.3, 2.0)
    axr.grid(alpha=0.2)

    # Add halo counts on top
    ax2 = ax.twinx()
    ax2.bar(bc[good], counts[good], width=0.25, alpha=0.1, color="gray")
    ax2.set_ylabel("N halos (gray bars)", color="gray", fontsize=10)
    ax2.set_yscale("log")
    ax2.tick_params(axis="y", labelcolor="gray", labelsize=9)

    out = os.path.join(outdir, f"diag1_median_vs_weighted_Mstar_{label}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Plot 2: f_esc distribution in M_star bins ────────────────────────────
def plot_fesc_histograms_by_Mstar(cat, Mstar, label, outdir):
    valid = (Mstar > 0) & np.isfinite(cat["f_esc"])
    logMs = np.log10(Mstar[valid])
    fesc = cat["f_esc"][valid]
    Ndot = cat["Ndot_int"][valid]

    mass_ranges = [
        (8.0, 9.0, r"$10^{8} < M_\star < 10^{9}$"),
        (9.0, 10.0, r"$10^{9} < M_\star < 10^{10}$"),
        (10.0, 11.0, r"$10^{10} < M_\star < 10^{11}$"),
        (11.0, 12.0, r"$10^{11} < M_\star < 10^{12}$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for ax, (lo, hi, title) in zip(axes, mass_ranges):
        sel = (logMs >= lo) & (logMs < hi)
        n = sel.sum()
        if n < 10:
            ax.set_title(f"{title}  N={n}")
            continue

        f = fesc[sel]
        N = Ndot[sel]

        ax.hist(f, bins=50, range=(0, 1), color="steelblue",
                edgecolor="none", alpha=0.7, density=True, label="Unweighted")

        # Ndot-weighted histogram
        ax.hist(f, bins=50, range=(0, 1), weights=N / N.sum(),
                color="C3", edgecolor="none", alpha=0.5,
                label=r"$\dot{N}$-weighted")

        med = np.median(f)
        wmean = np.average(f, weights=N) if N.sum() > 0 else np.nan
        ax.axvline(med, color="C0", ls="--", lw=2, label=f"Median={med:.2f}")
        ax.axvline(wmean, color="C3", ls="--", lw=2, label=f"Weighted={wmean:.2f}")

        ax.set_title(f"{title}  (N={n:,})")
        ax.set_xlabel(r"$f_{\rm esc}$")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9, loc="upper left")

    fig.suptitle(f"$f_{{\\rm esc}}$ distribution by $M_\\star$ bin  [{label}]", fontsize=14, y=1.01)
    fig.tight_layout()
    out = os.path.join(outdir, f"diag2_fesc_hist_by_Mstar_{label}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Plot 3: Photon budget by M_star (not M_200) ─────────────────────────
def plot_photon_budget_Mstar(cat, Mstar, label, outdir):
    valid = (Mstar > 0) & np.isfinite(cat["f_esc"]) & (cat["Ndot_int"] > 0)
    logMs = np.log10(Mstar[valid])
    Ndot = cat["Ndot_int"][valid]
    fesc = cat["f_esc"][valid]
    fabs = cat["f_abs"][valid]
    fHI = cat["f_HI"][valid]
    fHeI = cat["f_HeI"][valid]
    fHeII = np.clip(1.0 - fesc - fabs - fHI - fHeI, 0, 1)

    mass_bins = np.arange(5.5, 12, 0.5)
    bc = 0.5 * (mass_bins[:-1] + mass_bins[1:])
    idx = np.digitize(logMs, mass_bins) - 1

    n_bins = len(bc)
    budget = np.zeros((n_bins, 5))
    counts = np.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        sel = idx == i
        counts[i] = sel.sum()
        if counts[i] < 5:
            continue
        w = Ndot[sel]
        if w.sum() <= 0:
            continue
        budget[i, 0] = np.average(fesc[sel], weights=w)
        budget[i, 1] = np.average(fabs[sel], weights=w)
        budget[i, 2] = np.average(fHI[sel], weights=w)
        budget[i, 3] = np.average(fHeI[sel], weights=w)
        budget[i, 4] = np.average(fHeII[sel], weights=w)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    width = 0.4
    labels_bar = [r"$f_{\rm esc}$", r"$f_{\rm abs,dust}$",
                  r"$f_{\rm HI}$", r"$f_{\rm HeI}$", r"$f_{\rm HeII}$"]
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#9b59b6", "#f39c12"]

    good = counts >= 5
    bottom = np.zeros(n_bins)
    for j in range(5):
        ax.bar(bc[good], budget[good, j], width=width, bottom=bottom[good],
               color=colors[j], edgecolor="white", lw=0.5, label=labels_bar[j])
        bottom += budget[:, j]

    ax.set_xlabel(r"$\log_{10}(M_\star \;/\; M_\odot)$")
    ax.set_ylabel(r"$\dot{N}$-weighted fraction")
    ax.set_title(f"Photon Budget by $M_\\star$ — [{label}]")
    ax.set_xlim(5.0, 12.0)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", ncol=2, fontsize=10)

    # Add counts
    for i in range(n_bins):
        if good[i]:
            ax.text(bc[i], 1.02, f"{counts[i]:,}", ha="center", va="bottom",
                    fontsize=7, color="gray", rotation=45)

    out = os.path.join(outdir, f"diag3_photon_budget_Mstar_{label}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    # Load dustfree
    cat_df = load_catalog(DUSTFREE_CATALOG)
    M200_df, Mstar_df = load_halo_properties(cat_df["gid"])

    print("\n--- Dustfree diagnostics ---")
    plot_median_vs_weighted(cat_df, Mstar_df, "dustfree", OUTDIR)
    plot_fesc_histograms_by_Mstar(cat_df, Mstar_df, "dustfree", OUTDIR)
    plot_photon_budget_Mstar(cat_df, Mstar_df, "dustfree", OUTDIR)

    # Load DTM for comparison
    cat_dtm = load_catalog(DTM_CATALOG)
    M200_dtm, Mstar_dtm = load_halo_properties(cat_dtm["gid"])

    print("\n--- DTM diagnostics ---")
    plot_median_vs_weighted(cat_dtm, Mstar_dtm, "DTM", OUTDIR)
    plot_fesc_histograms_by_Mstar(cat_dtm, Mstar_dtm, "DTM", OUTDIR)
    plot_photon_budget_Mstar(cat_dtm, Mstar_dtm, "DTM", OUTDIR)

    print(f"\nAll diagnostic plots saved to {OUTDIR}/")


if __name__ == "__main__":
    main()
