#!/usr/bin/env python3
"""
Reproduce key figures from Yeh et al. (2023) MNRAS 520, 2757
"The THESAN project: ionizing escape fractions of reionization-era galaxies"

Using Lumina (THESAN-XL) snap=121 (z≈4.75) pipeline results.

Reads merged HDF5 catalogs (ion_121_dtm.hdf5, ion_121_dustfree.hdf5).
Generates individual + comparison figures for DTM vs dustfree.

Usage:
  python plot_yeh2023.py [--outdir FIGURES_DIR]
"""

import argparse
import os
import sys
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ── Paths ──────────────────────────────────────────────────────────────────
SIMPATH = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
DTM_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dtm.hdf5")
DUSTFREE_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dustfree.hdf5")
SNAP = 121

# ── Cosmology (Lumina / Planck-like) ───────────────────────────────────────
H = 0.6766  # HubbleParam
REDSHIFT = 4.753
F_ESC_CLOUD = 0.18

# ── Plot style ─────────────────────────────────────────────────────────────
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
    """Load pipeline results from merged HDF5 catalog."""
    print(f"Loading catalog from {path}...")
    cat = {}
    with h5py.File(path, "r") as f:
        for key in ["gid", "f_esc", "f_abs", "f_HI", "f_HeI", "L_int", "Ndot_int"]:
            if key in f:
                cat[key] = f[key][:]
    cat["f_esc_resolved"] = cat["f_esc"].copy()
    cat["f_esc"] = F_ESC_CLOUD * cat["f_esc"]
    print(f"  {len(cat['gid']):,} halos loaded")
    return cat


def effective_photon_fates(cat):
    """Return effective photon fate fractions relative to intrinsic emission.

    COLT catalog fractions are measured after photons enter the resolved gas.
    The paper figures include the unresolved birth-cloud factor, so resolved
    fates are multiplied by F_ESC_CLOUD and the remaining fraction is recorded
    as birth-cloud absorption.
    """
    fesc = cat["f_esc"]
    fabs = F_ESC_CLOUD * cat["f_abs"]
    fHI = F_ESC_CLOUD * cat["f_HI"]
    fHeI = F_ESC_CLOUD * cat["f_HeI"]
    fHeII_resolved = np.clip(
        1.0 - cat["f_esc_resolved"] - cat["f_abs"] - cat["f_HI"] - cat["f_HeI"],
        0,
        1,
    )
    fHeII = F_ESC_CLOUD * fHeII_resolved
    fcloud = np.full_like(fesc, 1.0 - F_ESC_CLOUD)
    return fesc, fcloud, fabs, fHI, fHeI, fHeII


def load_halo_properties(gids):
    """Load M_200, SFR, M_stars from group catalog, indexed by gid."""
    gc_path = os.path.join(SIMPATH, f"fof_subhalo_tab_{SNAP:03d}.hdf5")
    print(f"Loading group catalog from {gc_path}...")

    with h5py.File(gc_path, "r") as f:
        grp = f["Group"]
        max_gid = int(gids.max())
        n_read = min(max_gid + 1, grp["Group_M_Crit200"].shape[0])
        print(f"  Reading first {n_read:,} / {grp['Group_M_Crit200'].shape[0]:,} groups")

        M200_raw = grp["Group_M_Crit200"][:n_read]  # 1e10 Msun/h
        SFR_raw = grp["GroupSFR"][:n_read]  # Msun/yr
        Mstar_raw = grp["GroupMassType"][:n_read, 4]  # 1e10 Msun/h

    # Convert units: 1e10 Msun/h -> Msun
    conv = 1e10 / H
    M200 = M200_raw[gids].astype(np.float64) * conv
    SFR = SFR_raw[gids].astype(np.float64)
    Mstar = Mstar_raw[gids].astype(np.float64) * conv

    print(f"  M_200 range: [{M200.min():.2e}, {M200.max():.2e}] Msun")
    print(f"  SFR range: [{SFR.min():.2e}, {SFR.max():.2e}] Msun/yr")
    print(f"  M_star range: [{Mstar.min():.2e}, {Mstar.max():.2e}] Msun")
    return M200, SFR, Mstar


def binned_stats(x, y, bins, weights=None):
    """Compute median, 16/84 percentiles, and weighted mean in bins."""
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    medians = np.full(len(bin_centers), np.nan)
    p16 = np.full(len(bin_centers), np.nan)
    p84 = np.full(len(bin_centers), np.nan)
    wmeans = np.full(len(bin_centers), np.nan)
    counts = np.zeros(len(bin_centers), dtype=int)

    idx = np.digitize(x, bins) - 1
    for i in range(len(bin_centers)):
        sel = idx == i
        n = sel.sum()
        counts[i] = n
        if n < 5:
            continue
        ysel = y[sel]
        medians[i] = np.median(ysel)
        p16[i] = np.percentile(ysel, 16)
        p84[i] = np.percentile(ysel, 84)
        if weights is not None:
            w = weights[sel]
            wsum = w.sum()
            if wsum > 0:
                wmeans[i] = np.average(ysel, weights=w)

    return bin_centers, medians, p16, p84, wmeans, counts


# ── Figure 1: f_esc vs M_halo (Yeh Fig 8) ─────────────────────────────────
def fig_fesc_vs_Mhalo(cat, M200, outdir, label=""):
    valid = (M200 > 0) & np.isfinite(cat["f_esc"])
    logM = np.log10(M200[valid])
    fesc = cat["f_esc"][valid]

    mass_bins = np.arange(7.5, 12.5, 0.2)
    bc, med, p16, p84, _, counts = binned_stats(logM, fesc, mass_bins)
    good = counts >= 10

    fig, ax = plt.subplots()
    h = ax.hist2d(logM, fesc, bins=[100, 100],
                  range=[[7.5, 12.5], [0, 1.05]],
                  norm=LogNorm(vmin=1, vmax=1e4), cmap="Greys", rasterized=True)
    plt.colorbar(h[3], ax=ax, label="Count", pad=0.01)

    ax.fill_between(bc[good], p16[good], p84[good], alpha=0.3, color="C0")
    ax.plot(bc[good], med[good], "o-", color="C0", ms=4, lw=1.5, label="Median (16-84%)")

    ax.set_xlabel(r"$\log_{10}(M_{200} \;/\; M_\odot)$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_title(f"Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)  [{label}]")
    ax.set_xlim(7.5, 12.5)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper right")
    ax.text(0.03, 0.95, f"N = {valid.sum():,}", transform=ax.transAxes,
            va="top", fontsize=10, color="gray")

    suffix = f"_{label}" if label else ""
    out = os.path.join(outdir, f"fig1_fesc_vs_Mhalo{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 2: f_esc vs SFR (Yeh Fig 9) ────────────────────────────────────
def fig_fesc_vs_SFR(cat, SFR, outdir, label=""):
    valid = (SFR > 0) & np.isfinite(cat["f_esc"])
    logSFR = np.log10(SFR[valid])
    fesc = cat["f_esc"][valid]

    sfr_bins = np.arange(-5, 3, 0.25)
    bc, med, p16, p84, _, counts = binned_stats(logSFR, fesc, sfr_bins)
    good = counts >= 10

    fig, ax = plt.subplots()
    h = ax.hist2d(logSFR, fesc, bins=[100, 100],
                  range=[[-5, 3], [0, 1.05]],
                  norm=LogNorm(vmin=1, vmax=1e4), cmap="Greys", rasterized=True)
    plt.colorbar(h[3], ax=ax, label="Count", pad=0.01)

    ax.fill_between(bc[good], p16[good], p84[good], alpha=0.3, color="C1")
    ax.plot(bc[good], med[good], "o-", color="C1", ms=4, lw=1.5, label="Median (16-84%)")

    ax.set_xlabel(r"$\log_{10}({\rm SFR} \;/\; M_\odot\,{\rm yr}^{-1})$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_title(f"Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)  [{label}]")
    ax.set_xlim(-5, 3)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper right")

    suffix = f"_{label}" if label else ""
    out = os.path.join(outdir, f"fig2_fesc_vs_SFR{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 3: Ndot-weighted <f_esc> vs M_halo (Yeh Fig 10) ────────────────
def fig_fesc_weighted_vs_Mhalo(cat, M200, outdir, label=""):
    valid = (M200 > 0) & (cat["Ndot_int"] > 0) & np.isfinite(cat["f_esc"])
    logM = np.log10(M200[valid])
    fesc = cat["f_esc"][valid]
    Ndot = cat["Ndot_int"][valid]

    mass_bins = np.arange(7.5, 12.5, 0.3)
    bc, med, p16, p84, wmean, counts = binned_stats(logM, fesc, mass_bins, weights=Ndot)
    good = counts >= 10

    fig, ax = plt.subplots()
    ax.plot(bc[good], med[good], "s-", color="C0", ms=5, lw=1.5, label="Median")
    ax.plot(bc[good], wmean[good], "o-", color="C3", ms=5, lw=1.5,
            label=r"$\langle f_{\rm esc}\rangle_{\dot{N}}$")
    ax.fill_between(bc[good], p16[good], p84[good], alpha=0.15, color="C0")

    # Global weighted mean
    valid2 = (cat["Ndot_int"] > 0) & np.isfinite(cat["f_esc"])
    fesc_global = np.average(cat["f_esc"][valid2], weights=cat["Ndot_int"][valid2])
    ax.axhline(fesc_global, color="gray", ls="--", lw=1, alpha=0.7,
               label=rf"Global $\langle f_{{\rm esc}}\rangle = {fesc_global:.3f}$")

    ax.set_xlabel(r"$\log_{10}(M_{200} \;/\; M_\odot)$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_title(f"Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)  [{label}]")
    ax.set_xlim(7.5, 12.5)
    ax.set_ylim(0, 0.85)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

    suffix = f"_{label}" if label else ""
    out = os.path.join(outdir, f"fig3_fesc_weighted_vs_Mhalo{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 4: Photon budget by mass bin (Yeh Fig 5) ───────────────────────
def fig_photon_budget(cat, M200, outdir, label=""):
    valid = (M200 > 0) & np.isfinite(cat["f_esc"]) & (cat["Ndot_int"] > 0)
    logM = np.log10(M200[valid])
    Ndot = cat["Ndot_int"][valid]
    fesc_all, fcloud_all, fabs_all, fHI_all, fHeI_all, fHeII_all = effective_photon_fates(cat)
    fesc = fesc_all[valid]
    fcloud = fcloud_all[valid]
    fabs = fabs_all[valid]
    fHI = fHI_all[valid]
    fHeI = fHeI_all[valid]
    fHeII = fHeII_all[valid]

    mass_bins = np.arange(7.5, 12.5, 0.5)
    bc = 0.5 * (mass_bins[:-1] + mass_bins[1:])
    idx = np.digitize(logM, mass_bins) - 1

    n_bins = len(bc)
    budget = np.zeros((n_bins, 6))  # esc, birth cloud, dust, HI, HeI, HeII
    for i in range(n_bins):
        sel = idx == i
        if sel.sum() < 5:
            continue
        w = Ndot[sel]
        wsum = w.sum()
        if wsum <= 0:
            continue
        budget[i, 0] = np.average(fesc[sel], weights=w)
        budget[i, 1] = np.average(fcloud[sel], weights=w)
        budget[i, 2] = np.average(fabs[sel], weights=w)
        budget[i, 3] = np.average(fHI[sel], weights=w)
        budget[i, 4] = np.average(fHeI[sel], weights=w)
        budget[i, 5] = np.average(fHeII[sel], weights=w)

    fig, ax = plt.subplots()
    width = 0.4
    labels_bar = [r"$f_{\rm esc}$", r"$f_{\rm cloud}$", r"$f_{\rm abs,dust}$",
                  r"$f_{\rm HI}$", r"$f_{\rm HeI}$", r"$f_{\rm HeII}$"]
    colors = ["#2ecc71", "#95a5a6", "#e74c3c", "#3498db", "#9b59b6", "#f39c12"]

    bottom = np.zeros(n_bins)
    for j in range(6):
        ax.bar(bc, budget[:, j], width=width, bottom=bottom,
               color=colors[j], edgecolor="white", lw=0.5, label=labels_bar[j])
        bottom += budget[:, j]

    ax.set_xlabel(r"$\log_{10}(M_{200} \;/\; M_\odot)$")
    ax.set_ylabel(r"$\dot{N}$-weighted fraction")
    ax.set_title(f"Photon Budget — Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)  [{label}]")
    ax.set_xlim(7.0, 12.5)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", ncol=2, fontsize=10)

    suffix = f"_{label}" if label else ""
    out = os.path.join(outdir, f"fig4_photon_budget{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 5: f_esc distribution (histogram + CDF) ────────────────────────
def fig_fesc_distribution(cat, outdir, label=""):
    fesc = cat["f_esc"]
    valid = np.isfinite(fesc)
    fesc = fesc[valid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    ax1.hist(fesc, bins=200, range=(0, 1), color="steelblue",
             edgecolor="none", alpha=0.8, log=True)
    ax1.axvline(np.median(fesc), color="red", ls="--", lw=1.5,
                label=f"Median = {np.median(fesc):.4f}")
    ax1.axvline(fesc.mean(), color="orange", ls="--", lw=1.5,
                label=f"Mean = {fesc.mean():.4f}")
    ax1.set_xlabel(r"$f_{\rm esc}$")
    ax1.set_ylabel("Count")
    ax1.legend(fontsize=10)
    ax1.set_title(f"Distribution of $f_{{\\rm esc}}$  (N = {len(fesc):,})  [{label}]")

    # CDF
    sorted_f = np.sort(fesc)
    cdf = np.arange(1, len(sorted_f) + 1) / len(sorted_f)
    step = max(1, len(sorted_f) // 5000)
    ax2.plot(sorted_f[::step], cdf[::step], color="steelblue", lw=2)
    ax2.axhline(0.5, color="gray", ls=":", alpha=0.5)
    ax2.axvline(np.median(fesc), color="red", ls="--", alpha=0.5)
    ax2.set_xlabel(r"$f_{\rm esc}$")
    ax2.set_ylabel("CDF")
    ax2.set_title("Cumulative Distribution")

    fig.suptitle(f"Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)", y=1.02)
    fig.tight_layout()
    suffix = f"_{label}" if label else ""
    out = os.path.join(outdir, f"fig5_fesc_distribution{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 6: Ionizing emissivity by mass (Yeh Fig 3/5) ───────────────────
def fig_Ndot_esc_vs_Mhalo(cat, M200, outdir, label=""):
    valid = (M200 > 0) & (cat["Ndot_int"] > 0) & np.isfinite(cat["f_esc"])
    logM = np.log10(M200[valid])
    Ndot_esc = cat["Ndot_int"][valid] * cat["f_esc"][valid]

    mass_bins = np.arange(7.5, 12.5, 0.3)
    bc = 0.5 * (mass_bins[:-1] + mass_bins[1:])
    idx = np.digitize(logM, mass_bins) - 1

    total_Ndot_esc = np.zeros(len(bc))
    total_Ndot_int = np.zeros(len(bc))
    n_halos = np.zeros(len(bc), dtype=int)
    for i in range(len(bc)):
        sel = idx == i
        n_halos[i] = sel.sum()
        total_Ndot_esc[i] = Ndot_esc[sel].sum()
        total_Ndot_int[i] = cat["Ndot_int"][valid][sel].sum()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 9), sharex=True,
                                    gridspec_kw={"hspace": 0.08})

    ax1.bar(bc, total_Ndot_esc, width=0.25, color="C0", alpha=0.8, label=r"$\dot{N}_{\rm esc}$")
    ax1.bar(bc, total_Ndot_int, width=0.25, color="C7", alpha=0.3, label=r"$\dot{N}_{\rm int}$")
    ax1.set_ylabel(r"Total $\dot{N}$ [s$^{-1}$]")
    ax1.set_yscale("log")
    ax1.legend()
    ax1.set_title(f"Ionizing Emissivity by Halo Mass — Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)  [{label}]")

    cumfrac = np.cumsum(total_Ndot_esc) / total_Ndot_esc.sum()
    ax2.bar(bc, total_Ndot_esc / total_Ndot_esc.sum(), width=0.25,
            color="C0", alpha=0.8, label="Fraction per bin")
    ax2.plot(bc, cumfrac, "o-", color="C3", ms=4, lw=1.5, label="Cumulative")
    ax2.set_xlabel(r"$\log_{10}(M_{200} \;/\; M_\odot)$")
    ax2.set_ylabel(r"Fraction of total $\dot{N}_{\rm esc}$")
    ax2.set_xlim(7.3, 12.5)
    ax2.legend()
    ax2.grid(alpha=0.2)

    suffix = f"_{label}" if label else ""
    out = os.path.join(outdir, f"fig6_Ndot_esc_vs_Mhalo{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 7: f_esc vs M_star (Yeh Fig 8 variant) ─────────────────────────
def fig_fesc_vs_Mstar(cat, Mstar, outdir, label=""):
    valid = (Mstar > 0) & np.isfinite(cat["f_esc"])
    logMs = np.log10(Mstar[valid])
    fesc = cat["f_esc"][valid]

    mass_bins = np.arange(5, 12, 0.25)
    bc, med, p16, p84, _, counts = binned_stats(logMs, fesc, mass_bins)
    good = counts >= 10

    fig, ax = plt.subplots()
    h = ax.hist2d(logMs, fesc, bins=[100, 100],
                  range=[[5, 12], [0, 1.05]],
                  norm=LogNorm(vmin=1, vmax=1e4), cmap="Greys", rasterized=True)
    plt.colorbar(h[3], ax=ax, label="Count", pad=0.01)

    ax.fill_between(bc[good], p16[good], p84[good], alpha=0.3, color="C2")
    ax.plot(bc[good], med[good], "o-", color="C2", ms=4, lw=1.5, label="Median (16-84%)")

    ax.set_xlabel(r"$\log_{10}(M_\star \;/\; M_\odot)$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_title(f"Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)  [{label}]")
    ax.set_xlim(5, 12)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper right")

    suffix = f"_{label}" if label else ""
    out = os.path.join(outdir, f"fig7_fesc_vs_Mstar{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Comparison figures (DTM vs dustfree overlay) ──────────────────────────

def fig_compare_fesc_vs_Mhalo(cat_dtm, M200_dtm, cat_df, M200_df, outdir):
    """Median f_esc vs M_halo: DTM vs dustfree overlay with ratio."""
    mass_bins = np.arange(7.5, 12.5, 0.2)

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})

    for cat, M200, color, lbl in [
        (cat_dtm, M200_dtm, "C0", "DTM"),
        (cat_df, M200_df, "C3", "Dust-free"),
    ]:
        valid = (M200 > 0) & np.isfinite(cat["f_esc"])
        logM = np.log10(M200[valid])
        fesc = cat["f_esc"][valid]
        bc, med, p16, p84, _, counts = binned_stats(logM, fesc, mass_bins)
        good = counts >= 10
        ax.fill_between(bc[good], p16[good], p84[good], alpha=0.15, color=color)
        ax.plot(bc[good], med[good], "o-", color=color, ms=4, lw=1.5, label=lbl)

    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_title(f"DTM vs Dust-free — Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper right")

    # Ratio panel
    v1 = (M200_dtm > 0) & np.isfinite(cat_dtm["f_esc"])
    v2 = (M200_df > 0) & np.isfinite(cat_df["f_esc"])
    bc1, med1, _, _, _, c1 = binned_stats(np.log10(M200_dtm[v1]), cat_dtm["f_esc"][v1], mass_bins)
    bc2, med2, _, _, _, c2 = binned_stats(np.log10(M200_df[v2]), cat_df["f_esc"][v2], mass_bins)
    good_r = (c1 >= 10) & (c2 >= 10) & (med2 > 0)
    ratio = med1 / med2
    axr.plot(bc1[good_r], ratio[good_r], "o-", color="k", ms=4, lw=1.5)
    axr.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.7)
    axr.set_xlabel(r"$\log_{10}(M_{200} \;/\; M_\odot)$")
    axr.set_ylabel("DTM / Dust-free")
    axr.set_xlim(7.5, 12.5)
    axr.set_ylim(0.4, 1.15)
    axr.grid(alpha=0.2)

    out = os.path.join(outdir, "fig8_compare_fesc_vs_Mhalo.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def fig_compare_fesc_weighted(cat_dtm, M200_dtm, cat_df, M200_df, outdir):
    """Ndot-weighted <f_esc> vs M_halo: DTM vs dustfree."""
    mass_bins = np.arange(7.5, 12.5, 0.3)

    fig, ax = plt.subplots()
    for cat, M200, color, lbl in [
        (cat_dtm, M200_dtm, "C0", "DTM"),
        (cat_df, M200_df, "C3", "Dust-free"),
    ]:
        valid = (M200 > 0) & (cat["Ndot_int"] > 0) & np.isfinite(cat["f_esc"])
        logM = np.log10(M200[valid])
        fesc = cat["f_esc"][valid]
        Ndot = cat["Ndot_int"][valid]
        bc, _, _, _, wmean, counts = binned_stats(logM, fesc, mass_bins, weights=Ndot)
        good = counts >= 10
        ax.plot(bc[good], wmean[good], "o-", color=color, ms=5, lw=1.5, label=lbl)

        # Global
        v2 = (cat["Ndot_int"] > 0) & np.isfinite(cat["f_esc"])
        fg = np.average(cat["f_esc"][v2], weights=cat["Ndot_int"][v2])
        ax.axhline(fg, color=color, ls="--", lw=1, alpha=0.5,
                   label=rf"{lbl} global = {fg:.3f}")

    ax.set_xlabel(r"$\log_{10}(M_{200} \;/\; M_\odot)$")
    ax.set_ylabel(r"$\langle f_{\rm esc}\rangle_{\dot{N}}$")
    ax.set_title(f"Ndot-weighted $f_{{\\rm esc}}$ — Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)")
    ax.set_xlim(7.5, 12.5)
    ax.set_ylim(0, 0.85)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

    out = os.path.join(outdir, "fig9_compare_fesc_weighted.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def fig_compare_photon_budget(cat_dtm, M200_dtm, cat_df, M200_df, outdir):
    """Side-by-side photon budget: DTM vs dustfree."""
    mass_bins = np.arange(7.5, 12.5, 0.5)
    bc = 0.5 * (mass_bins[:-1] + mass_bins[1:])
    n_bins = len(bc)
    labels_bar = [r"$f_{\rm esc}$", r"$f_{\rm cloud}$", r"$f_{\rm abs,dust}$",
                  r"$f_{\rm HI}$", r"$f_{\rm HeI}$", r"$f_{\rm HeII}$"]
    colors = ["#2ecc71", "#95a5a6", "#e74c3c", "#3498db", "#9b59b6", "#f39c12"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    for ax, cat, M200, title_lbl in [
        (ax1, cat_dtm, M200_dtm, "DTM"),
        (ax2, cat_df, M200_df, "Dust-free"),
    ]:
        valid = (M200 > 0) & np.isfinite(cat["f_esc"]) & (cat["Ndot_int"] > 0)
        logM = np.log10(M200[valid])
        Ndot = cat["Ndot_int"][valid]
        fesc_all, fcloud_all, fabs_all, fHI_all, fHeI_all, fHeII_all = effective_photon_fates(cat)
        fesc = fesc_all[valid]
        fcloud = fcloud_all[valid]
        fabs = fabs_all[valid]
        fHI = fHI_all[valid]
        fHeI = fHeI_all[valid]
        fHeII = fHeII_all[valid]

        idx = np.digitize(logM, mass_bins) - 1
        budget = np.zeros((n_bins, 6))
        for i in range(n_bins):
            sel = idx == i
            if sel.sum() < 5:
                continue
            w = Ndot[sel]
            if w.sum() <= 0:
                continue
            budget[i, 0] = np.average(fesc[sel], weights=w)
            budget[i, 1] = np.average(fcloud[sel], weights=w)
            budget[i, 2] = np.average(fabs[sel], weights=w)
            budget[i, 3] = np.average(fHI[sel], weights=w)
            budget[i, 4] = np.average(fHeI[sel], weights=w)
            budget[i, 5] = np.average(fHeII[sel], weights=w)

        bottom = np.zeros(n_bins)
        for j in range(6):
            ax.bar(bc, budget[:, j], width=0.4, bottom=bottom,
                   color=colors[j], edgecolor="white", lw=0.5,
                   label=labels_bar[j] if ax is ax1 else "")
            bottom += budget[:, j]

        ax.set_xlabel(r"$\log_{10}(M_{200} \;/\; M_\odot)$")
        ax.set_title(title_lbl)
        ax.set_xlim(7.0, 12.5)
        ax.set_ylim(0, 1.05)

    ax1.set_ylabel(r"$\dot{N}$-weighted fraction")
    ax1.legend(loc="upper left", ncol=2, fontsize=10)
    fig.suptitle(f"Photon Budget — Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)", fontsize=14)
    fig.tight_layout()

    out = os.path.join(outdir, "fig10_compare_photon_budget.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def fig_compare_fesc_distribution(cat_dtm, cat_df, outdir):
    """Overlaid f_esc histograms."""
    fig, ax = plt.subplots()
    for cat, color, lbl in [
        (cat_dtm, "C0", "DTM"),
        (cat_df, "C3", "Dust-free"),
    ]:
        fesc = cat["f_esc"][np.isfinite(cat["f_esc"])]
        ax.hist(fesc, bins=200, range=(0, 1), color=color,
                edgecolor="none", alpha=0.5, log=True, label=lbl)

    ax.set_xlabel(r"$f_{\rm esc}$")
    ax.set_ylabel("Count")
    ax.set_title(f"$f_{{\\rm esc}}$ Distribution — Lumina snap={SNAP}  ($z={REDSHIFT:.2f}$)")
    ax.legend()

    out = os.path.join(outdir, "fig11_compare_fesc_distribution.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Summary ───────────────────────────────────────────────────────────────
def print_summary(cat, M200, SFR, Mstar, label=""):
    valid_N = (cat["Ndot_int"] > 0) & np.isfinite(cat["f_esc"])
    fesc = cat["f_esc"]
    fesc_Nw = np.average(fesc[valid_N], weights=cat["Ndot_int"][valid_N])

    valid_L = (cat["L_int"] > 0) & np.isfinite(fesc)
    fesc_Lw = np.average(fesc[valid_L], weights=cat["L_int"][valid_L])

    print(f"\n{'=' * 60}")
    print(f"  [{label}]  Lumina snap={SNAP}  z={REDSHIFT:.3f}  (N_halos={len(fesc):,})")
    print(f"{'=' * 60}")
    print(f"  f_esc  mean:              {fesc.mean():.4f}")
    print(f"  f_esc  median:            {np.median(fesc):.4f}")
    print(f"  f_esc  Ndot-weighted:     {fesc_Nw:.4f}")
    print(f"  f_esc  L-weighted:        {fesc_Lw:.4f}")
    print(f"  f_abs  mean:              {cat['f_abs'].mean():.4f}")
    print(f"  f_HI   mean:              {cat['f_HI'].mean():.4f}")
    print(f"  f_HeI  mean:              {cat['f_HeI'].mean():.4f}")
    _, _, _, _, _, fHeII = effective_photon_fates(cat)
    print(f"  f_HeII mean:              {fHeII.mean():.4f}")
    print(f"  Total Ndot_int:           {cat['Ndot_int'].sum():.3e} s^-1")
    Ndot_esc = (cat["Ndot_int"] * fesc)
    print(f"  Total Ndot_esc:           {Ndot_esc[valid_N].sum():.3e} s^-1")
    print(f"  M_200 range:              [{M200[M200>0].min():.2e}, {M200.max():.2e}] Msun")
    print(f"  M_star range:             [{Mstar[Mstar>0].min():.2e}, {Mstar.max():.2e}] Msun")
    print(f"  SFR > 0:                  {(SFR>0).sum():,} halos")
    print(f"{'=' * 60}")


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="/home/yuanbian/project/LyC/figures/yeh2023")
    parser.add_argument("--dtm-catalog", default=DTM_CATALOG)
    parser.add_argument("--dustfree-catalog", default=DUSTFREE_CATALOG)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Load DTM catalog
    cat_dtm = load_catalog(args.dtm_catalog)
    M200_dtm, SFR_dtm, Mstar_dtm = load_halo_properties(cat_dtm["gid"])

    # Load dustfree catalog
    cat_df = load_catalog(args.dustfree_catalog)
    M200_df, SFR_df, Mstar_df = load_halo_properties(cat_df["gid"])

    # Individual figures — DTM
    print("\n--- DTM figures ---")
    fig_fesc_distribution(cat_dtm, args.outdir, label="DTM")
    fig_fesc_vs_Mhalo(cat_dtm, M200_dtm, args.outdir, label="DTM")
    fig_fesc_vs_SFR(cat_dtm, SFR_dtm, args.outdir, label="DTM")
    fig_fesc_weighted_vs_Mhalo(cat_dtm, M200_dtm, args.outdir, label="DTM")
    fig_photon_budget(cat_dtm, M200_dtm, args.outdir, label="DTM")
    fig_Ndot_esc_vs_Mhalo(cat_dtm, M200_dtm, args.outdir, label="DTM")
    fig_fesc_vs_Mstar(cat_dtm, Mstar_dtm, args.outdir, label="DTM")

    # Individual figures — Dust-free
    print("\n--- Dust-free figures ---")
    fig_fesc_distribution(cat_df, args.outdir, label="dustfree")
    fig_fesc_vs_Mhalo(cat_df, M200_df, args.outdir, label="dustfree")
    fig_fesc_vs_SFR(cat_df, SFR_df, args.outdir, label="dustfree")
    fig_fesc_weighted_vs_Mhalo(cat_df, M200_df, args.outdir, label="dustfree")
    fig_photon_budget(cat_df, M200_df, args.outdir, label="dustfree")
    fig_Ndot_esc_vs_Mhalo(cat_df, M200_df, args.outdir, label="dustfree")
    fig_fesc_vs_Mstar(cat_df, Mstar_df, args.outdir, label="dustfree")

    # Comparison figures
    print("\n--- Comparison figures ---")
    fig_compare_fesc_vs_Mhalo(cat_dtm, M200_dtm, cat_df, M200_df, args.outdir)
    fig_compare_fesc_weighted(cat_dtm, M200_dtm, cat_df, M200_df, args.outdir)
    fig_compare_photon_budget(cat_dtm, M200_dtm, cat_df, M200_df, args.outdir)
    fig_compare_fesc_distribution(cat_dtm, cat_df, args.outdir)

    # Summary stats
    print_summary(cat_dtm, M200_dtm, SFR_dtm, Mstar_dtm, label="DTM")
    print_summary(cat_df, M200_df, SFR_df, Mstar_df, label="Dust-free")

    print(f"\nAll figures saved to {args.outdir}/")


if __name__ == "__main__":
    main()
