#!/usr/bin/env python3
"""
Non-monotonic f_esc vs M_halo + photon budget decomposition + M★ scatter driver.

Three figures:
  fig1: 3-panel: f_esc(M), photon budget bars, HI vs dust absorption
  fig2: M★ scatter driver at fixed M_halo bins
  fig3: DTM vs dustfree f_esc comparison (pure dust suppression)
"""

import os
import sys
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LogNorm

SIMPATH = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
DTM_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dtm.hdf5")
DUSTFREE_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dustfree.hdf5")
OUTDIR = "/home/yuanbian/project/LyC/figures/science"
SNAP = 121
H = 0.6766
REDSHIFT = 4.753

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 150,
})


def load_catalog(path):
    print(f"Loading {os.path.basename(path)}...")
    cat = {}
    with h5py.File(path, "r") as f:
        for key in ["gid", "f_esc", "f_abs", "f_HI", "f_HeI", "f_HeII",
                    "L_int", "Ndot_int"]:
            if key in f:
                cat[key] = f[key][:]
    print(f"  {len(cat['gid']):,} halos")
    return cat


def load_halo_properties(gids):
    """Load M_200, M_stars, SFR from group catalog by gid index."""
    gc_path = os.path.join(SIMPATH, f"fof_subhalo_tab_{SNAP:03d}.hdf5")
    print(f"Loading group catalog...")
    with h5py.File(gc_path, "r") as f:
        grp = f["Group"]
        n_read = min(int(gids.max()) + 1, grp["Group_M_Crit200"].shape[0])
        M200_raw = grp["Group_M_Crit200"][:n_read]
        Mstar_raw = grp["GroupMassType"][:n_read, 4]
        SFR_raw = grp["GroupSFR"][:n_read]
    conv = 1e10 / H
    M200 = M200_raw[gids].astype(np.float64) * conv
    Mstar = Mstar_raw[gids].astype(np.float64) * conv
    SFR = SFR_raw[gids].astype(np.float64)
    return M200, Mstar, SFR


def binned_stats(x, y, bins, weights=None):
    bc = 0.5 * (bins[:-1] + bins[1:])
    medians = np.full(len(bc), np.nan)
    p16 = np.full(len(bc), np.nan)
    p84 = np.full(len(bc), np.nan)
    wmeans = np.full(len(bc), np.nan)
    counts = np.zeros(len(bc), dtype=int)
    idx = np.digitize(x, bins) - 1
    for i in range(len(bc)):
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
            if w.sum() > 0:
                wmeans[i] = np.average(ysel, weights=w)
    return bc, medians, p16, p84, wmeans, counts


def photon_budget_in_bins(logM, fesc, fabs, fHI, fHeI, Ndot, mass_bins):
    """Returns Ndot-weighted mean fractions per mass bin."""
    bc = 0.5 * (mass_bins[:-1] + mass_bins[1:])
    n_bins = len(bc)
    budget = np.zeros((n_bins, 5))  # fesc, fabs, fHI, fHeI, fHeII
    counts = np.zeros(n_bins, dtype=int)
    idx = np.digitize(logM, mass_bins) - 1
    fHeII = np.clip(1.0 - fesc - fabs - fHI - fHeI, 0, 1)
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
    return bc, budget, counts


# ─── Figure 1: Non-monotonic f_esc + Photon Budget ─────────────────────────

def fig1_nonmonotonic(cat_dtm, cat_df, M200, outdir):
    """
    3-panel figure:
    - Left:  f_esc vs logM (DTM median + 16/84), with dustfree overlay
    - Center: photon budget stacked bars (DTM, Ndot-weighted)
    - Right: f_HI and f_abs separately vs logM (show HI→dust dominance transition)
    """
    mass_bins = np.arange(7.5, 12.5, 0.25)
    mass_bins_coarse = np.arange(7.5, 12.5, 0.5)

    valid_dtm = (M200 > 0) & np.isfinite(cat_dtm["f_esc"]) & (cat_dtm["Ndot_int"] > 0)
    logM = np.log10(M200[valid_dtm])
    fesc = cat_dtm["f_esc"][valid_dtm]
    fabs = cat_dtm["f_abs"][valid_dtm]
    fHI  = cat_dtm["f_HI"][valid_dtm]
    fHeI = cat_dtm["f_HeI"][valid_dtm]
    Ndot = cat_dtm["Ndot_int"][valid_dtm]

    valid_df = (M200 > 0) & np.isfinite(cat_df["f_esc"])
    fesc_df = cat_df["f_esc"][valid_df]
    logM_df = np.log10(M200[valid_df])

    bc, med, p16, p84, wmean, counts = binned_stats(logM, fesc, mass_bins, weights=Ndot)
    bc_df, med_df, p16_df, p84_df, _, _ = binned_stats(logM_df, fesc_df, mass_bins)
    good = counts >= 10
    good_df = (~np.isnan(med_df)) & (np.array([
        np.sum((np.digitize(logM_df, mass_bins) - 1) == i) for i in range(len(bc))
    ]) >= 10)

    bc_c, budget, cnt_c = photon_budget_in_bins(logM, fesc, fabs, fHI, fHeI, Ndot,
                                                  mass_bins_coarse)
    good_c = cnt_c >= 10

    # Compute f_abs and f_HI median trends
    _, f_abs_med, _, _, _, _ = binned_stats(logM, fabs, mass_bins)
    _, f_HI_med, _, _, _, _ = binned_stats(logM, fHI, mass_bins)
    _, f_HeI_med, _, _, _, _ = binned_stats(logM, fHeI, mass_bins)

    fig = plt.figure(figsize=(16, 5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # ── Panel 1: f_esc vs logM ──────────────────────────────────────────────
    # Dust-free (background reference)
    ax1.fill_between(bc[good_df], p16_df[good_df], p84_df[good_df],
                     alpha=0.15, color="C2")
    ax1.plot(bc[good_df], med_df[good_df], "--", color="C2", lw=1.5,
             label=r"Dust-free (median)")

    # DTM
    ax1.fill_between(bc[good], p16[good], p84[good], alpha=0.25, color="C0")
    ax1.plot(bc[good], med[good], "o-", color="C0", ms=4, lw=2,
             label=r"With dust (median)")
    ax1.plot(bc[good], wmean[good], "s--", color="C3", ms=3, lw=1.2,
             label=r"With dust ($\dot{N}$-weighted)")

    # Annotate the dip and rebound
    ax1.annotate("HI abs\ndominates", xy=(10.5, 0.55), xytext=(9.3, 0.25),
                 fontsize=8, color="gray",
                 arrowprops=dict(arrowstyle="->", color="gray", lw=1))
    ax1.annotate("Dust\ndominates", xy=(12.0, 0.55), xytext=(11.2, 0.28),
                 fontsize=8, color="gray",
                 arrowprops=dict(arrowstyle="->", color="gray", lw=1))

    ax1.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax1.set_ylabel(r"$f_{\rm esc}$")
    ax1.set_title(r"Non-monotonic $f_{\rm esc}$ vs halo mass")
    ax1.set_xlim(7.5, 12.5)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.text(0.03, 0.04, f"N = {valid_dtm.sum():,}", transform=ax1.transAxes,
             fontsize=9, color="gray")

    # ── Panel 2: Photon budget stacked bars ────────────────────────────────
    bar_labels = [r"$f_{\rm esc}$", r"$f_{\rm abs,dust}$",
                  r"$f_{\rm HI}$", r"$f_{\rm HeI}$", r"$f_{\rm HeII}$"]
    colors_bar = ["#2ecc71", "#e74c3c", "#3498db", "#9b59b6", "#f39c12"]
    width = 0.45
    bottom = np.zeros(good_c.sum())
    xpos = bc_c[good_c]
    for j in range(5):
        ax2.bar(xpos, budget[good_c, j], width=width, bottom=bottom,
                color=colors_bar[j], edgecolor="white", lw=0.5, label=bar_labels[j])
        bottom += budget[good_c, j]

    ax2.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax2.set_ylabel(r"$\dot{N}$-weighted fraction")
    ax2.set_title(r"Photon budget (with dust)")
    ax2.set_xlim(7.5, 12.5)
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="upper right", ncol=2, fontsize=8)

    # ── Panel 3: f_HI and f_abs separately ────────────────────────────────
    ax3.plot(bc[good], f_HI_med[good], "o-", color="#3498db", ms=4, lw=2,
             label=r"$\langle f_{\rm HI} \rangle$ (median)")
    ax3.plot(bc[good], f_abs_med[good], "s-", color="#e74c3c", ms=4, lw=2,
             label=r"$\langle f_{\rm abs,dust} \rangle$ (median)")
    ax3.plot(bc[good], f_HeI_med[good], "^-", color="#9b59b6", ms=3, lw=1.2,
             label=r"$\langle f_{\rm HeI} \rangle$ (median)")

    # Find crossing point
    cross_mask = good & (~np.isnan(f_HI_med)) & (~np.isnan(f_abs_med))
    if cross_mask.sum() > 2:
        bc_c2 = bc[cross_mask]
        diff = f_HI_med[cross_mask] - f_abs_med[cross_mask]
        sign_changes = np.where(np.diff(np.sign(diff)))[0]
        if len(sign_changes) > 0:
            xi = sign_changes[0]
            x_cross = 0.5 * (bc_c2[xi] + bc_c2[xi+1])
            ax3.axvline(x_cross, color="k", ls=":", lw=1.5, alpha=0.6,
                        label=f"Crossing at logM={x_cross:.1f}")

    ax3.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax3.set_ylabel(r"Absorption fraction")
    ax3.set_title(r"HI vs dust absorption")
    ax3.set_xlim(7.5, 12.5)
    ax3.set_ylim(-0.02, 0.85)
    ax3.legend(loc="upper left", fontsize=9)

    fig.suptitle(f"Lumina snap={SNAP} ($z={REDSHIFT:.2f}$) — {valid_dtm.sum():,} halos",
                 fontsize=13, y=1.02)
    out = os.path.join(outdir, "fig1_nonmonotonic_fesc.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─── Figure 2: M★ scatter driver ──────────────────────────────────────────

def fig2_mstar_scatter(cat_dtm, M200, Mstar, outdir):
    """
    Show that M★ drives f_esc scatter at fixed M_halo.
    Left: f_esc vs logM, colored by log(M★/M_halo) in hexbins
    Right: f_esc vs logM★ at 3 fixed M_halo bins (overlay)
    """
    valid = (M200 > 1e7) & (Mstar > 0) & np.isfinite(cat_dtm["f_esc"])
    logM = np.log10(M200[valid])
    logMs = np.log10(Mstar[valid])
    fesc = cat_dtm["f_esc"][valid]

    # Stellar-to-halo mass ratio
    log_smhm = logMs - logM  # log(M★/M_halo)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # ── Panel 1: f_esc vs logM, colored by SMHM ──────────────────────────
    # Bin into 2D grid and color by median SMHM
    M_bins = np.linspace(7.5, 12.5, 80)
    f_bins = np.linspace(0, 1, 60)
    M_centers = 0.5 * (M_bins[:-1] + M_bins[1:])
    f_centers = 0.5 * (f_bins[:-1] + f_bins[1:])

    # Median SMHM per 2D bin (for color)
    from scipy.stats import binned_statistic_2d
    smhm_median, _, _, binnumber = binned_statistic_2d(
        logM, fesc, log_smhm,
        statistic="median",
        bins=[M_bins, f_bins]
    )
    # Count
    count_2d, _, _ = np.histogram2d(logM, fesc, bins=[M_bins, f_bins])

    # Show as imshow, masking low count
    smhm_plot = smhm_median.copy()
    smhm_plot[count_2d < 3] = np.nan

    im = ax1.imshow(smhm_plot.T, origin="lower", aspect="auto",
                    extent=[7.5, 12.5, 0, 1],
                    cmap="RdYlBu_r", vmin=-4, vmax=-1, interpolation="nearest")
    plt.colorbar(im, ax=ax1, label=r"Median $\log_{10}(M_\star / M_{200})$", pad=0.01)

    # Overplot median f_esc trend
    mass_bins_fine = np.arange(7.5, 12.5, 0.2)
    bc, med, _, _, _, cnt = binned_stats(logM, fesc, mass_bins_fine)
    good = cnt >= 10
    ax1.plot(bc[good], med[good], "k-", lw=2, label="Median $f_{\\rm esc}$")

    ax1.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax1.set_ylabel(r"$f_{\rm esc}$")
    ax1.set_title(r"$f_{\rm esc}$ colored by $M_\star / M_{200}$")
    ax1.set_xlim(7.5, 12.5)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(fontsize=10)

    # ── Panel 2: f_esc vs logM★ at fixed M_halo bins ─────────────────────
    mass_bins_halo = [
        (9.0,  10.0,  "C0",  r"$10^9 < M_{200} < 10^{10} M_\odot$"),
        (10.0, 11.0,  "C1",  r"$10^{10} < M_{200} < 10^{11} M_\odot$"),
        (11.0, 12.5,  "C3",  r"$10^{11} < M_{200} < 10^{12.5} M_\odot$"),
    ]
    star_bins = np.arange(5.5, 12.0, 0.3)
    bc_s = 0.5 * (star_bins[:-1] + star_bins[1:])

    for lo, hi, col, lab in mass_bins_halo:
        sel = (logM >= lo) & (logM < hi) & (logMs > 5.0)
        if sel.sum() < 20:
            continue
        bc_tmp, med_tmp, p16_tmp, p84_tmp, _, cnt_tmp = binned_stats(
            logMs[sel], fesc[sel], star_bins)
        good_tmp = cnt_tmp >= 10
        n_halos = sel.sum()
        ax2.fill_between(bc_tmp[good_tmp], p16_tmp[good_tmp], p84_tmp[good_tmp],
                         alpha=0.2, color=col)
        ax2.plot(bc_tmp[good_tmp], med_tmp[good_tmp], "o-", color=col, ms=4, lw=1.5,
                 label=f"{lab} (N={n_halos:,})")

    ax2.set_xlabel(r"$\log_{10}(M_\star / M_\odot)$")
    ax2.set_ylabel(r"$f_{\rm esc}$")
    ax2.set_title(r"$f_{\rm esc}$ vs $M_\star$ at fixed $M_{200}$ bins")
    ax2.set_xlim(5.5, 12.0)
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(loc="lower left", fontsize=9)
    ax2.axhline(0.5, color="gray", ls=":", lw=1, alpha=0.5)

    fig.suptitle(f"$M_\star$ as scatter driver for $f_{{\\rm esc}}$  — snap={SNAP} ($z={REDSHIFT:.2f}$)",
                 fontsize=13, y=1.02)
    out = os.path.join(outdir, "fig2_mstar_scatter_driver.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─── Figure 3: DTM vs dustfree comparison ─────────────────────────────────

def fig3_dust_suppression(cat_dtm, cat_df, M200, Mstar, outdir):
    """
    Left: f_esc DTM vs dustfree overlaid vs logM
    Right: dust suppression fraction (1 - f_esc_dtm/f_esc_df) vs logM, colored by M★/M_halo
    """
    # Match gids using numpy sort + searchsorted (fast, avoids Python loop over 29M)
    gid_dtm = cat_dtm["gid"]
    gid_df = cat_df["gid"]

    # Both catalogs cover the same halos; use sorted index matching
    sort_df = np.argsort(gid_df)
    gid_df_sorted = gid_df[sort_df]
    fesc_df_sorted = cat_df["f_esc"][sort_df]

    # For each dtm gid, find its position in sorted dustfree array
    pos = np.searchsorted(gid_df_sorted, gid_dtm)
    # Mask where gid actually matches (handles any missing gids)
    valid_match = (pos < len(gid_df_sorted)) & (gid_df_sorted[np.minimum(pos, len(gid_df_sorted)-1)] == gid_dtm)

    fesc_dtm_common = cat_dtm["f_esc"][valid_match]
    fesc_df_common = fesc_df_sorted[pos[valid_match]]
    M200_common = M200[valid_match]
    Mstar_common = Mstar[valid_match]

    valid = (M200_common > 1e7) & np.isfinite(fesc_dtm_common) & np.isfinite(fesc_df_common)
    logM = np.log10(M200_common[valid])
    fesc_d = fesc_dtm_common[valid]
    fesc_n = fesc_df_common[valid]
    logMs = np.where(Mstar_common[valid] > 0, np.log10(Mstar_common[valid]), np.nan)

    # Dust suppression: 1 - fesc_dtm / fesc_df  (>0 means dust reduces f_esc)
    with np.errstate(divide="ignore", invalid="ignore"):
        dust_supp = np.where(fesc_n > 0.01, 1.0 - fesc_d / fesc_n, np.nan)

    mass_bins = np.arange(7.5, 12.5, 0.25)
    bc, med_d, p16_d, p84_d, _, cnt_d = binned_stats(logM, fesc_d, mass_bins)
    _, med_n, p16_n, p84_n, _, _ = binned_stats(logM, fesc_n, mass_bins)
    good = cnt_d >= 10

    valid2 = np.isfinite(dust_supp)
    bc2, med_s, p16_s, p84_s, _, cnt_s = binned_stats(logM[valid2], dust_supp[valid2], mass_bins)
    good2 = cnt_s >= 10

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # ── Panel 1: f_esc DTM vs dustfree ──────────────────────────────────
    ax1.fill_between(bc[good], p16_n[good], p84_n[good], alpha=0.15, color="C2")
    ax1.plot(bc[good], med_n[good], "--", color="C2", lw=2, label="Dust-free")
    ax1.fill_between(bc[good], p16_d[good], p84_d[good], alpha=0.2, color="C0")
    ax1.plot(bc[good], med_d[good], "-", color="C0", lw=2, label="With dust")
    ax1.fill_between(bc[good], med_d[good], med_n[good], alpha=0.15, color="C3",
                     label="Dust suppression")

    ax1.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax1.set_ylabel(r"$f_{\rm esc}$")
    ax1.set_title(r"DTM vs dust-free $f_{\rm esc}$")
    ax1.set_xlim(7.5, 12.5)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(fontsize=10)
    n_common = valid.sum()
    ax1.text(0.03, 0.04, f"N = {n_common:,}", transform=ax1.transAxes,
             fontsize=9, color="gray")

    # ── Panel 2: Dust suppression fraction ────────────────────────────────
    ax2.fill_between(bc2[good2], p16_s[good2], p84_s[good2], alpha=0.2, color="C3")
    ax2.plot(bc2[good2], med_s[good2], "o-", color="C3", ms=4, lw=2,
             label=r"$1 - f_{\rm esc}^{\rm dust} / f_{\rm esc}^{\rm df}$")
    ax2.axhline(0, color="gray", ls="--", lw=1)
    ax2.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax2.set_ylabel(r"Dust suppression $1 - f_{\rm esc}^{\rm dust}/f_{\rm esc}^{\rm df}$")
    ax2.set_title("Dust suppression vs halo mass")
    ax2.set_xlim(7.5, 12.5)
    ax2.set_ylim(-0.1, 1.0)
    ax2.legend(fontsize=10)

    # Add annotation at high mass where dust dominates
    ax2.annotate("Dust strongly\nsuppresses at\nhigh mass",
                 xy=(11.8, 0.7), xytext=(10.5, 0.82),
                 fontsize=9, color="C3",
                 arrowprops=dict(arrowstyle="->", color="C3", lw=1))

    fig.suptitle(f"Dust impact on $f_{{\\rm esc}}$ — snap={SNAP} ($z={REDSHIFT:.2f}$)",
                 fontsize=13, y=1.02)
    out = os.path.join(outdir, "fig3_dust_suppression.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    cat_dtm = load_catalog(DTM_CATALOG)
    cat_df  = load_catalog(DUSTFREE_CATALOG)

    print("Loading halo properties from group catalog...")
    M200, Mstar, SFR = load_halo_properties(cat_dtm["gid"])

    print("\n--- Figure 1: Non-monotonic f_esc + photon budget ---")
    fig1_nonmonotonic(cat_dtm, cat_df, M200, OUTDIR)

    print("\n--- Figure 2: M★ scatter driver ---")
    fig2_mstar_scatter(cat_dtm, M200, Mstar, OUTDIR)

    print("\n--- Figure 3: DTM vs dustfree comparison ---")
    fig3_dust_suppression(cat_dtm, cat_df, M200, Mstar, OUTDIR)

    print(f"\nAll figures saved to {OUTDIR}/")


if __name__ == "__main__":
    main()
