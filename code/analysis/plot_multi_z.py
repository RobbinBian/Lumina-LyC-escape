#!/usr/bin/env python3
"""
Multi-redshift LyC escape fraction figures.
Uses 4 merged snapshots: z=15.02, 11.93, 8.90, 4.75.
"""

import numpy as np
import h5py
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.gridspec as gridspec

# ---------- style ----------
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 150,
})

OUTDIR = "/home/yuanbian/project/LyC/figures/multi_z"
CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
SNAPS = [
    (24,  "ion_024", r"$z=15.0$"),
    (36,  "ion_036", r"$z=11.9$"),
    (48,  "ion_048", r"$z=10.0$"),
    (57,  "ion_057", r"$z=8.9$"),
    (121, "ion_121", r"$z=4.75$"),
]
COLORS = ["#1b9e77", "#d95f02", "#e6ab02", "#7570b3", "#e7298a"]  # colorbrewer Dark2+
F_ESC_CLOUD = 0.18  # sub-grid birth cloud escape fraction


# ================================================================
#  Data loading
# ================================================================

def load_catalog(snap_id, name, variant="dtm"):
    path = f"{CAT_DIR}/{name}_{variant}.hdf5"
    with h5py.File(path, "r") as f:
        z = f.attrs["Redshift"]
        h = f.attrs["HubbleParam"]
        unit_mass = 1e10 / h
        n_colt = len(f["gid"])
        n_gc   = len(f["M_200"])
        N = min(n_colt, n_gc)
        data = dict(
            z=z, h=h, snap=snap_id, N_halos=N, label=None,
            gid    = f["gid"][:N],
            M_200  = f["M_200"][:N] * unit_mass,
            M_stars= f["M_stars"][:N] * unit_mass,
            SFR    = f["SFR_200"][:N],
            f_esc  = f["f_esc"][:N] * F_ESC_CLOUD,
            f_HI   = f["f_HI"][:N],
            f_HeI  = f["f_HeI"][:N],
            f_abs  = f["f_abs"][:N],
            Ndot_int = f["Ndot_int"][:N],
        )
    return data


def binned_median(logx, y, edges, min_count=20):
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(len(centers), np.nan)
    p16 = np.full(len(centers), np.nan)
    p84 = np.full(len(centers), np.nan)
    cnt = np.zeros(len(centers), dtype=int)
    for i in range(len(centers)):
        mask = (logx >= edges[i]) & (logx < edges[i+1])
        n = mask.sum()
        cnt[i] = n
        if n >= min_count:
            med[i] = np.median(y[mask])
            p16[i] = np.percentile(y[mask], 16)
            p84[i] = np.percentile(y[mask], 84)
    return centers, med, p16, p84, cnt


# ================================================================
#  Figure 1: fesc vs M_halo — multi-z overlay
# ================================================================

def fig1_fesc_vs_Mhalo_multiz(cats):
    fig, ax = plt.subplots(figsize=(7, 5))
    edges = np.arange(7.5, 13.5, 0.25)

    for cat, col in zip(cats, COLORS):
        M = cat["M_200"]; fe = cat["f_esc"]
        valid = (M > 0) & np.isfinite(fe)
        logM = np.log10(M[valid])
        fe_v = fe[valid]
        centers, med, p16, p84, cnt = binned_median(logM, fe_v, edges)
        ok = np.isfinite(med)
        ax.fill_between(centers[ok], p16[ok], p84[ok], alpha=0.15, color=col)
        ax.plot(centers[ok], med[ok], "-o", color=col, ms=3, lw=1.8,
                label=cat["label"])

    ax.set_xlabel(r"$\log_{10}(M_{200}\,/\,M_\odot)$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_xlim(7.5, 13.2)
    ax.set_ylim(0, 0.85)
    ax.legend(loc="upper left", framealpha=0.8)
    ax.set_title("Median LyC escape fraction vs halo mass")
    fig.savefig(f"{OUTDIR}/fig1_fesc_vs_Mhalo_multiz.png")
    plt.close(fig)
    print("  fig1 done")


# ================================================================
#  Figure 2: Global fesc evolution vs redshift
# ================================================================

def fig2_global_fesc_vs_z(cats):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    zz = [c["z"] for c in cats]
    med_fesc = []
    mean_fesc = []
    Ndot_wt = []
    Ndot_int_tot = []
    Ndot_esc_tot = []

    for cat in cats:
        M = cat["M_200"]; fe = cat["f_esc"]; Ndot = cat["Ndot_int"]
        valid = (M > 0) & np.isfinite(fe)
        fe_v = fe[valid]; Ndot_v = Ndot[valid]
        med_fesc.append(np.median(fe_v))
        mean_fesc.append(np.mean(fe_v))
        w = Ndot_v
        Ndot_wt.append(np.sum(w * fe_v) / np.sum(w))
        Ndot_int_tot.append(np.sum(Ndot_v))
        Ndot_esc_tot.append(np.sum(Ndot_v * fe_v))

    ax = axes[0]
    ax.plot(zz, med_fesc, "s-", color=COLORS[2], label="Median", ms=7)
    ax.plot(zz, mean_fesc, "^-", color=COLORS[1], label="Mean", ms=7)
    ax.plot(zz, Ndot_wt, "o-", color=COLORS[3], label=r"$\dot{N}$-weighted", ms=7)
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_xlim(3, 17)
    ax.set_ylim(0, 0.85)
    ax.invert_xaxis()
    ax.legend(loc="upper left")
    ax.set_title(r"Global $f_{\rm esc}$ evolution")

    ax = axes[1]
    ax.semilogy(zz, Ndot_int_tot, "s-", color="gray", label=r"$\dot{N}_{\rm int}$", ms=7)
    ax.semilogy(zz, Ndot_esc_tot, "o-", color=COLORS[3], label=r"$\dot{N}_{\rm esc}$", ms=7)
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"Photon rate [s$^{-1}$]")
    ax.set_xlim(3, 17)
    ax.invert_xaxis()
    ax.legend(loc="lower left")
    ax.set_title("Total ionizing photon rates")

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig2_global_fesc_vs_z.png")
    plt.close(fig)
    print("  fig2 done")


# ================================================================
#  Figure 3: Democratic → Oligarchic transition
# ================================================================

def fig3_photon_budget_vs_z(cats):
    fig, ax = plt.subplots(figsize=(7, 5))

    zz = [c["z"] for c in cats]
    thresholds = [8.0, 9.0, 10.0, 10.5, 11.0]
    # Compute cumulative fractions for stacked area
    mass_labels = [
        r"$M_{200} < 10^{9}$",
        r"$10^{9}$–$10^{10}$",
        r"$10^{10}$–$10^{10.5}$",
        r"$10^{10.5}$–$10^{11}$",
        r"$M_{200} > 10^{11}$",
    ]
    area_colors = ["#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99"]

    fracs = np.zeros((len(cats), len(mass_labels)))
    for ic, cat in enumerate(cats):
        M = cat["M_200"]; fe = cat["f_esc"]; Ndot = cat["Ndot_int"]
        valid = (M > 0) & np.isfinite(fe)
        logM = np.log10(M[valid])
        fe_v = fe[valid]; Ndot_v = Ndot[valid]
        total = np.sum(Ndot_v * fe_v)
        if total <= 0:
            continue
        bounds = [(0, 9), (9, 10), (10, 10.5), (10.5, 11), (11, 20)]
        for ib, (lo, hi) in enumerate(bounds):
            mask = (logM >= lo) & (logM < hi)
            fracs[ic, ib] = np.sum(Ndot_v[mask] * fe_v[mask]) / total

    # Stacked bar chart
    x = np.arange(len(cats))
    bar_labels = [f"z={c['z']:.1f}\nN={c['N_halos']/1e6:.1f}M" for c in cats]
    bottom = np.zeros(len(cats))
    for ib in range(len(mass_labels)):
        ax.bar(x, fracs[:, ib], bottom=bottom, color=area_colors[ib],
               label=mass_labels[ib], edgecolor="white", linewidth=0.5, width=0.7)
        bottom += fracs[:, ib]

    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels)
    ax.set_ylabel(r"Fraction of $\dot{N}_{\rm esc}$")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_title(r"Escaped photon budget by halo mass")
    fig.savefig(f"{OUTDIR}/fig3_photon_budget_vs_z.png")
    plt.close(fig)
    print("  fig3 done")


# ================================================================
#  Figure 4: AGN bump evolution (zoom)
# ================================================================

def fig4_agn_bump_evolution(cats):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    edges = np.arange(8.0, 13.0, 0.25)

    # Left: fesc vs M_halo zoomed to bump region
    ax = axes[0]
    for cat, col in zip(cats, COLORS):
        M = cat["M_200"]; fe = cat["f_esc"]
        valid = (M > 0) & np.isfinite(fe)
        logM = np.log10(M[valid])
        fe_v = fe[valid]
        centers, med, p16, p84, cnt = binned_median(logM, fe_v, edges)
        ok = np.isfinite(med)
        ax.plot(centers[ok], med[ok], "-o", color=col, ms=4, lw=2,
                label=cat["label"])

    ax.axvspan(10.5, 11.5, alpha=0.08, color="orange")
    ax.text(11.0, 0.02, "AGN feedback\nregime", ha="center", fontsize=8,
            color="orange", alpha=0.8)
    ax.set_xlabel(r"$\log_{10}(M_{200}\,/\,M_\odot)$")
    ax.set_ylabel(r"Median $f_{\rm esc}$")
    ax.set_xlim(8.0, 13.0)
    ax.set_ylim(0, 0.85)
    ax.legend(loc="upper left", framealpha=0.8)
    ax.set_title("AGN bump evolution")

    # Right: photon budget decomposition for z=8.9 and z=4.75
    ax = axes[1]
    edges_b = np.arange(8.0, 13.0, 0.5)
    centers_b = 0.5*(edges_b[:-1] + edges_b[1:])

    for cat, col, ls in zip([cats[2], cats[3]], [COLORS[2], COLORS[3]], ["-", "--"]):
        M = cat["M_200"]; fe = cat["f_esc"]
        fHI = cat["f_HI"]; fabs = cat["f_abs"]
        valid = (M > 0) & np.isfinite(fe)
        logM = np.log10(M[valid])

        med_HI = np.full(len(centers_b), np.nan)
        med_abs = np.full(len(centers_b), np.nan)
        for i in range(len(centers_b)):
            mask = (logM >= edges_b[i]) & (logM < edges_b[i+1])
            if mask.sum() >= 20:
                med_HI[i] = np.median(fHI[valid][mask])
                med_abs[i] = np.median(fabs[valid][mask])

        ok = np.isfinite(med_HI)
        ax.plot(centers_b[ok], med_HI[ok], f"{ls}s", color=col, ms=4, lw=1.5,
                label=f"HI abs ({cat['label']})")
        ok2 = np.isfinite(med_abs)
        ax.plot(centers_b[ok2], med_abs[ok2], f"{ls}^", color=col, ms=4, lw=1.5,
                alpha=0.6, label=f"Dust abs ({cat['label']})")

    ax.axvspan(10.5, 11.5, alpha=0.08, color="orange")
    ax.set_xlabel(r"$\log_{10}(M_{200}\,/\,M_\odot)$")
    ax.set_ylabel("Median absorption fraction")
    ax.set_xlim(8.0, 13.0)
    ax.set_ylim(0, 0.6)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.set_title("HI and dust absorption vs mass")

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig4_agn_bump_evolution.png")
    plt.close(fig)
    print("  fig4 done")


# ================================================================
#  Figure 5: 2D histogram fesc vs M_halo (Yeh fig:hist2d style)
# ================================================================

def fig5_hist2d_fesc_Mhalo(cats):
    ncols = len(cats)
    fig, axes = plt.subplots(1, ncols, figsize=(4*ncols, 4), sharey=True)

    for ax, cat, col in zip(axes, cats, COLORS):
        M = cat["M_200"]; fe = cat["f_esc"]
        valid = (M > 0) & np.isfinite(fe)
        logM = np.log10(M[valid])
        fe_v = fe[valid]

        xmin = max(7.5, logM.min() - 0.1)
        xmax = min(13.5, logM.max() + 0.1)

        # 2D histogram, normalized per column
        xedges = np.linspace(xmin, xmax, 50)
        yedges = np.linspace(0, F_ESC_CLOUD + 0.02, 51)
        H, xe, ye = np.histogram2d(logM, fe_v, bins=[xedges, yedges])
        # Normalize each column
        col_sum = H.sum(axis=1, keepdims=True)
        col_sum[col_sum == 0] = 1
        Hn = H / col_sum

        ax.pcolormesh(xe, ye, Hn.T, cmap="Blues", vmin=0, vmax=0.15,
                       rasterized=True)

        # Overplot median
        edges_m = np.arange(xmin, xmax, 0.25)
        centers, med, p16, p84, cnt = binned_median(logM, fe_v, edges_m, min_count=50)
        ok = np.isfinite(med)
        ax.plot(centers[ok], med[ok], "-", color="red", lw=2, label="Median")
        ax.plot(centers[ok], p16[ok], "--", color="red", lw=0.8, alpha=0.6)
        ax.plot(centers[ok], p84[ok], "--", color="red", lw=0.8, alpha=0.6)

        ax.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")
        ax.set_title(cat["label"] + f"  (N={cat['N_halos']/1e6:.1f}M)")
        ax.set_xlim(xmin, xmax)

    axes[0].set_ylabel(r"$f_{\rm esc}$")
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig5_hist2d_fesc_Mhalo.png")
    plt.close(fig)
    print("  fig5 done")


# ================================================================
#  Figure 6: M_halo vs SFR colored by median fesc (z=4.75 + z=8.9)
# ================================================================

def fig6_Mhalo_SFR_fesc(cats):
    # Only z=8.9 and z=4.75 have enough range
    sel = [cats[2], cats[3]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, cat in zip(axes, sel):
        M = cat["M_200"]; sfr = cat["SFR"]; fe = cat["f_esc"]
        valid = (M > 0) & (sfr > 0) & np.isfinite(fe)
        logM = np.log10(M[valid])
        logSFR = np.log10(sfr[valid])
        fe_v = fe[valid]

        xmin, xmax = max(8, logM.min()), min(13.5, logM.max()+0.1)
        ymin, ymax = max(-4, logSFR.min()), min(4, logSFR.max()+0.1)

        xedges = np.linspace(xmin, xmax, 60)
        yedges = np.linspace(ymin, ymax, 60)
        # Mean fesc in each 2D bin
        H_sum, _, _ = np.histogram2d(logM, logSFR, bins=[xedges, yedges], weights=fe_v)
        H_cnt, _, _ = np.histogram2d(logM, logSFR, bins=[xedges, yedges])
        H_cnt[H_cnt == 0] = np.nan
        H_mean = H_sum / H_cnt

        im = ax.pcolormesh(xedges, yedges, H_mean.T, cmap="RdYlBu_r",
                           vmin=0.05, vmax=F_ESC_CLOUD, rasterized=True)
        ax.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")
        ax.set_ylabel(r"$\log_{10}({\rm SFR}\,/\,M_\odot\,{\rm yr}^{-1})$")
        ax.set_title(cat["label"])
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85,
                        label=r"Mean $f_{\rm esc}$")
    fig.savefig(f"{OUTDIR}/fig6_Mhalo_SFR_fesc.png")
    plt.close(fig)
    print("  fig6 done")


# ================================================================
#  Figure 7: fesc vs SFR multi-z
# ================================================================

def fig7_fesc_vs_SFR_multiz(cats):
    fig, ax = plt.subplots(figsize=(7, 5))
    edges = np.arange(-4, 3.5, 0.25)

    for cat, col in zip(cats, COLORS):
        sfr = cat["SFR"]; fe = cat["f_esc"]; M = cat["M_200"]
        valid = (M > 0) & (sfr > 0) & np.isfinite(fe)
        logSFR = np.log10(sfr[valid])
        fe_v = fe[valid]
        centers, med, p16, p84, cnt = binned_median(logSFR, fe_v, edges, min_count=30)
        ok = np.isfinite(med)
        ax.fill_between(centers[ok], p16[ok], p84[ok], alpha=0.12, color=col)
        ax.plot(centers[ok], med[ok], "-o", color=col, ms=3, lw=1.8,
                label=cat["label"])

    ax.set_xlabel(r"$\log_{10}({\rm SFR}\,/\,M_\odot\,{\rm yr}^{-1})$")
    ax.set_ylabel(r"$f_{\rm esc}$")
    ax.set_xlim(-4, 3.5)
    ax.set_ylim(0, 0.85)
    ax.legend(loc="upper left", framealpha=0.8)
    ax.set_title("Median LyC escape fraction vs SFR")
    fig.savefig(f"{OUTDIR}/fig7_fesc_vs_SFR_multiz.png")
    plt.close(fig)
    print("  fig7 done")


# ================================================================
#  Figure 8: Dust effect vs redshift
# ================================================================

def fig8_dust_vs_z(snaps_info):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    edges = np.arange(7.5, 13.5, 0.5)

    zz_list = []
    ratio_global = []

    for (snap_id, name, label), col in zip(snaps_info, COLORS):
        dtm = load_catalog(snap_id, name, "dtm")
        df  = load_catalog(snap_id, name, "dustfree")
        N = min(dtm["N_halos"], df["N_halos"])

        M = dtm["M_200"][:N]; Ndot = dtm["Ndot_int"][:N]
        fe_d = dtm["f_esc"][:N]; fe_f = df["f_esc"][:N]
        valid = (M > 0) & np.isfinite(fe_d) & np.isfinite(fe_f)
        logM = np.log10(M[valid])
        fe_d_v = fe_d[valid]; fe_f_v = fe_f[valid]; Ndot_v = Ndot[valid]

        # Global ratio
        wt_d = np.sum(Ndot_v * fe_d_v) / np.sum(Ndot_v)
        wt_f = np.sum(Ndot_v * fe_f_v) / np.sum(Ndot_v)
        zz_list.append(dtm["z"])
        ratio_global.append(wt_d / wt_f if wt_f > 0 else np.nan)

        # Ratio vs mass
        centers = 0.5*(edges[:-1] + edges[1:])
        ratio_med = np.full(len(centers), np.nan)
        for i in range(len(centers)):
            mask = (logM >= edges[i]) & (logM < edges[i+1])
            if mask.sum() >= 20:
                md = np.median(fe_d_v[mask])
                mf = np.median(fe_f_v[mask])
                ratio_med[i] = md / mf if mf > 0 else np.nan
        ok = np.isfinite(ratio_med)
        axes[0].plot(centers[ok], ratio_med[ok], "-o", color=col, ms=4, lw=1.5,
                     label=label)

    axes[0].axhline(1.0, color="gray", ls=":", lw=0.8)
    axes[0].set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")
    axes[0].set_ylabel(r"$f_{\rm esc}^{\rm dust} / f_{\rm esc}^{\rm df}$ (median)")
    axes[0].set_xlim(7.5, 13)
    axes[0].set_ylim(0.5, 1.05)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Dust suppression vs halo mass")

    axes[1].plot(zz_list, ratio_global, "o-", color=COLORS[3], ms=8, lw=2)
    axes[1].axhline(1.0, color="gray", ls=":", lw=0.8)
    axes[1].set_xlabel("Redshift $z$")
    axes[1].set_ylabel(r"$\langle f_{\rm esc}\rangle_{\dot{N}}^{\rm dust} / \langle f_{\rm esc}\rangle_{\dot{N}}^{\rm df}$")
    axes[1].set_xlim(3, 17)
    axes[1].set_ylim(0.75, 1.02)
    axes[1].invert_xaxis()
    axes[1].set_title(r"Global dust suppression vs redshift")

    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/fig8_dust_vs_z.png")
    plt.close(fig)
    print("  fig8 done")


# ================================================================
#  Figure 9: Photon rate density vs M_halo (Yeh+2023 Fig 5 style)
# ================================================================

def fig9_photon_rate_density(cats):
    """
    Three-panel figure (Yeh+2023 Figure 5 style):
      Top:    intrinsic photon rate density vs M_halo
      Middle: escaped photon rate density vs M_halo
      Bottom: global f_esc vs M_halo
    Solid lines: differential (per dex); dashed lines: cumulative.
    """
    L_box = 500.0   # cMpc
    V_box = L_box**3

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 10), sharex=True,
                             gridspec_kw={"hspace": 0.06})
    edges = np.arange(7.0, 14.0, 0.25)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dex = edges[1] - edges[0]

    for cat, col in zip(cats, COLORS):
        M    = cat["M_200"]
        fe   = cat["f_esc"]
        Ndot = cat["Ndot_int"]
        valid = (M > 0) & np.isfinite(fe) & (Ndot > 0)
        logM   = np.log10(M[valid])
        fe_v   = fe[valid]
        Ndot_v = Ndot[valid]

        # Differential photon rate density per dex  [s^-1 cMpc^-3 dex^-1]
        rho_int = np.zeros(len(centers))
        rho_esc = np.zeros(len(centers))
        for i in range(len(centers)):
            mask = (logM >= edges[i]) & (logM < edges[i+1])
            rho_int[i] = np.sum(Ndot_v[mask]) / dex / V_box
            rho_esc[i] = np.sum(Ndot_v[mask] * fe_v[mask]) / dex / V_box

        # Cumulative from low to high mass  [s^-1 cMpc^-3]
        cum_int = np.cumsum(rho_int * dex)
        cum_esc = np.cumsum(rho_esc * dex)

        # Global f_esc per bin (Ndot-weighted mean)
        fesc_global = np.where(rho_int > 0, rho_esc / rho_int, np.nan)

        ok_int = rho_int > 0
        ok_esc = rho_esc > 0

        # --- Top panel: intrinsic ---
        axes[0].plot(centers[ok_int], rho_int[ok_int], "-", color=col,
                     lw=1.5, label=cat["label"])
        ok_ci = cum_int > 0
        axes[0].plot(centers[ok_ci], cum_int[ok_ci], "--", color=col,
                     lw=1, alpha=0.5)

        # --- Middle panel: escaped ---
        axes[1].plot(centers[ok_esc], rho_esc[ok_esc], "-", color=col, lw=1.5)
        ok_ce = cum_esc > 0
        axes[1].plot(centers[ok_ce], cum_esc[ok_ce], "--", color=col,
                     lw=1, alpha=0.5)

        # --- Bottom panel: global fesc ---
        ok_f = np.isfinite(fesc_global)
        axes[2].plot(centers[ok_f], fesc_global[ok_f], "-", color=col, lw=1.5)

    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$\dot{n}_{\rm int}$ [s$^{-1}$ cMpc$^{-3}$ dex$^{-1}$]")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].text(0.97, 0.95, "solid: differential\ndashed: cumulative",
                 transform=axes[0].transAxes, fontsize=7, ha="right", va="top",
                 color="gray")

    axes[1].set_yscale("log")
    axes[1].set_ylabel(r"$\dot{n}_{\rm esc}$ [s$^{-1}$ cMpc$^{-3}$ dex$^{-1}$]")

    axes[2].set_xlabel(r"$\log_{10}(M_{200}\,/\,M_\odot)$")
    axes[2].set_ylabel(r"$f_{\rm esc}^{\rm global}$")
    axes[2].set_ylim(0, 0.85)
    axes[2].axhline(F_ESC_CLOUD, color="gray", ls=":", lw=0.8, alpha=0.5)

    for ax in axes:
        ax.set_xlim(7.5, 13.5)

    fig.savefig(f"{OUTDIR}/fig9_photon_rate_density.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig9 done")


# ================================================================
#  Figure 10: Percentile properties vs redshift (Yeh+2023 Fig 6)
# ================================================================

def _weighted_percentile_values(prop, weights, percentiles=(0.16, 0.50, 0.84)):
    """
    Sort by *prop*; return property values where the cumulative weight
    fraction crosses the requested percentiles.
    """
    idx = np.argsort(prop)
    sorted_prop = prop[idx]
    sorted_w    = weights[idx]
    cum_frac = np.cumsum(sorted_w) / np.sum(sorted_w)
    out = []
    for p in percentiles:
        i = np.searchsorted(cum_frac, p)
        out.append(sorted_prop[min(i, len(sorted_prop) - 1)])
    return out


def fig10_percentile_vs_z(cats):
    """
    Three-panel figure (Yeh+2023 Figure 6 style):
      Top:    M_halo  at 16/50/84 percentile of photon budget vs z
      Middle: M_star  at 16/50/84 percentile of photon budget vs z
      Bottom: Ndot_int at 16/50/84 percentile of photon budget vs z
    Blue: escaped photons;  black: intrinsic photons.
    """
    fig, axes = plt.subplots(3, 1, figsize=(6, 10), sharex=True,
                             gridspec_kw={"hspace": 0.08})

    zz = []
    M_halo_esc = []; M_halo_int = []
    M_star_esc = []; M_star_int = []
    Ndot_esc_p = []; Ndot_int_p = []

    for cat in cats:
        M     = cat["M_200"]
        Mstar = cat["M_stars"]
        fe    = cat["f_esc"]
        Ndot  = cat["Ndot_int"]
        valid = (M > 0) & np.isfinite(fe) & (Ndot > 0) & (Mstar > 0)

        M_v     = M[valid]
        Mstar_v = Mstar[valid]
        Ndot_v  = Ndot[valid]
        fe_v    = fe[valid]

        w_esc = Ndot_v * fe_v   # escaped photon weight
        w_int = Ndot_v          # intrinsic photon weight

        zz.append(cat["z"])

        M_halo_esc.append(_weighted_percentile_values(M_v,     w_esc))
        M_halo_int.append(_weighted_percentile_values(M_v,     w_int))
        M_star_esc.append(_weighted_percentile_values(Mstar_v, w_esc))
        M_star_int.append(_weighted_percentile_values(Mstar_v, w_int))
        Ndot_esc_p.append(_weighted_percentile_values(Ndot_v,  w_esc))
        Ndot_int_p.append(_weighted_percentile_values(Ndot_v,  w_int))

    zz = np.array(zz)
    M_halo_esc = np.array(M_halo_esc); M_halo_int = np.array(M_halo_int)
    M_star_esc = np.array(M_star_esc); M_star_int = np.array(M_star_int)
    Ndot_esc_p = np.array(Ndot_esc_p); Ndot_int_p = np.array(Ndot_int_p)

    def _plot_panel(ax, d_esc, d_int, ylabel):
        # Intrinsic (black/gray)
        ax.fill_between(zz, d_int[:, 0], d_int[:, 2],
                         alpha=0.12, color="gray")
        ax.plot(zz, d_int[:, 1], "o-", color="black", lw=1.5, ms=5,
                label=r"$\dot{N}_{\rm int}$")
        ax.plot(zz, d_int[:, 0], "--", color="gray", lw=0.8, alpha=0.7)
        ax.plot(zz, d_int[:, 2], "--", color="gray", lw=0.8, alpha=0.7)
        # Escaped (blue)
        ax.fill_between(zz, d_esc[:, 0], d_esc[:, 2],
                         alpha=0.15, color="steelblue")
        ax.plot(zz, d_esc[:, 1], "s-", color="steelblue", lw=1.5, ms=5,
                label=r"$\dot{N}_{\rm esc}$")
        ax.plot(zz, d_esc[:, 0], "--", color="steelblue", lw=0.8, alpha=0.7)
        ax.plot(zz, d_esc[:, 2], "--", color="steelblue", lw=0.8, alpha=0.7)
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)

    _plot_panel(axes[0], M_halo_esc, M_halo_int,
                r"$M_{200}\;[M_\odot]$")
    axes[0].legend(loc="lower left", fontsize=9)
    axes[0].text(0.97, 0.95, "16 / 50 / 84  percentiles",
                 transform=axes[0].transAxes, fontsize=8, ha="right",
                 va="top", color="gray")

    _plot_panel(axes[1], M_star_esc, M_star_int,
                r"$M_\star\;[M_\odot]$")

    _plot_panel(axes[2], Ndot_esc_p, Ndot_int_p,
                r"$\dot{N}_{\rm int}\;[{\rm s}^{-1}]$")
    axes[2].set_xlabel("Redshift $z$")

    for ax in axes:
        ax.set_xlim(16, 3)

    fig.savefig(f"{OUTDIR}/fig10_percentile_vs_z.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig10 done")


# ================================================================
#  Main
# ================================================================

if __name__ == "__main__":
    print("Loading catalogs (DTM)...")
    cats = []
    for snap_id, name, label in SNAPS:
        print(f"  snap{snap_id:03d}...")
        cat = load_catalog(snap_id, name, "dtm")
        cat["label"] = label
        cats.append(cat)

    print(f"\nGenerating figures in {OUTDIR}/\n")

    fig1_fesc_vs_Mhalo_multiz(cats)
    fig2_global_fesc_vs_z(cats)
    fig3_photon_budget_vs_z(cats)
    fig4_agn_bump_evolution(cats)
    fig5_hist2d_fesc_Mhalo(cats)
    fig6_Mhalo_SFR_fesc(cats)
    fig7_fesc_vs_SFR_multiz(cats)

    fig9_photon_rate_density(cats)
    fig10_percentile_vs_z(cats)

    # Fig 8 needs both DTM and dustfree
    print("  Loading dustfree catalogs for fig8...")
    fig8_dust_vs_z(SNAPS)

    print(f"\nAll figures saved to {OUTDIR}/")
