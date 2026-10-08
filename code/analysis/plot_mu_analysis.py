#!/usr/bin/env python3
"""
Mu profile shape analysis and correlations with galaxy properties.

For the 48,146 massive halos with angular f_esc(cos θ) profiles.

Produces:
  fig4: Shape distribution + median profiles per shape class
  fig5: Anisotropy factor vs M_halo, M★, f_esc, dust suppression
  fig6: Shape distribution as function of halo mass (stacked bars)
"""

import os
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SIMPATH = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
DTM_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dtm.hdf5")
DUSTFREE_CATALOG = os.path.join(CATALOG_DIR, "ion_121_dustfree.hdf5")
OUTDIR = "/home/yuanbian/project/LyC/figures/science"
SNAP = 121
H = 0.6766
REDSHIFT = 4.753
N_MU_BINS = 100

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

SHAPE_TYPES  = ["Bowl", "Dome", "Rising", "Falling", "Flat"]
SHAPE_COLORS = {"Bowl": "#4C72B0", "Dome": "#DD8452", "Rising": "#55A868",
                "Falling": "#C44E52", "Flat": "#8172B3"}


def classify_shape(profile_norm):
    """Classify normalized f_esc(mu) profile into shape type."""
    variation = profile_norm.std()
    if variation < 0.05:
        return "Flat"
    N = len(profile_norm)
    start = profile_norm[:N//5].mean()
    end   = profile_norm[-N//5:].mean()
    mid   = profile_norm[2*N//5:3*N//5].mean()
    slope = end - start
    curv  = mid - (start + end) / 2  # negative = Bowl, positive = Dome
    if abs(curv) > 0.5 * abs(slope):
        if curv < -0.05:
            return "Bowl"
        elif curv > 0.05:
            return "Dome"
        return "Bowl" if curv <= 0 else "Dome"
    else:
        return "Rising" if slope > 0 else "Falling"


def anisotropy_factor(profile_norm):
    """
    Quantify angular anisotropy.
    Returns coefficient of variation (std/mean of profile_norm).
    Higher = more anisotropic (e.g. strong Bowl or Dome).
    """
    return profile_norm.std()  # since mean≈1 for profile_norm


def load_massive_data(dtm_path, df_path):
    """Load mu profiles and scalar fields for the 48,146 massive halos."""
    print("Loading DTM catalog (massive halos)...")
    with h5py.File(dtm_path, "r") as f:
        massive_gid = f["massive_gid"][:]
        mu_dtm = f["mu"][:]             # (48146, 100)
        # Get f_esc for massive halos: use massive_gid as index into gid array
        gid_all = f["gid"][:]
        fesc_all = f["f_esc"][:]
        fabs_all = f["f_abs"][:]
        fHI_all  = f["f_HI"][:]
        Ndot_all = f["Ndot_int"][:]

    print("Loading dustfree catalog (for dust suppression)...")
    with h5py.File(df_path, "r") as f:
        gid_df = f["gid"][:]
        fesc_df_all = f["f_esc"][:]

    print(f"  {len(massive_gid):,} massive halos with mu profiles")

    # Map massive_gid -> scalar fields (both catalogs indexed by gid)
    # Both gid arrays should include all halos; massive_gid are a subset of gid
    dtm_gid_to_idx = dict(zip(gid_all.tolist(), range(len(gid_all))))
    df_gid_to_idx  = dict(zip(gid_df.tolist(),  range(len(gid_df))))

    N = len(massive_gid)
    fesc_dtm = np.full(N, np.nan)
    fabs_dtm = np.full(N, np.nan)
    fHI_dtm  = np.full(N, np.nan)
    Ndot_dtm = np.full(N, np.nan)
    fesc_df  = np.full(N, np.nan)

    for i, mg in enumerate(massive_gid):
        g = int(mg)
        idx = dtm_gid_to_idx.get(g)
        if idx is not None:
            fesc_dtm[i] = fesc_all[idx]
            fabs_dtm[i] = fabs_all[idx]
            fHI_dtm[i]  = fHI_all[idx]
            Ndot_dtm[i] = Ndot_all[idx]
        idx_df = df_gid_to_idx.get(g)
        if idx_df is not None:
            fesc_df[i] = fesc_df_all[idx_df]

    return massive_gid, mu_dtm, fesc_dtm, fabs_dtm, fHI_dtm, Ndot_dtm, fesc_df


def load_halo_properties(massive_gid):
    gc_path = os.path.join(SIMPATH, f"fof_subhalo_tab_{SNAP:03d}.hdf5")
    print(f"Loading group catalog for {len(massive_gid):,} massive halos...")
    with h5py.File(gc_path, "r") as f:
        grp = f["Group"]
        n_read = min(int(massive_gid.max()) + 1, grp["Group_M_Crit200"].shape[0])
        M200_raw = grp["Group_M_Crit200"][:n_read]
        Mstar_raw = grp["GroupMassType"][:n_read, 4]
        SFR_raw = grp["GroupSFR"][:n_read]
    conv = 1e10 / H
    M200 = M200_raw[massive_gid].astype(np.float64) * conv
    Mstar = Mstar_raw[massive_gid].astype(np.float64) * conv
    SFR = SFR_raw[massive_gid].astype(np.float64)
    return M200, Mstar, SFR


def binned_stats(x, y, bins):
    bc = 0.5 * (bins[:-1] + bins[1:])
    medians = np.full(len(bc), np.nan)
    p16 = np.full(len(bc), np.nan)
    p84 = np.full(len(bc), np.nan)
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
    return bc, medians, p16, p84, counts


# ─── Figure 4: Shape distribution + median profiles ───────────────────────

def fig4_shape_overview(mu_norm, shape_labels, outdir):
    """Pie chart + median normalized profiles per shape class."""
    x = np.linspace(0, 1, N_MU_BINS)
    N = len(mu_norm)
    counts = {s: int(np.sum(shape_labels == s)) for s in SHAPE_TYPES}

    fig = plt.figure(figsize=(12, 4.5))
    gs = GridSpec(1, 2, figure=fig, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ── Pie chart ────────────────────────────────────────────────────────
    pie_labels = [f"{s}\n({counts[s]:,})" for s in SHAPE_TYPES]
    pie_sizes  = [counts[s] for s in SHAPE_TYPES]
    pie_colors = [SHAPE_COLORS[s] for s in SHAPE_TYPES]
    wedges, texts, autotexts = ax1.pie(
        pie_sizes, labels=pie_labels, colors=pie_colors,
        autopct="%1.0f%%", startangle=90,
        textprops={"fontsize": 9},
        wedgeprops={"linewidth": 0.5, "edgecolor": "white"}
    )
    ax1.set_title(f"Mu-profile shapes\n({N:,} massive halos)", fontsize=12)

    # ── Median profiles ──────────────────────────────────────────────────
    for s in SHAPE_TYPES:
        mask = shape_labels == s
        if mask.sum() == 0:
            continue
        median_p = np.median(mu_norm[mask], axis=0)
        p16_p = np.percentile(mu_norm[mask], 16, axis=0)
        p84_p = np.percentile(mu_norm[mask], 84, axis=0)
        col = SHAPE_COLORS[s]
        ax2.fill_between(x, p16_p, p84_p, alpha=0.12, color=col)
        ax2.plot(x, median_p, color=col, lw=1.8,
                 label=f"{s} (N={counts[s]:,})")

    ax2.axhline(1.0, color="gray", lw=0.8, ls="--", alpha=0.7)
    ax2.set_xlabel(r"$\mu = \cos\theta$")
    ax2.set_ylabel(r"$f_{\rm esc}(\mu) \,/\, \langle f_{\rm esc} \rangle$")
    ax2.set_title("Median normalized profile by shape")
    ax2.legend(fontsize=9, loc="upper left")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 2.5)

    fig.suptitle(f"Lumina snap={SNAP} ($z={REDSHIFT:.2f}$) — massive halos",
                 fontsize=12, y=1.02)
    out = os.path.join(outdir, "fig4_mu_shape_overview.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─── Figure 5: Anisotropy correlations ────────────────────────────────────

def fig5_anisotropy_correlations(aniso, shape_labels, M200, Mstar, SFR,
                                  fesc_dtm, fesc_df, outdir):
    """
    4-panel figure showing anisotropy factor (CV of mu profile) vs:
    - logM_200
    - log f_esc (DTM)
    - dust suppression
    - logM★
    Each panel: scatter (hexbin) + median trend, color-coded by shape
    """
    valid_M  = M200 > 1e7
    valid_f  = np.isfinite(fesc_dtm) & (fesc_dtm > 0)
    valid_df = np.isfinite(fesc_df)  & (fesc_df > 0.01) & valid_f
    valid_Ms = (Mstar > 0) & valid_M

    logM    = np.where(valid_M,  np.log10(M200),  np.nan)
    logMs   = np.where(valid_Ms, np.log10(Mstar), np.nan)
    logfesc = np.where(valid_f,  np.log10(np.clip(fesc_dtm, 1e-6, 1)), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        dust_supp = np.where(valid_df, 1.0 - fesc_dtm / fesc_df, np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    panels = [
        (logM,    r"$\log_{10}(M_{200} / M_\odot)$",    (7.5, 12.5), axes[0]),
        (logMs,   r"$\log_{10}(M_\star / M_\odot)$",     (5.5, 12.0), axes[1]),
        (logfesc, r"$\log_{10}(f_{\rm esc})$",           (-4.0, 0.1), axes[2]),
        (dust_supp, r"Dust suppression $1 - f_{\rm esc}^{\rm dust}/f_{\rm esc}^{\rm df}$",
         (-0.1, 1.0), axes[3]),
    ]

    for xvar, xlabel, xlim, ax in panels:
        valid = np.isfinite(xvar) & np.isfinite(aniso)

        # Hexbin background
        hb = ax.hexbin(xvar[valid], aniso[valid],
                       gridsize=50, cmap="Greys",
                       mincnt=1, bins="log",
                       extent=[xlim[0], xlim[1], 0, 0.9])

        # Overplot shape-colored medians
        bins = np.linspace(xlim[0], xlim[1], 25)
        for s in SHAPE_TYPES:
            smask = (shape_labels == s) & valid
            if smask.sum() < 10:
                continue
            bc, med, p16, p84, cnt = binned_stats(xvar[smask], aniso[smask], bins)
            good = cnt >= 5
            if good.sum() < 2:
                continue
            ax.plot(bc[good], med[good], color=SHAPE_COLORS[s],
                    lw=1.5, label=s)

        # Overall median
        bins_all = np.linspace(xlim[0], xlim[1], 20)
        bc_a, med_a, _, _, cnt_a = binned_stats(xvar[valid], aniso[valid], bins_all)
        ax.plot(bc_a[cnt_a >= 10], med_a[cnt_a >= 10], "k-", lw=2.5, alpha=0.8,
                label="Overall median")

        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"Anisotropy ($\sigma / \langle f_{\rm esc} \rangle$)")
        ax.set_xlim(xlim)
        ax.set_ylim(-0.02, 0.9)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"Mu-profile anisotropy vs galaxy properties — snap={SNAP}",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    out = os.path.join(outdir, "fig5_anisotropy_correlations.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ─── Figure 6: Shape fraction vs halo mass ────────────────────────────────

def fig6_shape_vs_mass(shape_labels, M200, fesc_dtm, fesc_df, outdir):
    """
    Left: Stacked bar: fraction of each shape type vs logM_200 bin
    Right: Mean anisotropy (Bowl fraction) as predictor of dust suppression
    """
    valid = M200 > 1e7
    logM = np.log10(M200[valid])
    labels_v = shape_labels[valid]
    fesc_d = fesc_dtm[valid]
    fesc_n = fesc_df[valid]

    mass_bins = np.arange(8.0, 12.5, 0.5)
    bc = 0.5 * (mass_bins[:-1] + mass_bins[1:])
    n_bins = len(bc)
    idx = np.digitize(logM, mass_bins) - 1

    # Shape fractions per bin
    fracs = {s: np.zeros(n_bins) for s in SHAPE_TYPES}
    counts = np.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        sel = idx == i
        n = sel.sum()
        counts[i] = n
        if n == 0:
            continue
        for s in SHAPE_TYPES:
            fracs[s][i] = np.sum(labels_v[sel] == s) / n

    # Dust suppression per mass bin
    with np.errstate(divide="ignore", invalid="ignore"):
        dust_supp = np.where(
            np.isfinite(fesc_n) & (fesc_n > 0.01) & np.isfinite(fesc_d),
            1.0 - fesc_d / fesc_n, np.nan
        )
    dust_bc, dust_med, dust_p16, dust_p84, dust_cnt = binned_stats(
        logM[np.isfinite(dust_supp)],
        dust_supp[np.isfinite(dust_supp)],
        mass_bins
    )

    good = counts >= 5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # ── Stacked bars ─────────────────────────────────────────────────────
    width = 0.4
    bottom = np.zeros(n_bins)
    for s in SHAPE_TYPES:
        ax1.bar(bc[good], fracs[s][good], width=width, bottom=bottom[good],
                color=SHAPE_COLORS[s], edgecolor="white", lw=0.5, label=s)
        bottom[good] += fracs[s][good]

    ax1.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax1.set_ylabel("Fraction")
    ax1.set_title("Mu-profile shape distribution vs $M_{200}$")
    ax1.set_xlim(8.0, 12.5)
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="upper right", fontsize=9, ncol=2)

    for i in range(n_bins):
        if good[i]:
            ax1.text(bc[i], 1.02, f"{counts[i]:,}", ha="center", va="bottom",
                     fontsize=7, color="gray", rotation=45)

    # ── Bowl fraction + dust suppression ────────────────────────────────
    ax2b = ax2.twinx()
    ax2.bar(bc[good], fracs["Bowl"][good], width=0.38, color=SHAPE_COLORS["Bowl"],
            alpha=0.6, edgecolor="white", label="Bowl fraction")
    ax2.bar(bc[good] + 0.0, fracs["Flat"][good], width=0.38,
            bottom=fracs["Bowl"][good],
            color=SHAPE_COLORS["Flat"], alpha=0.6, edgecolor="white",
            label="Flat fraction")

    ax2b.fill_between(dust_bc[dust_cnt >= 5], dust_p16[dust_cnt >= 5],
                      dust_p84[dust_cnt >= 5], alpha=0.2, color="C3")
    ax2b.plot(dust_bc[dust_cnt >= 5], dust_med[dust_cnt >= 5],
              "o-", color="C3", ms=5, lw=2, label=r"Dust suppression (right axis)")

    ax2.set_xlabel(r"$\log_{10}(M_{200} / M_\odot)$")
    ax2.set_ylabel("Shape fraction")
    ax2b.set_ylabel(r"$1 - f_{\rm esc}^{\rm dust}/f_{\rm esc}^{\rm df}$", color="C3")
    ax2b.tick_params(axis="y", labelcolor="C3")
    ax2.set_title("Bowl/Flat fraction vs dust suppression")
    ax2.set_xlim(8.0, 12.5)
    ax2.set_ylim(0, 1.05)
    ax2b.set_ylim(-0.1, 1.0)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper left")

    fig.suptitle(f"Mu-profile shapes vs mass and dust — snap={SNAP} ($z={REDSHIFT:.2f}$)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    out = os.path.join(outdir, "fig6_shape_vs_mass_dust.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    # Load mu data + scalar fields for massive halos
    massive_gid, mu_dtm, fesc_dtm, fabs_dtm, fHI_dtm, Ndot_dtm, fesc_df = \
        load_massive_data(DTM_CATALOG, DUSTFREE_CATALOG)

    # Load halo properties
    M200, Mstar, SFR = load_halo_properties(massive_gid)

    N = len(massive_gid)
    print(f"\n{N:,} massive halos with mu profiles")
    print(f"  M_200 range: [{M200[M200>0].min():.2e}, {M200.max():.2e}] Msun")
    print(f"  f_esc range: [{np.nanmin(fesc_dtm):.3f}, {np.nanmax(fesc_dtm):.3f}]")

    # Normalize mu profiles
    x = np.linspace(0, 1, N_MU_BINS)
    mu_mean = mu_dtm.mean(axis=1, keepdims=True)
    mu_norm = np.where(mu_mean > 0, mu_dtm / mu_mean, np.ones_like(mu_dtm))

    # Classify shapes + compute anisotropy
    print("\nClassifying mu profiles...")
    shape_labels = np.array([classify_shape(mu_norm[i]) for i in range(N)])
    aniso = np.array([anisotropy_factor(mu_norm[i]) for i in range(N)])

    counts = {s: int(np.sum(shape_labels == s)) for s in SHAPE_TYPES}
    print("Shape distribution:")
    for s, c in counts.items():
        print(f"  {s}: {c:,} ({100*c/N:.1f}%)")
    print(f"\nAnisotropy: median={np.median(aniso):.3f}, "
          f"p16={np.percentile(aniso,16):.3f}, p84={np.percentile(aniso,84):.3f}")

    print("\n--- Figure 4: Shape overview ---")
    fig4_shape_overview(mu_norm, shape_labels, OUTDIR)

    print("\n--- Figure 5: Anisotropy correlations ---")
    fig5_anisotropy_correlations(aniso, shape_labels, M200, Mstar, SFR,
                                  fesc_dtm, fesc_df, OUTDIR)

    print("\n--- Figure 6: Shape vs mass + dust ---")
    fig6_shape_vs_mass(shape_labels, M200, fesc_dtm, fesc_df, OUTDIR)

    print(f"\nAll figures saved to {OUTDIR}/")


if __name__ == "__main__":
    main()
