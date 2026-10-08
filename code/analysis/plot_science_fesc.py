#!/usr/bin/env python3
"""
Publication-quality LyC science figures — Lumina simulation.
Style: Thesan / IllustrisTNG  (serif + CM math, inward ticks, fill_between scatter)

Five figures
  fig1  lyc_fesc_mass_z.pdf    f_esc vs M_200 at 6 redshifts
  fig2  lyc_emissivity_z.pdf   ρ_esc(z) + ⟨f_esc⟩(z)
  fig3  lyc_photon_budget.pdf  photon budget by mass bin
  fig4  lyc_absorption.pdf     ⟨f_HI⟩ vs M with a compact suppression side panel
  fig5  lyc_fesc_sfr.pdf       f_esc vs SFR at z~10 and z~7
"""

from __future__ import annotations
import numpy as np
import h5py
import hdf5plugin  # noqa — side-effect import, registers LZ4/Blosc HDF5 filters
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

# ── Publication rcParams ───────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":          "serif",
    "mathtext.fontset":     "cm",
    "font.size":            10,
    "axes.labelsize":       11,
    "xtick.labelsize":      9,
    "ytick.labelsize":      9,
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "xtick.top":            True,
    "ytick.right":          True,
    "xtick.minor.visible":  True,
    "ytick.minor.visible":  True,
    "xtick.major.width":    1.0,
    "ytick.major.width":    1.0,
    "xtick.minor.width":    0.6,
    "ytick.minor.width":    0.6,
    "xtick.major.size":     4.5,
    "ytick.major.size":     4.5,
    "xtick.minor.size":     2.5,
    "ytick.minor.size":     2.5,
    "axes.linewidth":       1.0,
    "legend.frameon":       False,
    "legend.fontsize":      8.5,
    "lines.linewidth":      1.8,
    "figure.dpi":           200,
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
})

def panel_label(ax, text, x=0.96, y=0.96, **kw):
    ax.text(x, y, text, transform=ax.transAxes,
            ha="right", va="top", fontsize=9, fontweight="bold", **kw)

def watermark(ax, x=0.96, y=0.05):
    ax.text(x, y, r"Lumina $|$ DTM", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, style="italic", color="0.45")

# ── Config ─────────────────────────────────────────────────────────────────────
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR     = Path("/home/yuanbian/project/LyC/figures/science")
OUT_DIR.mkdir(exist_ok=True)

F_ESC_CLOUD = 0.18       # birth-cloud absorption factor
BOX_CMPC    = 500.0      # comoving box side [cMpc]

# Okabe–Ito colorblind-safe palette  (high-z cool → low-z warm)
SNAP_STYLE: dict[int, dict] = {
    36:  dict(c="#0072B2", lw=1.7, label=r"$z=11.9$"),  # deep blue
    48:  dict(c="#56B4E9", lw=1.7, label=r"$z=10.0$"),  # sky blue
    57:  dict(c="#009E73", lw=1.7, label=r"$z=8.9$"),   # teal
    80:  dict(c="#E69F00", lw=1.7, label=r"$z=7.0$"),   # amber
    121: dict(c="#CC79A7", lw=1.7, label=r"$z=4.8$"),   # mauve
}
SNAP_ORDER = [36, 48, 57, 80, 121]

# Photon-budget mass bins (log10 M_200 / Msun)
BBINS   = np.array([8.0, 9.0, 10.0, 11.0, 12.0, 14.0])
BNAMES  = [r"$10^8$–$10^9$", r"$10^9$–$10^{10}$",
           r"$10^{10}$–$10^{11}$", r"$10^{11}$–$10^{12}$", r"$>10^{12}$"]
BCOLORS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]

# Fine bins for running statistics
MBINS = np.arange(8.0, 13.25, 0.25)

# ── I/O ───────────────────────────────────────────────────────────────────────
def load_cat(snap: int) -> dict | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
    if not path.exists():
        return None
    try:
        with h5py.File(path, "r") as f:
            h  = float(f.attrs["HubbleParam"])
            um = 1e10 / h                         # code mass → Msun
            M200 = np.maximum(f["M_200"][:] * um, 1.0)  # clip zero-mass entries
            return dict(
                z        = float(f.attrs["Redshift"]),
                M_200    = M200,
                logM     = np.log10(M200),
                Ndot_int = f["Ndot_int"][:],
                f_esc    = f["f_esc"][:],
                f_HI     = f["f_HI"][:],
                f_esc_HI = f["f_esc_HI"][:],
                SFR_200  = f["SFR_200"][:],
            )
    except OSError:
        return None

print("Loading catalogs …")
cats: dict[int, dict] = {}
for s in SNAP_ORDER:
    c = load_cat(s)
    if c is not None:
        cats[s] = c
        cats[s]["fesc_tot"]  = c["f_esc"]     * F_ESC_CLOUD
        cats[s]["fescHI_tot"]= c["f_esc_HI"]  * F_ESC_CLOUD
        cats[s]["Ndot_esc"]  = c["Ndot_int"]  * cats[s]["fesc_tot"]
        cats[s]["Ndot_escHI"]= c["Ndot_int"]  * cats[s]["fescHI_tot"]
        # Global scalar summaries
        cats[s]["rho_esc"]   = cats[s]["Ndot_esc"].sum()   / BOX_CMPC**3
        cats[s]["rho_escHI"] = cats[s]["Ndot_escHI"].sum() / BOX_CMPC**3
        # Ndot-weighted global mean escape fraction (fraction of ALL photons that escape)
        cats[s]["f_lum"]     = cats[s]["Ndot_esc"].sum()   / c["Ndot_int"].sum()
        cats[s]["f_lumHI"]   = cats[s]["Ndot_escHI"].sum() / c["Ndot_int"].sum()
        print(f"  snap{s:03d}  z={c['z']:.2f}  N={len(c['M_200']):,}  "
              f"rho_esc={cats[s]['rho_esc']:.2e}  f_lum={cats[s]['f_lum']:.3f}")
    else:
        print(f"  snap{s:03d}  SKIP")

snaps_ok = [s for s in SNAP_ORDER if s in cats]
zz       = np.array([cats[s]["z"]       for s in snaps_ok])
rho_z    = np.array([cats[s]["rho_esc"] for s in snaps_ok])
rhoHI_z  = np.array([cats[s]["rho_escHI"] for s in snaps_ok])
flum_z   = np.array([cats[s]["f_lum"]   for s in snaps_ok])
flumHI_z = np.array([cats[s]["f_lumHI"] for s in snaps_ok])

# ── Stat helpers ───────────────────────────────────────────────────────────────
def bin_stats(x, y, bins, min_n=20):
    ctrs = 0.5 * (bins[:-1] + bins[1:])
    med  = np.full(len(ctrs), np.nan)
    lo   = np.full(len(ctrs), np.nan)
    hi   = np.full(len(ctrs), np.nan)
    for i, (a, b) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (x >= a) & (x < b)
        if mask.sum() >= min_n:
            v = y[mask]
            med[i] = np.median(v)
            lo[i]  = np.percentile(v, 16)
            hi[i]  = np.percentile(v, 84)
    return ctrs, med, lo, hi

def bin_weighted_mean(x, y, weight, bins, min_n=20):
    ctrs = 0.5 * (bins[:-1] + bins[1:])
    out = np.full(len(ctrs), np.nan)
    x = np.asarray(x)
    y = np.asarray(y)
    weight = np.asarray(weight)
    for i, (a, b) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (
            (x >= a)
            & (x < b)
            & np.isfinite(y)
            & np.isfinite(weight)
            & (weight > 0)
        )
        if mask.sum() >= min_n:
            out[i] = np.sum(weight[mask] * y[mask]) / np.sum(weight[mask])
    return ctrs, out

def budget_fraction(logM, Ndot_esc, bins):
    total = Ndot_esc.sum()
    return np.array([
        Ndot_esc[(logM >= a) & (logM < b)].sum() / total
        for a, b in zip(bins[:-1], bins[1:])
    ])


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — f_esc vs M_200 at multiple redshifts
# ══════════════════════════════════════════════════════════════════════════════
print("\nFig 1: f_esc vs M_200 …")
fig1, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)

for s in snaps_ok:
    c, st = cats[s], SNAP_STYLE[s]
    ctrs, med, lo, hi = bin_stats(c["logM"], c["fesc_tot"], MBINS)
    v = np.isfinite(med)
    ax.semilogy(ctrs[v], med[v], color=st["c"], lw=st["lw"], label=st["label"])
    ax.fill_between(ctrs[v], lo[v], hi[v], color=st["c"], alpha=0.13, lw=0)

ax.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")
ax.set_ylabel(r"$f_{\rm esc}$")
ax.set_xlim(8.5, 12.8)
ax.set_ylim(4e-3, 0.55)
ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
ax.legend(loc="upper right", ncol=1, fontsize=8, handlelength=1.5,
          labelspacing=0.25, borderpad=0.2)
watermark(ax)
panel_label(ax, "(a)")
fig1.savefig(OUT_DIR / "lyc_fesc_mass_z.pdf")
fig1.savefig(OUT_DIR / "lyc_fesc_mass_z.png")
plt.close(fig1)
print("  → lyc_fesc_mass_z.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — ρ_esc(z) and ⟨f_esc⟩(z)
# ══════════════════════════════════════════════════════════════════════════════
print("Fig 2: emissivity evolution …")
fig2, (ax2a, ax2b) = plt.subplots(
    2, 1, figsize=(3.5, 4.8),
    gridspec_kw=dict(hspace=0.0), sharex=True,
    constrained_layout=True,
)

# Panel (a): ρ_esc
ax2a.semilogy(zz, rho_z,   "ko-",     ms=5, lw=2.0, zorder=3,
              label=r"$\rho_{\rm esc}$  (DTM)")
ax2a.semilogy(zz, rhoHI_z, "o--", c="0.55", ms=5, lw=1.5, zorder=2,
              label=r"$\rho_{\rm esc,HI}$  (no dust)")
ax2a.fill_between(zz, rho_z, rhoHI_z, alpha=0.15, color="0.4", zorder=1)

ax2a.set_ylabel(r"$\dot{n}_{\rm esc}\ [\mathrm{s^{-1}\,cMpc^{-3}}]$")
ax2a.set_ylim(4e49, 1.5e51)
ax2a.legend(loc="upper right", fontsize=8, handlelength=1.8)
panel_label(ax2a, "(a)")
watermark(ax2a, x=0.04, y=0.05); ax2a.texts[-1].set_ha("left")

# Panel (b): luminosity-weighted ⟨f_esc⟩
# f_lum = Σ(Ndot_esc) / Σ(Ndot_int) = fraction of ALL photons that escape
ax2b.semilogy(zz, flum_z,   "ko-",     ms=5, lw=2.0, zorder=3,
              label=r"$\langle f_{\rm esc}\rangle_{\dot{N}}$  (DTM)")
ax2b.semilogy(zz, flumHI_z, "o--", c="0.55", ms=5, lw=1.5, zorder=2,
              label=r"$\langle f_{\rm esc,HI}\rangle_{\dot{N}}$")
ax2b.fill_between(zz, flum_z, flumHI_z, alpha=0.15, color="0.4", zorder=1)

# Reference line: maximum possible = F_ESC_CLOUD (if CGM were transparent)
ax2b.axhline(F_ESC_CLOUD, ls=":", c="0.65", lw=1.2, zorder=1)
ax2b.text(zz.max() * 0.97, F_ESC_CLOUD * 1.05,
          r"$f_{\rm esc}^{\rm ISM}=0.18$",
          ha="right", va="bottom", fontsize=7.5, color="0.5")

ax2b.set_xlabel(r"Redshift $z$")
ax2b.set_ylabel(r"$\langle f_{\rm esc}\rangle_{\dot{N}}$")
ax2b.set_ylim(0.04, 0.32)
ax2b.yaxis.set_major_formatter(ticker.ScalarFormatter())
ax2b.yaxis.set_major_locator(ticker.LogLocator(subs=[1.0, 2.0, 5.0]))
ax2b.legend(loc="upper right", fontsize=8, handlelength=1.8)
panel_label(ax2b, "(b)")
watermark(ax2b, x=0.04, y=0.05); ax2b.texts[-1].set_ha("left")

ax2a.set_xlim(zz.max() + 0.5, zz.min() - 0.5)   # decreasing (cosmic time →)
ax2b.xaxis.set_major_locator(ticker.MultipleLocator(2.0))
ax2b.xaxis.set_minor_locator(ticker.MultipleLocator(0.5))

fig2.savefig(OUT_DIR / "lyc_emissivity_z.pdf")
fig2.savefig(OUT_DIR / "lyc_emissivity_z.png")
plt.close(fig2)
print("  → lyc_emissivity_z.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Photon budget
# ══════════════════════════════════════════════════════════════════════════════
print("Fig 3: photon budget …")
fig3, (ax3a, ax3b) = plt.subplots(
    2, 1, figsize=(3.5, 4.8),
    gridspec_kw=dict(hspace=0.38),   # independent x-axes → manual spacing
    constrained_layout=False,
)
fig3.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.09, hspace=0.38)

# Panel (a): budget fractions vs z (x = redshift, decreasing = cosmic time →)
fracs_vs_z = np.array([
    budget_fraction(cats[s]["logM"], cats[s]["Ndot_esc"], BBINS)
    for s in snaps_ok
])   # shape (N_snaps, N_bins)

for ib, (name, col) in enumerate(zip(BNAMES, BCOLORS)):
    ax3a.plot(zz, fracs_vs_z[:, ib], "o-", color=col,
              ms=4.0, lw=1.6, label=name)

ax3a.set_xlim(zz.max() + 0.5, zz.min() - 0.5)
ax3a.set_xlabel(r"Redshift $z$")
ax3a.set_ylabel(r"Fraction of $\dot{N}_{\rm esc}$")
ax3a.set_ylim(0, 0.78)
ax3a.xaxis.set_major_locator(ticker.MultipleLocator(2.0))
ax3a.xaxis.set_minor_locator(ticker.MultipleLocator(0.5))
ax3a.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax3a.yaxis.set_minor_locator(ticker.MultipleLocator(0.05))
ax3a.legend(loc="upper right", fontsize=7.5, handlelength=1.4,
            labelspacing=0.22, borderpad=0.2, title=r"$M_{200}$",
            title_fontsize=7.5)
panel_label(ax3a, "(a)")
watermark(ax3a, x=0.04, y=0.05); ax3a.texts[-1].set_ha("left")

# Panel (b): dΦ/dlogM at z~7 (bars, x = logM increasing left→right)
snap_z7  = min(snaps_ok, key=lambda s: abs(cats[s]["z"] - 7.0))
c7       = cats[snap_z7]
dlogM    = np.diff(BBINS)
bctrs    = np.array([8.5, 9.5, 10.5, 11.5, 12.25])   # visual bin centres
bwidths  = np.array([0.80, 0.80, 0.80, 0.80, 0.45])

fracs_z7 = budget_fraction(c7["logM"], c7["Ndot_esc"], BBINS)
density  = fracs_z7 / dlogM   # dΦ/dlogM normalized to unit area

for ib, (col, xc, xw) in enumerate(zip(BCOLORS, bctrs, bwidths)):
    ax3b.bar(xc, density[ib], width=xw * 0.85, color=col,
             alpha=0.78, edgecolor="k", linewidth=0.5, align="center")

ax3b.set_xlim(7.9, 13.1)
ax3b.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")
ax3b.set_ylabel(r"$\mathrm{d}\dot{\Phi}_{\rm esc}/\mathrm{d}\log_{10}M$")
ax3b.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
ax3b.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
ax3b.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
ax3b.yaxis.set_minor_locator(ticker.MultipleLocator(0.025))
ax3b.text(0.04, 0.94, r"$z=%.1f$" % cats[snap_z7]["z"],
          transform=ax3b.transAxes, ha="left", va="top", fontsize=9)
panel_label(ax3b, "(b)")
watermark(ax3b, x=0.96, y=0.05)

fig3.savefig(OUT_DIR / "lyc_photon_budget.pdf")
fig3.savefig(OUT_DIR / "lyc_photon_budget.png")
plt.close(fig3)
print("  → lyc_photon_budget.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — HI absorption: mass dependence + compact suppression side panel
# ══════════════════════════════════════════════════════════════════════════════
print("Fig 4: HI absorption …")
fig4 = plt.figure(figsize=(3.7, 4.45))
gs4 = fig4.add_gridspec(
    2, 1,
    height_ratios=(2.35, 1.0),
    left=0.18,
    right=0.98,
    bottom=0.13,
    top=0.96,
    hspace=0.06,
)
ax4a = fig4.add_subplot(gs4[0, 0])
ax4b = fig4.add_subplot(gs4[1, 0], sharex=ax4a)

# Panel (a): median ⟨f_HI⟩ vs M_200 at each z  (Ndot-weighted bin stats)
for s in snaps_ok:
    c, st = cats[s], SNAP_STYLE[s]
    # Ndot-weighted mean f_HI per mass bin
    ctrs, fHI_wt = bin_weighted_mean(c["logM"], c["f_HI"], c["Ndot_int"], MBINS)
    # Also compute the 16-84% scatter
    ctrs2, med, lo, hi = bin_stats(c["logM"], c["f_HI"], MBINS)
    v = np.isfinite(fHI_wt)
    x_mass = 10.0**ctrs[v]
    ax4a.plot(x_mass, fHI_wt[v], color=st["c"], lw=st["lw"],
              label=st["label"])
    v_scatter = np.isfinite(med)
    ax4a.fill_between(10.0**ctrs2[v_scatter], lo[v_scatter], hi[v_scatter],
                      color=st["c"], alpha=0.10, lw=0)

ax4a.set_xscale("log")
ax4a.set_yscale("log")
ax4a.set_ylabel(r"$\langle f_{\rm HI}\rangle_{\dot{N}}$")
ax4a.set_xlim(10.0**8.5, 10.0**12.8)
ax4a.set_ylim(3e-3, 1.5)
ax4a.tick_params(labelbottom=False)
ax4a.legend(loc="upper left", fontsize=7.5, handlelength=1.3,
            labelspacing=0.22, borderpad=0.2, ncol=2)
panel_label(ax4a, "(a)")

# Panel (b): compact side panel, mass-resolved suppression proxy.
for s in snaps_ok:
    c, st = cats[s], SNAP_STYLE[s]
    ratio_halo = np.divide(
        c["fesc_tot"],
        c["fescHI_tot"],
        out=np.full_like(c["fesc_tot"], np.nan, dtype=float),
        where=c["fescHI_tot"] > 0,
    )
    ctrs, fesc_wt = bin_weighted_mean(c["logM"], c["fesc_tot"], c["Ndot_int"], MBINS)
    _, fescHI_wt = bin_weighted_mean(c["logM"], c["fescHI_tot"], c["Ndot_int"], MBINS)
    ratio_wt = np.divide(
        fesc_wt,
        fescHI_wt,
        out=np.full_like(fesc_wt, np.nan, dtype=float),
        where=fescHI_wt > 0,
    )
    ctrs, med, lo, hi = bin_stats(c["logM"], ratio_halo, MBINS)
    v = np.isfinite(ratio_wt)
    ax4b.plot(10.0**ctrs[v], ratio_wt[v], color=st["c"], lw=1.45)
    v_scatter = np.isfinite(med)
    ax4b.fill_between(10.0**ctrs[v_scatter], lo[v_scatter], hi[v_scatter],
                      color=st["c"], alpha=0.065, lw=0)

ax4b.axhline(1.0, color="0.55", lw=0.85, ls=":")
ax4b.set_xscale("log")
ax4b.set_xlim(10.0**8.5, 10.0**12.8)
ax4b.set_ylim(0.98, 1.32)
ax4b.set_xlabel(r"$M_{200}$ [$M_\odot$]")
ax4b.set_ylabel(r"$f_{\rm esc}/f_{\rm esc,HI}$")
panel_label(ax4b, "(b)")

fig4.savefig(OUT_DIR / "lyc_absorption.pdf")
fig4.savefig(OUT_DIR / "lyc_absorption.png")
plt.close(fig4)
print("  → lyc_absorption.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — f_esc vs SFR at z~10 and z~7
# ══════════════════════════════════════════════════════════════════════════════
print("Fig 5: f_esc vs SFR …")
SPAIR = [48, 80]
SSTYLE = {48: dict(c="#56B4E9", label=r"$z=10.0$"),
          80: dict(c="#E69F00", label=r"$z=7.0$")}
SFR_BINS = np.logspace(-1.5, 3.0, 19)

fig5, axes5 = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)

for ax, snap in zip(axes5, SPAIR):
    if snap not in cats:
        ax.set_visible(False); continue
    c, st = cats[snap], SSTYLE[snap]
    SFR  = c["SFR_200"]
    fesc = c["fesc_tot"]
    mask = (SFR > 0.01) & (fesc > 1e-4)

    ax.hexbin(np.log10(SFR[mask]), np.log10(fesc[mask]),
              gridsize=50, mincnt=3, cmap="Greys",
              linewidths=0.15, rasterized=True)

    ctrs, med, lo, hi = bin_stats(np.log10(SFR[mask]),
                                   fesc[mask], np.log10(SFR_BINS))
    ctrs_sfr = 0.5 * (np.log10(SFR_BINS[:-1]) + np.log10(SFR_BINS[1:]))
    v = np.isfinite(med)
    ax.plot(ctrs_sfr[v], np.log10(med[v]),
            color=st["c"], lw=2.0, zorder=5)
    ax.fill_between(ctrs_sfr[v],
                    np.log10(lo[v]), np.log10(hi[v]),
                    color=st["c"], alpha=0.22, lw=0, zorder=4)

    ax.set_xlabel(r"$\log_{10}(\mathrm{SFR}_{200}\ [M_\odot\,\mathrm{yr}^{-1}])$")
    ax.set_ylabel(r"$\log_{10}(f_{\rm esc})$")
    ax.set_xlim(-1.5, 3.0)
    ax.set_ylim(-2.8, 0.05)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1.0))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.25))

    # Colored legend line over the hex
    ax.plot([], [], color=st["c"], lw=2.0, label=st["label"] + "  median")
    ax.fill_between([], [], [], color=st["c"], alpha=0.22, label="16–84%")
    ax.legend(loc="lower right", fontsize=8.5, handlelength=1.5)
    watermark(ax)

axes5[0].text(0.04, 0.96, "(a)", transform=axes5[0].transAxes,
              ha="left", va="top", fontsize=9, fontweight="bold")
axes5[1].text(0.04, 0.96, "(b)", transform=axes5[1].transAxes,
              ha="left", va="top", fontsize=9, fontweight="bold")

fig5.savefig(OUT_DIR / "lyc_fesc_sfr.pdf")
fig5.savefig(OUT_DIR / "lyc_fesc_sfr.png")
plt.close(fig5)
print("  → lyc_fesc_sfr.pdf")

print(f"\nAll figures saved to {OUT_DIR}/")
