#!/usr/bin/env python3
"""
LyC escape fraction anisotropy relative to stellar angular momentum axis (L_hat).

For each massive halo with a reliable L_hat, the catalog already stores
  mu[i, k]  =  f_esc in cos-theta bin k  (k=0..99, theta = angle from L_hat)
with bin centers  mu_centers = np.linspace(-0.99, 0.99, 100).

So  mu[:, 0]  ≈ f_esc looking along -L_hat (south pole, below disk)
    mu[:, 99] ≈ f_esc looking along +L_hat (north pole, above disk)
    mu[:, 49:51] ≈ f_esc for edge-on views

We fold by symmetry (top + bottom) to get f_esc(|cos theta|), then plot
curves split by mass bin and by f_esc quartile.

Outputs
-------
figures/multi_z/anisotropy_mu_curves.png  — main curves figure
figures/multi_z/anisotropy_ratio.png      — anisotropy ratio vs logM
"""

from __future__ import annotations

import os
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────────────────────
CAT_PATH = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_121_dtm.hdf5"
OUT_DIR  = "/home/yuanbian/project/LyC/figures/multi_z"
F_ESC_CLOUD = 0.18   # COLT only traces to cloud; multiply for total f_esc

os.makedirs(OUT_DIR, exist_ok=True)

# ── cos θ bin layout (100 equal bins from -1 to +1) ───────────────────────────
N_MU = 100
MU_CENTERS = np.linspace(-0.99, 0.99, N_MU)        # shape (100,)
ABS_MU_SORTED = np.linspace(0.01, 0.99, N_MU // 2)  # |cos θ|, edge-on→face-on

# For folding: pair bin j with bin (99-j)
#   j=0  ↔ |cos θ|=0.99 (face-on)
#   j=49 ↔ |cos θ|=0.01 (edge-on)
FOLD_IDX = np.arange(N_MU // 2)                     # 0..49
ABS_MU_FACE_FIRST = 0.99 - FOLD_IDX * 0.02          # 0.99, 0.97, …, 0.01

# ── Mass and color setup ────────────────────────────────────────────────────────
LOGM_BINS   = [(10.5, 11.0), (11.0, 11.5), (11.5, 13.5)]
MASS_COLORS = ["#59a14f", "#e15759", "#76b7b2"]
MASS_LABELS = [r"$\log M \in [10.5,11.0)$", r"$\log M \in [11.0,11.5)$",
               r"$\log M \in [11.5,13.5)$"]
FESC_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]  # Q1-Q4


# ── Load data ─────────────────────────────────────────────────────────────────
def load_data() -> dict:
    print("[catalog] loading ...", flush=True)
    with h5py.File(CAT_PATH, "r") as f:
        h       = float(f.attrs.get("HubbleParam", 0.6774))
        um      = 1e10 / h
        mgid    = f["massive_gid"][:]            # (48146,) index into full arrays
        M200    = f["M_200"][mgid] * um          # Msun
        Mstar   = f["M_stars"][mgid] * um        # Msun
        fesc    = f["f_esc"][mgid] * F_ESC_CLOUD
        L_flag  = f["L_flag"][mgid]              # object dtype (bytes)
        mu_data = f["mu"][:]                     # (48146, 100)

    logM = np.log10(np.maximum(M200, 1e-30))

    # Only halos with a real L_hat (not skipped → L_hat = [0,0,1] placeholder)
    valid = (L_flag != b"skipped") & np.isfinite(fesc) & (fesc > 0)
    print(f"  total massive halos: {len(mgid):,}")
    print(f"  with valid L_hat: {valid.sum():,} ({100*valid.mean():.1f}%)")

    return dict(
        logM   = logM[valid],
        fesc   = fesc[valid],
        mu     = mu_data[valid],        # (N_valid, 100)
        Mstar  = Mstar[valid],
    )


# ── Helper: fold mu into |cos θ| ─────────────────────────────────────────────
def fold_mu(mu_2d: np.ndarray) -> np.ndarray:
    """
    Fold (N, 100) mu array into (N, 50) array of f_esc(|cos θ|),
    averaging north and south poles.
    Index 0  = |cos θ| = 0.99 (most face-on)
    Index 49 = |cos θ| = 0.01 (most edge-on)
    """
    # mu[:, j] and mu[:, 99-j] both correspond to |cos θ| = 0.99 - j*0.02
    south = mu_2d[:, :50]            # cos θ = -0.99, -0.97, …, -0.01
    north = mu_2d[:, 99:49:-1]      # cos θ = +0.99, +0.97, …, +0.01 (reversed)
    return 0.5 * (south + north)    # (N, 50)


# ── Anisotropy ratio ─────────────────────────────────────────────────────────
def aniso_ratio(mu_folded: np.ndarray,
                face_thresh: float = 0.7,
                edge_thresh: float = 0.3) -> np.ndarray:
    """
    Ratio of face-on to edge-on f_esc.
    mu_folded: (N, 50), index 0 = face-on (|cos θ|=0.99)
    face: |cos θ| > face_thresh → small index (toward 0)
    edge: |cos θ| < edge_thresh → large index (toward 49)
    """
    # ABS_MU_FACE_FIRST[j] = 0.99 - j*0.02
    face_mask = ABS_MU_FACE_FIRST > face_thresh   # |cos θ| > 0.7
    edge_mask = ABS_MU_FACE_FIRST < edge_thresh   # |cos θ| < 0.3
    face_fesc = mu_folded[:, face_mask].mean(axis=1)
    edge_fesc = mu_folded[:, edge_mask].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(edge_fesc > 0, face_fesc / edge_fesc, np.nan)
    return ratio


# ── Plot helpers ─────────────────────────────────────────────────────────────
def _median_band(ax, x, data_2d, color, label, lw=2.0):
    """Plot median + 16th/84th percentile band for each column of data_2d."""
    med = np.nanmedian(data_2d, axis=0)
    lo  = np.nanpercentile(data_2d, 16, axis=0)
    hi  = np.nanpercentile(data_2d, 84, axis=0)
    ax.plot(x, med, color=color, lw=lw, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15)


# ── Figure 1: f_esc(|cos θ|) curves ─────────────────────────────────────────
def plot_curves(data: dict) -> None:
    logM  = data["logM"]
    fesc  = data["fesc"]
    mu_f  = fold_mu(data["mu"])                   # (N, 50)
    x     = ABS_MU_FACE_FIRST[::-1]              # 0.01 → 0.99 (edge-on → face-on)
    mu_f_plot = mu_f[:, ::-1] * F_ESC_CLOUD / fesc[:, None] * fesc[:, None]
    # Note: mu is already in the same unit as f_esc (COLT escape fraction)
    # We just use mu_f directly (already multiplied by F_ESC_CLOUD upstream)
    # Actually: mu was loaded as f['mu'][:] and then fesc = f['f_esc'][mgid]*F_ESC_CLOUD
    # mu is raw COLT output → multiply by F_ESC_CLOUD too
    mu_f_plot = mu_f[:, ::-1] * F_ESC_CLOUD      # (N, 50), edge-on → face-on

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

    # Left: by mass bin
    ax = axes[0]
    for (lo, hi), color, label in zip(LOGM_BINS, MASS_COLORS, MASS_LABELS):
        m = (logM >= lo) & (logM < hi)
        if m.sum() < 20:
            continue
        _median_band(ax, x, mu_f_plot[m], color, f"{label}  (N={m.sum():,})")
    ax.set_xlabel(r"$|\cos\theta|$ (0=edge-on, 1=face-on)", fontsize=11)
    ax.set_ylabel(r"$f_{\rm esc}$", fontsize=11)
    ax.set_title("Split by halo mass", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.axvline(0.7, color="k", lw=0.8, ls="--", alpha=0.4)
    ax.axvline(0.3, color="k", lw=0.8, ls="--", alpha=0.4)
    ax.legend(fontsize=8, framealpha=0.7)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.text(0.15, 0.97, "edge-on", transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="gray")
    ax.text(0.85, 0.97, "face-on", transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="gray")

    # Right: by f_esc quartile (all masses)
    ax = axes[1]
    q_edges = np.nanpercentile(fesc, [0, 25, 50, 75, 100])
    for qi in range(4):
        m = (fesc >= q_edges[qi]) & (fesc < q_edges[qi + 1])
        if qi == 3:
            m = fesc >= q_edges[qi]
        fesc_med = np.nanmedian(fesc[m])
        label = rf"Q{qi+1}  (median $f_{{esc}}$={fesc_med:.3f}, N={m.sum():,})"
        _median_band(ax, x, mu_f_plot[m], FESC_COLORS[qi], label)
    ax.set_xlabel(r"$|\cos\theta|$ (0=edge-on, 1=face-on)", fontsize=11)
    ax.set_ylabel(r"$f_{\rm esc}$", fontsize=11)
    ax.set_title(r"Split by total $f_{\rm esc}$ quartile", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.axvline(0.7, color="k", lw=0.8, ls="--", alpha=0.4)
    ax.axvline(0.3, color="k", lw=0.8, ls="--", alpha=0.4)
    ax.legend(fontsize=8, framealpha=0.7)
    ax.tick_params(direction="in", which="both", top=True, right=True)

    outpath = os.path.join(OUT_DIR, "anisotropy_mu_curves.png")
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    print(f"[done] {outpath}")


# ── Figure 2: anisotropy ratio vs logM ──────────────────────────────────────
def plot_aniso_ratio(data: dict) -> None:
    logM  = data["logM"]
    fesc  = data["fesc"]
    mu_f  = fold_mu(data["mu"])                   # (N, 50), face-on first

    aniso = aniso_ratio(mu_f)                     # (N,)
    ok    = np.isfinite(aniso) & (aniso > 0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

    # Left: aniso distribution by mass bin
    ax = axes[0]
    for (lo, hi), color, label in zip(LOGM_BINS, MASS_COLORS, MASS_LABELS):
        m = ok & (logM >= lo) & (logM < hi)
        if m.sum() < 20:
            continue
        ax.hist(np.log10(aniso[m]), bins=30, histtype="step", color=color,
                lw=1.5, density=True, label=f"{label}  (N={m.sum():,})")
    ax.axvline(0, color="k", lw=1, ls="--", alpha=0.5, label="isotropic")
    ax.set_xlabel(r"$\log_{10}$(face-on / edge-on $f_{\rm esc}$)", fontsize=11)
    ax.set_ylabel("PDF", fontsize=11)
    ax.set_title("Escape anisotropy distribution", fontsize=11)
    ax.legend(fontsize=8, framealpha=0.7)
    ax.tick_params(direction="in", which="both", top=True, right=True)

    # Right: median aniso vs logM
    ax = axes[1]
    logM_edges = np.linspace(10.0, 13.5, 25)
    logM_cen   = 0.5 * (logM_edges[:-1] + logM_edges[1:])
    med_aniso  = np.full(len(logM_cen), np.nan)
    lo_aniso   = np.full(len(logM_cen), np.nan)
    hi_aniso   = np.full(len(logM_cen), np.nan)
    n_bin      = np.zeros(len(logM_cen), dtype=int)
    for i, (lo, hi) in enumerate(zip(logM_edges[:-1], logM_edges[1:])):
        m = ok & (logM >= lo) & (logM < hi)
        n_bin[i] = m.sum()
        if m.sum() >= 10:
            med_aniso[i] = np.nanmedian(aniso[m])
            lo_aniso[i]  = np.nanpercentile(aniso[m], 16)
            hi_aniso[i]  = np.nanpercentile(aniso[m], 84)
    valid = np.isfinite(med_aniso)
    ax.plot(logM_cen[valid], med_aniso[valid], "k-o", ms=4, lw=1.5, label="Median")
    ax.fill_between(logM_cen[valid], lo_aniso[valid], hi_aniso[valid],
                    alpha=0.2, color="k", label="16–84th pct")
    ax.axhline(1.0, color="gray", lw=1, ls="--", label="isotropic")
    ax.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$", fontsize=11)
    ax.set_ylabel(r"$f_{\rm esc}^{\rm face\text{-}on}\,/\,f_{\rm esc}^{\rm edge\text{-}on}$", fontsize=11)
    ax.set_title("Anisotropy ratio vs halo mass", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.7)
    ax.set_ylim(bottom=0)
    ax.tick_params(direction="in", which="both", top=True, right=True)

    # Second x-axis: print N in each bin
    for i, (lc, n) in enumerate(zip(logM_cen[valid], n_bin[valid])):
        if n > 0:
            ax.text(lc, ax.get_ylim()[0], f"{n}", ha="center", va="bottom",
                    fontsize=6, color="gray", rotation=90, clip_on=True)

    outpath = os.path.join(OUT_DIR, "anisotropy_ratio.png")
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    print(f"[done] {outpath}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    data = load_data()

    print("\n[summary]")
    print(f"  N = {len(data['logM']):,} halos")
    print(f"  logM range: {data['logM'].min():.2f} – {data['logM'].max():.2f}")
    print(f"  f_esc range: {data['fesc'].min():.4f} – {data['fesc'].max():.4f}")

    # Quick sanity: face-on vs edge-on overall
    mu_f = fold_mu(data["mu"])
    face_all = mu_f[:, :10].mean(axis=1).mean() * F_ESC_CLOUD  # |cos θ| > 0.81
    edge_all = mu_f[:, 40:].mean(axis=1).mean() * F_ESC_CLOUD  # |cos θ| < 0.21
    print(f"\n  Overall: face-on f_esc = {face_all:.4f}, edge-on = {edge_all:.4f}, "
          f"ratio = {face_all/edge_all:.3f}")

    print("\n[plotting curves] ...", flush=True)
    plot_curves(data)

    print("[plotting anisotropy ratio] ...", flush=True)
    plot_aniso_ratio(data)


if __name__ == "__main__":
    main()
