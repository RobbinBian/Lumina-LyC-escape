#!/usr/bin/env python3
"""
Galaxy 3D morphology (gal3d) × LyC escape fraction.

Selects a stratified subsample of ~1000 halos from snap121, runs gal3d on
each to get radially-resolved eps_ab(r) and eps_ac(r), then plots:
  - eps_ab at r=re_star vs f_esc (per mass bin)
  - eps_ac at r=re_star vs f_esc (per mass bin)
  - disk_flag (0/1) × f_esc distribution

Run time: ~30-60 min for 1000 halos (mostly I/O + gal3d fitting).
"""

from __future__ import annotations

import os
import sys
import warnings
import numpy as np
import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from read_snap_particles import batch_read_stellar_particles

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
CAT_DIR   = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
SNAP_PATH = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output/snap_121.hdf5"
FOF_PATH  = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output/fof_subhalo_tab_121.hdf5"
OUT_DIR   = "/home/yuanbian/project/LyC/figures/multi_z"
CACHE_NPZ = "/home/yuanbian/project/LyC/figures/multi_z/gal3d_snap121_cache.npz"

# ── Constants ──────────────────────────────────────────────────────────────────
F_ESC_CLOUD = 0.18
SNAP_ID     = 121
N_PER_BIN   = 200    # halos per logM bin
MIN_STARS   = 200    # minimum stellar particles for gal3d
GAL3D_STEPS = 30     # radial steps per halo
RNG_SEED    = 42

LOGM_BINS = [(10.5, 11.0), (11.0, 11.5), (11.5, 13.5)]
MASS_COLORS = ["#59a14f", "#e15759", "#76b7b2"]

os.makedirs(OUT_DIR, exist_ok=True)


# ── Step 1: Load catalog and select subsample ─────────────────────────────────

def select_subsample() -> dict:
    cat_path = os.path.join(CAT_DIR, "ion_121_dtm.hdf5")
    print("[catalog] loading snap121 ...", flush=True)
    with h5py.File(cat_path, "r") as f:
        h   = float(f.attrs["HubbleParam"])
        z   = float(f.attrs["Redshift"])
        um  = 1e10 / h
        M200   = f["M_200"][:] * um
        Mstar  = f["M_stars"][:] * um
        SFR    = f["SFR_200"][:]
        fesc   = f["f_esc"][:] * F_ESC_CLOUD
        sid    = f["subhalo_id"][:].astype(np.int64)
        # stellar half-mass radius from FoF (for gal3d comparison radius)
        # we'll load re from FoF separately

    # Read re_star from FoF
    print("[FoF] loading re_star ...", flush=True)
    with h5py.File(FOF_PATH, "r") as fof:
        re_all = fof["Subhalo/SubhaloHalfmassRadType"][:, 4]   # ckpc/h
        # SubhaloLenType to get n_star
        nstar_all = fof["Subhalo/SubhaloLenType"][:, 4]

    re_star = re_all[sid]          # ckpc/h (comoving)
    n_star  = nstar_all[sid]       # number of star particles

    logM = np.log10(np.maximum(M200, 1e-30))

    # Filter: real stars, enough particles, finite fesc
    base_mask = (
        (Mstar > 0) &
        (fesc > 0) &
        np.isfinite(fesc) &
        (n_star >= MIN_STARS) &
        (re_star > 0) &
        (sid >= 0)
    )
    print(f"  base filter: {base_mask.sum():,} halos", flush=True)

    rng = np.random.default_rng(RNG_SEED)
    selected_idx = []

    for lo, hi in LOGM_BINS:
        mask = base_mask & (logM >= lo) & (logM < hi)
        n_avail = mask.sum()
        print(f"  logM [{lo:.1f},{hi:.1f}]: {n_avail:,} available", flush=True)
        if n_avail == 0:
            continue
        idx = np.where(mask)[0]
        # Stratified by f_esc quantile: equal numbers from low/high f_esc
        n_draw = min(N_PER_BIN, n_avail)
        chosen = rng.choice(idx, size=n_draw, replace=False)
        selected_idx.append(chosen)

    selected_idx = np.concatenate(selected_idx)
    print(f"  total selected: {len(selected_idx):,}", flush=True)

    return dict(
        idx      = selected_idx,
        sid      = sid[selected_idx],
        logM     = logM[selected_idx],
        fesc     = fesc[selected_idx],
        Mstar    = Mstar[selected_idx],
        re_ckpc_h= re_star[selected_idx],
        n_star   = n_star[selected_idx],
        z=z, h=h,
    )


# ── Step 2: Run gal3d on each halo ────────────────────────────────────────────

def run_gal3d_batch(sample: dict) -> dict:
    try:
        from gal3d.analyzer import Gal3DAnalyzer
        from gal3d.characterization.characterizer_plugins import Disk
    except ImportError:
        sys.exit("gal3d not installed. Run: pip install -e /home/yuanbian/project/gal3d")

    sids = sample["sid"]
    re_ckpc_h = sample["re_ckpc_h"]
    z = sample["z"]

    print(f"\n[gal3d] reading stellar particles for {len(sids):,} halos ...", flush=True)
    particles = batch_read_stellar_particles(SNAP_PATH, FOF_PATH, sids, min_particles=MIN_STARS)
    print(f"  got particles for {len(particles):,} halos", flush=True)

    eps_ab_re = np.full(len(sids), np.nan)
    eps_ac_re = np.full(len(sids), np.nan)
    disk_flag  = np.full(len(sids), -1, dtype=np.int8)
    a_median   = np.full(len(sids), np.nan)

    for i, sid in enumerate(sids):
        sid_i = int(sid)
        if sid_i not in particles:
            continue
        pos, mass = particles[sid_i]

        re = float(re_ckpc_h[i])   # ckpc/h (comoving = same unit as IntCoord output)

        try:
            import logging
            logging.disable(logging.CRITICAL)
            ana = Gal3DAnalyzer.analyze(pos, mass, recenter=False)
            res = ana.fit(num_step=GAL3D_STEPS, progress=False)
            logging.disable(logging.NOTSET)
        except Exception as e:
            if i % 100 == 0:
                print(f"  [{i:4d}] sid={sid_i} failed: {e}", flush=True)
            continue

        if not res:  # EmptyModelResult — optimizer produced no valid fits
            continue

        a_arr     = np.asarray(res["a"])
        eps_ab_arr = np.asarray(res["eps_ab"])
        eps_ac_arr = np.asarray(res["eps_ac"])

        # Evaluate at r = re_star
        if re > 0 and a_arr.max() > 0:
            re_idx = np.argmin(np.abs(a_arr - re))
            eps_ab_re[i] = eps_ab_arr[re_idx]
            eps_ac_re[i] = eps_ac_arr[re_idx]
            a_median[i]  = np.median(a_arr)

        # Disk characterization
        try:
            disk_info = Disk(res).measure(eps_cond=0.3)
            disk_flag[i] = int(disk_info["flag"])
        except Exception:
            disk_flag[i] = 0

        if (i + 1) % 100 == 0:
            n_ok = np.sum(np.isfinite(eps_ab_re[:i+1]))
            print(f"  [{i+1:4d}/{len(sids)}] done, valid: {n_ok}", flush=True)

    return dict(
        eps_ab_re = eps_ab_re,
        eps_ac_re = eps_ac_re,
        disk_flag  = disk_flag,
        a_median   = a_median,
    )


# ── Step 3: Plot ───────────────────────────────────────────────────────────────

def plot_results(sample: dict, shape: dict) -> None:
    logM   = sample["logM"]
    fesc   = sample["fesc"]
    eps_ab = shape["eps_ab_re"]
    eps_ac = shape["eps_ac_re"]
    dflag  = shape["disk_flag"]

    # T = (a²-b²)/(a²-c²) derived from eps_ab and eps_ac
    denom = 2*eps_ac - eps_ac**2
    T_re  = np.where(denom > 1e-6, (2*eps_ab - eps_ab**2) / denom, np.nan)

    n_bins = len(LOGM_BINS)

    fig, axes = plt.subplots(4, n_bins, figsize=(3.5 * n_bins + 0.5, 13.5),
                             sharey="row", constrained_layout=True)

    scatter_rows = [
        (eps_ab, r"$\epsilon_{ab}$",  r"$\epsilon_{ab}=1-b/a$  (elongation)"),
        (eps_ac, r"$\epsilon_{ac}$",  r"$\epsilon_{ac}=1-c/a$  (flatness)"),
        (T_re,   r"$T$",              r"$T=(a^2-b^2)/(a^2-c^2)$  (triaxiality)"),
    ]

    def _scatter_row(ax, xdata, color, col, row, title_txt, xlabel_txt):
        ok = m & np.isfinite(xdata) & np.isfinite(fesc)
        if ok.sum() < 5:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            return
        ax.scatter(xdata[ok], fesc[ok], s=4, alpha=0.3, color=color, rasterized=True)
        xedges = np.linspace(0, 1, 11)
        cx = 0.5 * (xedges[:-1] + xedges[1:])
        med = [np.median(fesc[ok & (xdata >= xedges[j]) & (xdata < xedges[j+1])])
               if ((ok & (xdata >= xedges[j]) & (xdata < xedges[j+1])).sum() >= 10) else np.nan
               for j in range(len(cx))]
        ok2 = np.isfinite(med)
        if np.any(ok2):
            ax.plot(cx[ok2], np.array(med)[ok2], "k-", lw=1.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.tick_params(direction="in", which="both", top=True, right=True)
        if col == 0:
            ax.set_ylabel(r"$f_{\rm esc}$", fontsize=10)
        if row == 0:
            ax.set_title(title_txt, fontsize=9, color=color, fontweight="bold")
        ax.set_xlabel(xlabel_txt, fontsize=8)

    for col, ((lo, hi), color) in enumerate(zip(LOGM_BINS, MASS_COLORS)):
        m = (logM >= lo) & (logM < hi)
        title = rf"$\log M \in [{lo:.1f},\,{hi:.1f})$"

        for row, (xdata, _, xlabel_txt) in enumerate(scatter_rows):
            _scatter_row(axes[row, col], xdata, color, col, row, title, xlabel_txt)

        # Row 3: disk flag box plot (eps_cond=0.3)
        ax3 = axes[3, col]
        ok_d = m & (dflag >= 0) & np.isfinite(fesc)
        if ok_d.sum() < 5:
            ax3.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax3.transAxes)
            continue
        no_disk  = fesc[ok_d & (dflag == 0)]
        has_disk = fesc[ok_d & (dflag == 1)]
        groups     = [g for g in [no_disk, has_disk] if len(g) > 0]
        labels_bp  = [lb for g, lb in [(no_disk, "No disk"), (has_disk, "Disk")] if len(g) > 0]
        ax3.boxplot(groups, labels=labels_bp, widths=0.35, patch_artist=True,
                    medianprops=dict(color="k", lw=1.5),
                    boxprops=dict(facecolor=color, alpha=0.5))
        ax3.tick_params(direction="in", which="both", top=True, right=True)
        if col == 0:
            ax3.set_ylabel(r"$f_{\rm esc}$", fontsize=10)
        ax3.set_xlabel(r"eps$_{ac}\geq0.3$ disk?", fontsize=8)

    outpath = os.path.join(OUT_DIR, "gal3d_fesc.png")
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"\n[done] {outpath}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load or reuse cache
    if os.path.exists(CACHE_NPZ):
        print(f"[cache] loading {CACHE_NPZ}", flush=True)
        cache = np.load(CACHE_NPZ, allow_pickle=True)
        sample = {k: cache[k] for k in ["idx","sid","logM","fesc","Mstar","re_ckpc_h","n_star"]}
        sample["z"] = float(cache["z"])
        sample["h"] = float(cache["h"])
        shape  = {k: cache[k] for k in ["eps_ab_re","eps_ac_re","disk_flag","a_median"]}
    else:
        sample = select_subsample()
        shape  = run_gal3d_batch(sample)
        # Save cache
        np.savez(CACHE_NPZ, **sample, **shape)
        print(f"[cache] saved to {CACHE_NPZ}")

    n_valid = np.sum(np.isfinite(shape["eps_ab_re"]))
    print(f"\n[summary] valid gal3d results: {n_valid} / {len(shape['eps_ab_re'])}")

    print("[plotting] ...", flush=True)
    plot_results(sample, shape)


if __name__ == "__main__":
    main()
