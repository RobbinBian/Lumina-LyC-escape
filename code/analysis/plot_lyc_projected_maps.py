#!/usr/bin/env python3
"""
LyC Ionization: Projected Maps Across Cosmic Time

Five columns × four redshift rows:
  Col 1: log Σ_SFR     — star-formation-rate surface density (photon-source tracer)
  Col 2: log ρ_esc     — escaped photon density (reionization driver)
  Col 3: log f_esc     — photon-weighted mean escape fraction
  Col 4: log f_HI      — photon-weighted HI absorption fraction
  Col 5: log(f_esc_HI / f_esc)  — dust+HeI suppression factor (>0 = dust matters)

Data: LyC halo catalog + FoF GroupPos for positions.
"""

from __future__ import annotations
import numpy as np
import h5py
import hdf5plugin  # noqa — registers LZ4/Blosc filters
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
FOF_DIR     = Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/"
                   "Thesan-XL/Flagship_new/output")
OUT_DIR     = Path("/home/yuanbian/project/LyC/figures/multi_z")
OUT_DIR.mkdir(exist_ok=True)

F_ESC_CLOUD  = 0.18
NPIX         = 800
PROJECT_AXIS = 2
VARIANT      = "dtm"
SLICE_DEPTH  = 40.0      # cMpc

SNAPS = [48, 57, 80, 121]   # z ≈ 10.0, 8.9, 7.0, 4.8

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_lyc(snap: int) -> dict:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    with h5py.File(path, "r") as f:
        h  = float(f.attrs["HubbleParam"])
        return dict(
            z         = float(f.attrs["Redshift"]),
            h         = h,
            gid       = f["gid"][:].astype(np.int64),
            ndot_int  = f["Ndot_int"][:],
            f_esc     = f["f_esc"][:],
            SFR_200   = f["SFR_200"][:],          # Msun/yr
            f_HI      = f["f_HI"][:],             # fraction 0–1
            f_esc_HI  = f["f_esc_HI"][:],         # f_esc if only HI absorbed
        )


def load_positions(snap: int, gid: np.ndarray, h: float,
                   chunk: int = 4_000_000) -> tuple[np.ndarray, float]:
    """Chunked read — binary-search per 4M-row block, peak memory ~48 MB."""
    path = FOF_DIR / f"fof_subhalo_tab_{snap:03d}.hdf5"
    print(f"  Reading {path.name} ...", end=" ", flush=True)

    order      = np.argsort(gid)
    gid_sorted = gid[order]
    pos_sorted = np.empty((len(gid), 3), dtype=np.float32)

    with h5py.File(path, "r") as f:
        box_kpch = float(f["Header"].attrs["BoxSize"])
        n_total  = f["Group/GroupPos"].shape[0]
        ds       = f["Group/GroupPos"]
        for start in range(0, n_total, chunk):
            stop = min(start + chunk, n_total)
            lo   = np.searchsorted(gid_sorted, start)
            hi   = np.searchsorted(gid_sorted, stop)
            if lo == hi:
                continue
            buf               = ds[start:stop]
            pos_sorted[lo:hi] = buf[gid_sorted[lo:hi] - start]
            del buf

    pos = pos_sorted[np.argsort(order)] / h / 1000.0
    box = box_kpch / h / 1000.0
    print(f"{len(gid):,} halos, box={box:.1f} cMpc", flush=True)
    return pos, box


def compute_maps(
    pos: np.ndarray,
    ndot_int: np.ndarray,
    f_esc: np.ndarray,
    SFR: np.ndarray,
    f_HI: np.ndarray,
    f_esc_HI: np.ndarray,
    box: float,
    npix: int,
    slice_depth: float | None = SLICE_DEPTH,
) -> dict:
    ax1, ax2 = [i for i in range(3) if i != PROJECT_AXIS]

    if slice_depth is not None:
        mask     = pos[:, PROJECT_AXIS] < slice_depth
        pos      = pos[mask]; ndot_int = ndot_int[mask]; f_esc = f_esc[mask]
        SFR      = SFR[mask]; f_HI = f_HI[mask]; f_esc_HI = f_esc_HI[mask]
        depth    = slice_depth
    else:
        depth = box

    x, y  = pos[:, ax1], pos[:, ax2]
    edges = np.linspace(0, box, npix + 1)
    w_esc = ndot_int * f_esc * F_ESC_CLOUD

    H_sfr,      _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=SFR)
    H_esc,      _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=w_esc)
    H_int,      _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=ndot_int)
    H_fHI,      _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=ndot_int * f_HI)
    H_fescHI,   _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=ndot_int * f_esc_HI)

    voxel   = (box / npix)**2 * depth
    rho_sfr = H_sfr / voxel
    rho_esc = H_esc / voxel

    with np.errstate(invalid="ignore", divide="ignore"):
        fesc_map    = np.where(H_int > 0, H_esc    / H_int, np.nan)
        fHI_map     = np.where(H_int > 0, H_fHI    / H_int, np.nan)
        fescHI_map  = np.where(H_int > 0, H_fescHI / H_int, np.nan)
        # dust suppression: how much f_esc is reduced beyond HI-only absorption
        # fescHI >= f_esc always; ratio > 1 means dust (+ HeI/II) suppress LyC
        dust_map = np.where(
            (H_int > 0) & (fesc_map > 0),
            fescHI_map / fesc_map,
            np.nan,
        )

    return dict(rho_sfr=rho_sfr, rho_esc=rho_esc,
                fesc_map=fesc_map, fHI_map=fHI_map, dust_map=dust_map)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    maps: dict = {}
    for snap in SNAPS:
        print(f"\nsnap{snap:03d}")
        cat       = load_lyc(snap)
        pos, box  = load_positions(snap, cat["gid"], cat["h"])
        m         = compute_maps(
            pos, cat["ndot_int"], cat["f_esc"],
            cat["SFR_200"], cat["f_HI"], cat["f_esc_HI"], box, NPIX,
        )
        m["z"] = cat["z"]
        m["box"] = box
        maps[snap] = m
        del pos, cat

    # Shared color limits
    def log_pos(key):
        return np.concatenate([np.log10(m[key][m[key] > 0]) for m in maps.values()])
    def log_fin(key):
        arrs = []
        for m in maps.values():
            v = m[key]; arrs.append(np.log10(v[np.isfinite(v) & (v > 0)]))
        return np.concatenate(arrs)

    vmin_sfr,  vmax_sfr  = np.percentile(log_pos("rho_sfr"),  [0,   99.8])
    vmin_esc,  vmax_esc  = np.percentile(log_pos("rho_esc"),  [0,   99.8])
    vmin_fesc, vmax_fesc = np.percentile(log_fin("fesc_map"), [0.5, 99.5])
    vmin_fHI,  vmax_fHI  = np.percentile(log_fin("fHI_map"),  [0.5, 99.5])
    vmin_dust, vmax_dust = np.percentile(log_fin("dust_map"), [0.5, 99.5])

    N_ROWS, N_COLS = len(SNAPS), 5
    PW, PH, CBAR_H = 3.0, 3.0, 0.25    # narrower panels for 5-col layout

    COLS_CFG = [
        dict(key="rho_sfr",  log=True, cmap="magma",
             vmin=vmin_sfr,  vmax=vmax_sfr,
             label=r"log $\Sigma_{\rm SFR}$  [M$_\odot$/yr/cMpc$^3$]"),
        dict(key="rho_esc",  log=True, cmap="afmhot",
             vmin=vmin_esc,  vmax=vmax_esc,
             label=r"log $\rho_{\rm esc}$  [#/s/cMpc$^3$]"),
        dict(key="fesc_map", log=True, cmap="plasma",
             vmin=vmin_fesc, vmax=vmax_fesc,
             label=r"log $\langle f_{\rm esc} \rangle$"),
        dict(key="fHI_map",  log=True, cmap="viridis",
             vmin=vmin_fHI,  vmax=vmax_fHI,
             label=r"log $\langle f_{\rm HI} \rangle$"),
        dict(key="dust_map", log=True, cmap="inferno",
             vmin=vmin_dust, vmax=vmax_dust,
             label=r"log $\langle f_{\rm esc,HI} / f_{\rm esc} \rangle$  (dust suppression)"),
    ]

    fig = plt.figure(
        figsize=(PW * N_COLS, PH * N_ROWS + CBAR_H + 0.1),
        facecolor="black",
    )
    gs = GridSpec(
        N_ROWS + 1, N_COLS, figure=fig,
        height_ratios=[PH] * N_ROWS + [CBAR_H],
        hspace=0.012, wspace=0.012,
        top=0.988, bottom=0.008, left=0.008, right=0.992,
    )

    im_handles = []
    for ci, cfg in enumerate(COLS_CFG):
        im_last = None
        for ri, snap in enumerate(SNAPS):
            m  = maps[snap]
            ax = fig.add_subplot(gs[ri, ci])
            ax.set_facecolor("black")

            raw  = m[cfg["key"]]
            data = np.log10(np.where(raw > 0, raw, np.nan)) if cfg["log"] else raw

            im = ax.imshow(
                data.T, origin="lower",
                extent=[0, m["box"], 0, m["box"]],
                cmap=cfg["cmap"], vmin=cfg["vmin"], vmax=cfg["vmax"],
                interpolation="nearest", aspect="equal", rasterized=True,
            )
            im_last = im
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("0.3"); sp.set_linewidth(0.5)

            if ci == 0:
                ax.text(0.03, 0.96, rf"$z = {m['z']:.1f}$",
                        transform=ax.transAxes, ha="left", va="top",
                        fontsize=12, fontweight="bold", color="white")

            if ci == N_COLS - 1 and ri == N_ROWS - 1:
                b = m["box"]; blen = 50.0; x0 = b * 0.67; y0 = b * 0.04
                ax.plot([x0, x0 + blen], [y0, y0], "w-", lw=2.0)
                ax.text(x0 + blen / 2, y0 * 2.4, "50 cMpc",
                        ha="center", va="bottom", color="white", fontsize=7.5)

        im_handles.append(im_last)

    for ci, (cfg, im) in enumerate(zip(COLS_CFG, im_handles)):
        cax = fig.add_subplot(gs[N_ROWS, ci])
        cb  = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(cfg["label"], color="white", fontsize=8.5, labelpad=3)
        cb.ax.tick_params(colors="white", labelsize=7, direction="in")
        cb.outline.set_edgecolor("white")
        cax.set_facecolor("black")

    out = OUT_DIR / "lyc_projected_maps.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
