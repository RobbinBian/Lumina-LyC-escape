#!/usr/bin/env python3
"""
Fig 13 style (partial): f_esc HEALPix mollweide maps for the most massive
halo at each redshift. Uses the DTM variant so all currently merged map
snapshots can be included.
Only f_esc column available; other per-sightline quantities not in catalog.
"""

import os
import numpy as np
import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import Normalize
try:
    import healpy as hp
except ModuleNotFoundError:
    hp = None

CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUT_DIR = "/home/yuanbian/project/LyC/figures/multi_z"
os.makedirs(OUT_DIR, exist_ok=True)

F_ESC_CLOUD = 0.18
NSIDE = 10          # matches N_SIDE_MAP in config.py
NPIX  = 12 * NSIDE**2   # 1200

SNAPS = [
    (48,  "ion_048"),
    (57,  "ion_057"),
    (66,  "ion_066"),
    (80,  "ion_080"),
    (92,  "ion_092"),
    (116, "ion_116"),
    (121, "ion_121"),
]

CMAP    = "afmhot"   # black → dark red → orange → yellow, matches paper style
FESC_MAX = 80.0      # fixed color scale upper limit in percent

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 150,
})


def load_most_massive(snap, name, variant="dtm"):
    path = f"{CAT_DIR}/{name}_{variant}.hdf5"
    with h5py.File(path, "r") as f:
        z  = float(f.attrs["Redshift"])
        h  = float(f.attrs["HubbleParam"])
        um = 1e10 / h

        mgid    = f["massive_gid"][:].astype(int)
        M200    = f["M_200"][:] * um
        M_mass  = M200[mgid]

        idx_max = int(np.argmax(M_mass))
        map_pct = f["map"][idx_max] * F_ESC_CLOUD * 100.0   # → percent
        M_halo  = M_mass[idx_max]
    return z, M_halo, map_pct


_TBOX = dict(boxstyle="round,pad=0.2", fc="black", alpha=0.55, lw=0)


def ring_pixel_centers(nside):
    """Approximate HEALPix RING pixel centers without requiring healpy."""
    lon = []
    lat = []
    npix = 12 * nside**2
    ncap = 2 * nside * (nside - 1)

    for ipix in range(1, npix + 1):
        if ipix <= ncap:
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ipix)))
            iphi = ipix - 2 * iring * (iring - 1)
            z = 1.0 - iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        elif ipix <= npix - ncap:
            ip = ipix - ncap - 1
            iring = ip // (4 * nside) + nside
            iphi = ip % (4 * nside) + 1
            z = (2 * nside - iring) * 2.0 / (3.0 * nside)
            shift = 0.5 if ((iring + nside) % 2 == 0) else 0.0
            phi = (iphi - shift) * np.pi / (2.0 * nside)
        else:
            ip = npix - ipix + 1
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ip)))
            iphi = ip - 2 * iring * (iring - 1)
            z = -1.0 + iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)

        lon.append(((phi + np.pi) % (2.0 * np.pi)) - np.pi)
        lat.append(np.arcsin(np.clip(z, -1.0, 1.0)))

    return np.asarray(lon), np.asarray(lat)


_FALLBACK_LON, _FALLBACK_LAT = ring_pixel_centers(NSIDE)

def annotate_panel(ax, map_pct, z, M_halo):
    """Add z label and fesc statistics as text overlaid on the map."""
    mean_v = map_pct.mean()
    med_v  = np.median(map_pct)
    p16_v  = np.percentile(map_pct, 16)
    p84_v  = np.percentile(map_pct, 84)

    kw = dict(transform=ax.transAxes, color="white", bbox=_TBOX)

    # z label — upper left
    ax.text(0.04, 0.91, rf"$z = {z:.1f}$",
            ha="left", va="top", fontsize=14, fontweight="bold", **kw)

    # Halo mass — upper right
    ax.text(0.96, 0.91,
            rf"$M_{{200}}=10^{{{np.log10(M_halo):.1f}}}\,M_\odot$",
            ha="right", va="top", fontsize=11, **kw)

    # Lower left: mean
    ax.text(0.04, 0.09,
            rf"$\langle f_{{\rm esc}}\rangle = {mean_v:.1f}\%$",
            ha="left", va="bottom", fontsize=11, **kw)

    # Lower right: median ± σ
    ax.text(0.96, 0.09,
            rf"${med_v:.1f}^{{+{p84_v-med_v:.1f}}}_{{-{med_v-p16_v:.1f}}}\%$",
            ha="right", va="bottom", fontsize=11, **kw)


def main():
    available = [
        (snap, name)
        for snap, name in SNAPS
        if os.path.exists(f"{CAT_DIR}/{name}_dtm.hdf5")
    ]
    missing = [snap for snap, name in SNAPS if not os.path.exists(f"{CAT_DIR}/{name}_dtm.hdf5")]
    for snap in missing:
        print(f"[skip] snap {snap:03d}: missing merged DTM catalog", flush=True)
    n_rows = len(available)
    if n_rows == 0:
        raise RuntimeError("No merged DTM catalogs are available for Fig. 13.")
    fig = plt.figure(figsize=(7.5, 3.2 * n_rows + 0.8))

    # Leave room at top for colorbar
    fig.subplots_adjust(top=0.93, bottom=0.03, left=0.01, right=0.99,
                        hspace=0.0)

    for row, (snap, name) in enumerate(available):
        print(f"snap {snap:03d} ...", flush=True)
        z, M_halo, map_pct = load_most_massive(snap, name)

        if hp is not None:
            hp.mollview(
                map_pct,
                sub=(n_rows, 1, row + 1),
                title="",
                cmap=CMAP,
                min=0.0,
                max=FESC_MAX,
                notext=True,
                cbar=False,
                nest=False,
                flip="geo",
            )
            ax = plt.gca()
        else:
            ax = fig.add_subplot(n_rows, 1, row + 1, projection="mollweide")
            ax.scatter(
                _FALLBACK_LON,
                _FALLBACK_LAT,
                c=map_pct,
                s=7,
                marker="s",
                cmap=CMAP,
                vmin=0.0,
                vmax=FESC_MAX,
                linewidths=0,
                rasterized=True,
            )
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.grid(False)
        annotate_panel(ax, map_pct, z, M_halo)

    # ── shared colorbar at the top ──────────────────────────────────────────
    cbar_ax = fig.add_axes([0.15, 0.955, 0.70, 0.022])
    sm = plt.cm.ScalarMappable(
        cmap=CMAP,
        norm=Normalize(vmin=0, vmax=FESC_MAX),
    )
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cb.set_label(r"$f_{\rm esc}\ (\%)$", labelpad=2, fontsize=11)
    cb.ax.tick_params(labelsize=9)
    cbar_ax.xaxis.set_label_position("top")
    cbar_ax.xaxis.set_ticks_position("top")

    out = os.path.join(OUT_DIR, "fig13_style_fesc.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
