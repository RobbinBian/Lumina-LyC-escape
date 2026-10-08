#!/usr/bin/env python3
"""
Galaxy shape × LyC escape fraction.

For each of the 6 merged snapshots, reads the stellar inertia tensor and angular
momentum from the FoF subhalo catalog and computes:
  q = b/a  (intermediate/major axis ratio; 1 = round)
  s = c/a  (minor/major axis ratio; low s = flat disk)
  T        (triaxiality; 0 = oblate, 1 = prolate)
  Δθ       (angle between J_stars and J_gas in degrees)

Outputs:
  shape_fesc_curves.png — median f_esc vs each shape parameter (6 redshift lines)
  shape_fesc_2d.png     — q-s morphology plane colored by mean f_esc (6 panels)
"""

from __future__ import annotations

import os
import numpy as np
import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, LogNorm
from matplotlib.cm import ScalarMappable

F_ESC_CLOUD = 0.18
CAT_DIR  = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
SIMPATH  = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"
OUT_DIR  = "/home/yuanbian/project/LyC/figures/multi_z"
SNAPS    = [(24,"ion_024"),(36,"ion_036"),(48,"ion_048"),(57,"ion_057"),(121,"ion_121")]

LOGM_MIN  = 9.5    # log10(M_200/Msun) minimum
MIN_MSTAR = 1e6    # Msun; skip halos with no stellar mass
N_BINS_1D = 20
MIN_COUNT = 50

REDSHIFT_CMAP = LinearSegmentedColormap.from_list(
    "redshift_fig5",
    ["#111111", "0.28", "#E69F00", "0.42", "#66A61E", "#009E73", "#0072B2", "#3B7BBF", "#5E3C99"],
)


# ── Shape / spin helpers ──────────────────────────────────────────────────────

def inertia_to_shape(I6: np.ndarray):
    """
    I6: (N, 6) reduced stellar inertia tensor [Ixx, Iyy, Izz, Ixy, Ixz, Iyz].
    Returns q=b/a, s=c/a, T=triaxiality.
    """
    I3 = np.zeros((len(I6), 3, 3), dtype=np.float64)
    I3[:, 0, 0] = I6[:, 0]
    I3[:, 1, 1] = I6[:, 1]
    I3[:, 2, 2] = I6[:, 2]
    I3[:, 0, 1] = I3[:, 1, 0] = I6[:, 3]
    I3[:, 0, 2] = I3[:, 2, 0] = I6[:, 4]
    I3[:, 1, 2] = I3[:, 2, 1] = I6[:, 5]

    evals = np.linalg.eigvalsh(I3)       # ascending: λ_c ≤ λ_b ≤ λ_a
    a2 = evals[:, 2]; b2 = evals[:, 1]; c2 = evals[:, 0]

    with np.errstate(divide="ignore", invalid="ignore"):
        # clamp b2/c2 to 0 — float32→float64 can produce tiny negative eigenvalues
        q = np.sqrt(np.where(a2 > 0, np.maximum(b2, 0.0) / a2, np.nan))
        s = np.sqrt(np.where(a2 > 0, np.maximum(c2, 0.0) / a2, np.nan))
        T = np.where((a2 > 0) & ((a2 - c2) > 0), (a2 - b2) / (a2 - c2), np.nan)

    bad = (a2 <= 0) | ~np.isfinite(a2)
    q[bad] = np.nan; s[bad] = np.nan; T[bad] = np.nan
    return q, s, T


def spin_misalignment(Jstars: np.ndarray, Jgas: np.ndarray) -> np.ndarray:
    """Angle in degrees between J_stars and J_gas per halo."""
    ns = np.linalg.norm(Jstars, axis=1)
    ng = np.linalg.norm(Jgas,   axis=1)
    dot = np.einsum("ij,ij->i", Jstars, Jgas)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_t = np.where((ns > 0) & (ng > 0), dot / (ns * ng), np.nan)
    cos_t = np.clip(cos_t, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_t))
    angle[(ns == 0) | (ng == 0)] = np.nan
    return angle


# ── Data loading ──────────────────────────────────────────────────────────────

def load_catalog(name: str) -> dict:
    path = os.path.join(CAT_DIR, f"{name}_dtm.hdf5")
    with h5py.File(path, "r") as f:
        h  = float(f.attrs["HubbleParam"])
        z  = float(f.attrs["Redshift"])
        um = 1e10 / h
        return dict(
            z=z, h=h,
            M_200      = f["M_200"][:] * um,
            M_stars    = f["M_stars"][:] * um,
            SFR_200    = f["SFR_200"][:],
            f_esc      = f["f_esc"][:] * F_ESC_CLOUD,
            subhalo_id = f["subhalo_id"][:].astype(np.int64),
        )


_BATCH_BYTES = 2_000_000_000   # 2 GB per batch
_BYTES_PER   = (6 + 3 + 3) * 4  # I6 + Jstars + Jgas in float32


def load_fof_shape(snap: int, subhalo_ids: np.ndarray):
    """Read inertia tensor and angular momenta in contiguous batches (fast on networked FS)."""
    fof_path  = os.path.join(SIMPATH, f"fof_subhalo_tab_{snap:03d}.hdf5")
    order     = np.argsort(subhalo_ids)
    sids      = subhalo_ids[order]          # sorted ascending
    lo, hi    = int(sids[0]), int(sids[-1])
    n_range   = hi - lo + 1
    batch_n   = max(1, int(_BATCH_BYTES / _BYTES_PER))
    n_batches = int(np.ceil(n_range / batch_n))
    print(f"  FoF snap{snap:03d}: {len(sids):,} halos  range={n_range:,}  batches={n_batches}", flush=True)

    I6_out = np.empty((len(sids), 6), dtype=np.float32)
    Js_out = np.empty((len(sids), 3), dtype=np.float32)
    Jg_out = np.empty((len(sids), 3), dtype=np.float32)

    with h5py.File(fof_path, "r") as f:
        ds_I6 = f["Subhalo/SubhaloIntertiaTensorStars"]
        ds_Js = f["Subhalo/Subhalo_Jstars"]
        ds_Jg = f["Subhalo/Subhalo_Jgas"]
        b_lo  = lo
        for bi in range(n_batches):
            b_hi  = min(b_lo + batch_n - 1, hi)
            i0    = int(np.searchsorted(sids, b_lo,  side="left"))
            i1    = int(np.searchsorted(sids, b_hi+1, side="left"))
            if i0 < i1:
                chunk_I6 = ds_I6[b_lo:b_hi+1]
                chunk_Js = ds_Js[b_lo:b_hi+1]
                chunk_Jg = ds_Jg[b_lo:b_hi+1]
                loc = sids[i0:i1] - b_lo
                I6_out[i0:i1] = chunk_I6[loc]
                Js_out[i0:i1] = chunk_Js[loc]
                Jg_out[i0:i1] = chunk_Jg[loc]
            if bi % 5 == 0 and n_batches > 1:
                print(f"    batch {bi+1}/{n_batches}", flush=True)
            b_lo = b_hi + 1

    inv = np.argsort(order)
    return I6_out[inv].astype(np.float64), Js_out[inv].astype(np.float64), Jg_out[inv].astype(np.float64)


def binned_stats(x, y, xedges, min_count=50):
    centers = 0.5 * (xedges[:-1] + xedges[1:])
    med = np.full(len(centers), np.nan)
    p16 = np.full(len(centers), np.nan)
    p84 = np.full(len(centers), np.nan)
    for i in range(len(centers)):
        m = (x >= xedges[i]) & (x < xedges[i+1]) & np.isfinite(x) & np.isfinite(y)
        if m.sum() >= min_count:
            med[i] = np.median(y[m])
            p16[i] = np.percentile(y[m], 16)
            p84[i] = np.percentile(y[m], 84)
    return centers, med, p16, p84


# ── Per-snapshot processing ───────────────────────────────────────────────────

def process_snap(snap: int, name: str) -> dict | None:
    print(f"\n=== snap {snap:03d} ===", flush=True)
    cat = load_catalog(name)
    z   = cat["z"]

    mask = (
        (np.log10(np.maximum(cat["M_200"], 1e-30)) > LOGM_MIN) &
        (cat["M_stars"] > MIN_MSTAR) &
        np.isfinite(cat["f_esc"]) &
        (cat["subhalo_id"] >= 0)
    )
    print(f"  {mask.sum():,} / {len(mask):,} pass mass+star filter", flush=True)
    if mask.sum() == 0:
        return None

    sids = cat["subhalo_id"][mask]
    fesc = cat["f_esc"][mask]
    logM = np.log10(cat["M_200"][mask])

    I6, Jstars, Jgas = load_fof_shape(snap, sids)
    q, s, T   = inertia_to_shape(I6)
    dtheta    = spin_misalignment(Jstars, Jgas)

    n_valid = int(np.sum(np.isfinite(q)))
    print(f"  valid shape tensors: {n_valid:,} ({100*n_valid/mask.sum():.1f}%)", flush=True)
    if n_valid > 0:
        print(f"  q: median={np.nanmedian(q):.3f}  s: median={np.nanmedian(s):.3f}  "
              f"T: median={np.nanmedian(T):.3f}", flush=True)

    sSFR = np.where(
        cat["M_stars"][mask] > 0,
        cat["SFR_200"][mask] / cat["M_stars"][mask],
        np.nan,
    )

    return dict(z=z, fesc=fesc, q=q, dtheta=dtheta, sSFR=sSFR, logM=logM)


# ── Figures ───────────────────────────────────────────────────────────────────

MASS_BINS = [
    (9.5,  10.5, "C0",  r"$9.5 \leq \log M < 10.5$"),
    (10.5, 11.5, "C2",  r"$10.5 \leq \log M < 11.5$"),
    (11.5, 15.0, "C3",  r"$\log M \geq 11.5$"),
]

PARAMS = [
    ("q",       r"$q = b/a$",
                np.linspace(0.0,  1.0, 21)),
    ("dtheta",  r"$\Delta\theta(J_\star,\,J_{\rm gas})$ (deg)",
                np.linspace(0.0, 180.0, 19)),
    ("sSFR_log", r"$\log\,{\rm sSFR}\ ({\rm yr}^{-1})$",
                np.linspace(-12.0, -6.5, 21)),
]


def plot_fixed_mass(all_data: list) -> None:
    n_cols = len(all_data)
    n_rows = len(PARAMS)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.2 * n_cols + 0.6, 3.2 * n_rows + 0.4),
        sharey="row",
        constrained_layout=True,
    )

    for col, d in enumerate(sorted(all_data, key=lambda x: x["z"])):
        logM = d["logM"]
        d["sSFR_log"] = np.log10(np.maximum(d["sSFR"], 1e-20))

        for row, (key, xlabel, xedges) in enumerate(PARAMS):
            ax = axes[row, col]
            for lo, hi, color, label in MASS_BINS:
                m = (logM >= lo) & (logM < hi)
                if m.sum() < 100:
                    continue
                centers, med, p16, p84 = binned_stats(
                    d[key][m], d["fesc"][m], xedges, min_count=100
                )
                ok = np.isfinite(med)
                if ok.sum() < 5:
                    continue
                lbl = label if col == 0 else None
                ax.plot(centers[ok], med[ok], color=color, lw=1.6, label=lbl)
                ax.fill_between(centers[ok], p16[ok], p84[ok], color=color, alpha=0.12)

            if row == 0:
                ax.text(0.97, 0.97, rf"$z={d['z']:.1f}$",
                        transform=ax.transAxes, ha="right", va="top", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, lw=0))
            if col == 0:
                ax.set_ylabel(r"Median $f_{\rm esc}$", fontsize=10)
                if row == 0:
                    ax.legend(fontsize=7.5, loc="best", framealpha=0.85)

            ax.set_xlabel(xlabel, fontsize=9)
            if col > 0 and row > 0:
                pass  # sharey handles y ticks
            ax.set_ylim(bottom=0)
            ax.tick_params(direction="in", which="both", top=True, right=True)

    outpath = os.path.join(OUT_DIR, "shape_fesc_fixed_mass.png")
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"\n[done] {outpath}")


def plot_curves(all_data: list) -> None:
    z_vals = [d["z"] for d in all_data]
    znorm  = Normalize(vmin=min(z_vals), vmax=max(z_vals))

    params = [
        ("q",      r"$q = b/a$  (1 = round)",               np.linspace(0.0, 1.0,   N_BINS_1D+1)),
        ("s",      r"$s = c/a$  (low = thin disk)",         np.linspace(0.0, 1.0,   N_BINS_1D+1)),
        ("T",      r"Triaxiality $T$  (0 = oblate, 1 = prolate)", np.linspace(0.0, 1.0, N_BINS_1D+1)),
        ("dtheta", r"$\Delta\theta(J_\star,\,J_{\rm gas})$  (deg)", np.linspace(0.0, 180.0, N_BINS_1D+1)),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(6.5, 14), constrained_layout=True)

    for ax, (key, xlabel, xedges) in zip(axes, params):
        for d in sorted(all_data, key=lambda x: x["z"]):
            color = REDSHIFT_CMAP(znorm(d["z"]))
            centers, med, p16, p84 = binned_stats(d[key], d["fesc"], xedges, MIN_COUNT)
            ok = np.isfinite(med)
            if not np.any(ok):
                continue
            ax.plot(centers[ok], med[ok], color=color, lw=1.8, label=rf"$z={d['z']:.1f}$")
            ax.fill_between(centers[ok], p16[ok], p84[ok], color=color, alpha=0.12)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(r"Median $f_{\rm esc}$", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.tick_params(direction="in", which="both", top=True, right=True)

    axes[0].legend(loc="best", fontsize=8, framealpha=0.8, ncol=2)

    sm = ScalarMappable(norm=znorm, cmap=REDSHIFT_CMAP)
    sm.set_array([])
    fig.colorbar(sm, ax=axes.tolist(), label="Redshift", shrink=0.35, pad=0.01)

    outpath = os.path.join(OUT_DIR, "shape_fesc_curves.png")
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"\n[done] {outpath}")


def plot_2d(all_data: list) -> None:
    sorted_data = sorted(all_data, key=lambda x: x["z"])
    n = len(sorted_data)

    fig, axes = plt.subplots(1, n, figsize=(3.5 * n + 1.2, 3.8), constrained_layout=True)
    if n == 1:
        axes = [axes]

    fesc_norm = LogNorm(vmin=5e-4, vmax=0.37)
    cmap = plt.cm.plasma

    xedges = np.linspace(0, 1, 26)
    yedges = np.linspace(0, 1, 26)

    im = None
    for ax, d in zip(axes, sorted_data):
        ok = np.isfinite(d["q"]) & np.isfinite(d["s"]) & np.isfinite(d["fesc"])
        H_sum, _, _ = np.histogram2d(d["q"][ok], d["s"][ok], bins=[xedges, yedges], weights=d["fesc"][ok])
        H_cnt, _, _ = np.histogram2d(d["q"][ok], d["s"][ok], bins=[xedges, yedges])
        H_mean = np.where(H_cnt > 5, H_sum / H_cnt, np.nan)

        im = ax.pcolormesh(
            xedges, yedges, np.ma.masked_invalid(H_mean.T),
            cmap=cmap, norm=fesc_norm, rasterized=True,
        )
        ax.set_xlabel(r"$q = b/a$", fontsize=10)
        ax.set_title(rf"$z = {d['z']:.1f}$", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.tick_params(direction="in", which="both")

        # Contour showing the number density
        ok2 = np.isfinite(d["q"]) & np.isfinite(d["s"])
        H2, _, _ = np.histogram2d(d["q"][ok2], d["s"][ok2], bins=[xedges, yedges])
        xc = 0.5 * (xedges[:-1] + xedges[1:])
        yc = 0.5 * (yedges[:-1] + yedges[1:])
        ax.contour(xc, yc, H2.T, levels=4, colors="white", linewidths=0.5, alpha=0.5)

    axes[0].set_ylabel(r"$s = c/a$", fontsize=10)
    for ax in axes[1:]:
        ax.set_yticklabels([])

    if im is not None:
        fig.colorbar(im, ax=axes[-1], label=r"Mean $f_{\rm esc}$", shrink=0.9)

    outpath = os.path.join(OUT_DIR, "shape_fesc_2d.png")
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"[done] {outpath}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    all_data = []
    for snap, name in SNAPS:
        d = process_snap(snap, name)
        if d is not None:
            all_data.append(d)

    if not all_data:
        print("No data loaded — exiting.")
        return

    print("\n[plotting] fixed-mass figure ...", flush=True)
    plot_fixed_mass(all_data)


if __name__ == "__main__":
    main()
