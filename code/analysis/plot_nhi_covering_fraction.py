#!/usr/bin/env python3
"""
Neutral-column covering fraction as a direct LyC escape diagnostic.

The expensive cache estimates projected neutral columns from the gas cells.
The main paper figure uses the COLT angular escape map to define an effective
neutral column, N_HI,eff = -ln[f_esc(Omega)] / sigma_HI, so the covering
fraction is tied to the same sightlines as the measured escape fraction.
"""

from __future__ import annotations

from pathlib import Path
import sys

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SNAP = 80
VARIANT = "dtm"
MASS_BIN = (11.35, 11.85)
NPIX = 72
LOGN_FLOOR = 10.0
LOGN_EDGES = np.linspace(LOGN_FLOOR, 22.5, 126)
LOGN_CENTERS = 0.5 * (LOGN_EDGES[:-1] + LOGN_EDGES[1:])
NHI_TAU1_LOG = 17.2
NHI_TAU1 = 10.0**NHI_TAU1_LOG
SIGMA_HI_912 = 6.30e-18
HYDROGEN_MASSFRAC = 0.76
MSUN_G = 1.98847e33
KPC_CM = 3.0856775814913673e21
M_PROTON_G = 1.67262192369e-24
CACHE = CACHE_DIR / f"nhi_covering_fraction_snap{SNAP:03d}_v1.npz"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.3,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.84,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def simpath_for_snap(snap: int) -> Path:
    pipeline_dir = ROOT / "code" / "pipeline"
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))
    from config import get_simpath

    return Path(get_simpath(snap))


def catalog_path(snap: int = SNAP, variant: str = VARIANT) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def snapshot_path(snap: int) -> Path:
    return simpath_for_snap(snap) / f"snap_{snap:03d}.hdf5"


def fof_path(snap: int) -> Path:
    return simpath_for_snap(snap) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def gas_field_path(snap: int, field: str) -> Path:
    return simpath_for_snap(snap) / "PartType0" / f"{field}_{snap:03d}.hdf5"


def scalar_indices_for_massive(handle: h5py.File) -> np.ndarray:
    gid_ds = handle["gid"]
    massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
    order = np.argsort(massive_gid)
    targets = massive_gid[order]
    matched_sorted = np.full(targets.size, -1, dtype=np.int64)
    chunk_size = 1_000_000
    for start in range(0, int(gid_ds.shape[0]), chunk_size):
        stop = min(start + chunk_size, int(gid_ds.shape[0]))
        gids = np.asarray(gid_ds[start:stop], dtype=np.int64)
        if gids.size == 0:
            continue
        lo = int(np.searchsorted(targets, gids[0], side="left"))
        hi = int(np.searchsorted(targets, gids[-1], side="right"))
        if hi > lo:
            loc = np.searchsorted(gids, targets[lo:hi])
            ok = (loc < gids.size) & (gids[loc] == targets[lo:hi])
            target_pos = np.arange(lo, hi, dtype=np.int64)[ok]
            matched_sorted[target_pos] = start + loc[ok]
        if int(gids[-1]) >= int(targets[-1]):
            break
    unsort = np.empty_like(order)
    unsort[order] = np.arange(order.size)
    idx = matched_sorted[unsort]
    if np.any(idx < 0):
        raise RuntimeError("Could not match all massive_gid entries")
    return idx


def load_case_table() -> dict[str, np.ndarray | float]:
    with h5py.File(catalog_path(), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        scalar_idx = scalar_indices_for_massive(handle)
        gid = np.asarray(handle["massive_gid"], dtype=np.int64)
        mhalo = np.asarray(handle["M_200"][scalar_idx], dtype=np.float64) * 1.0e10 / h
        mstar = np.asarray(handle["M_stars"][scalar_idx], dtype=np.float64) * 1.0e10 / h
        ndot = np.asarray(handle["Ndot_int"][scalar_idx], dtype=np.float64)
        fesc = np.clip(np.asarray(handle["f_esc"][scalar_idx], dtype=np.float64), 0.0, 1.0)
    log_mhalo = np.log10(mhalo)
    select = (
        (log_mhalo >= MASS_BIN[0])
        & (log_mhalo < MASS_BIN[1])
        & np.isfinite(fesc)
        & np.isfinite(ndot)
        & (ndot > 0.0)
    )
    return {
        "z": z,
        "gid": gid[select],
        "scalar_idx": scalar_idx[select],
        "log_mhalo": log_mhalo[select],
        "log_mstar": np.log10(np.clip(mstar[select], 1.0, None)),
        "log_ndot": np.log10(np.clip(ndot[select], 1.0, None)),
        "fesc": fesc[select],
    }


def minimal_image(delta: np.ndarray, box_phys_pkpc: float) -> np.ndarray:
    return delta - box_phys_pkpc * np.round(delta / box_phys_pkpc)


def unit_circle_mask() -> np.ndarray:
    centers = np.linspace(-1.0 + 1.0 / NPIX, 1.0 - 1.0 / NPIX, NPIX)
    xx, yy = np.meshgrid(centers, centers, indexing="ij")
    return xx**2 + yy**2 <= 1.0


def halo_column_stats(
    dr: np.ndarray,
    neutral_atoms: np.ndarray,
    rvir: float,
    circle_mask: np.ndarray,
) -> tuple[float, float, np.ndarray, int]:
    if dr.size == 0 or neutral_atoms.size == 0 or rvir <= 0.0:
        hist = np.zeros(LOGN_EDGES.size - 1, dtype=np.float64)
        return np.nan, np.nan, hist, 0

    edges = np.linspace(-rvir, rvir, NPIX + 1)
    area_cm2 = (2.0 * rvir / NPIX * KPC_CM) ** 2
    total_pix = 0
    covered_pix = 0
    trans_sum = 0.0
    hist = np.zeros(LOGN_EDGES.size - 1, dtype=np.float64)

    for axis in range(3):
        perp = [idx for idx in range(3) if idx != axis]
        for sign in (-1, 1):
            side = dr[:, axis] < 0.0 if sign < 0 else dr[:, axis] >= 0.0
            column_atoms = np.histogram2d(
                dr[side, perp[0]],
                dr[side, perp[1]],
                bins=[edges, edges],
                weights=neutral_atoms[side],
            )[0]
            nhi = column_atoms / area_cm2
            vals = np.asarray(nhi[circle_mask], dtype=np.float64)
            vals = np.where(np.isfinite(vals) & (vals > 0.0), vals, 0.0)
            total_pix += vals.size
            covered_pix += int(np.count_nonzero(vals > NHI_TAU1))
            trans_sum += float(np.sum(np.exp(-SIGMA_HI_912 * vals)))
            log_vals = np.log10(np.clip(vals, 10.0**LOGN_FLOOR, None))
            hist += np.histogram(log_vals, bins=LOGN_EDGES)[0]

    cf = covered_pix / total_pix if total_pix > 0 else np.nan
    trans = trans_sum / total_pix if total_pix > 0 else np.nan
    return cf, trans, hist, total_pix


def build_cache(force: bool = False) -> dict[str, np.ndarray | float]:
    if CACHE.exists() and not force:
        with np.load(CACHE, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    table = load_case_table()
    gid = np.asarray(table["gid"], dtype=np.int64)
    order = np.argsort(gid)
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    gid_sorted = gid[order]

    n = gid.size
    cf = np.full(n, np.nan, dtype=np.float64)
    trans = np.full(n, np.nan, dtype=np.float64)
    hist = np.zeros((n, LOGN_EDGES.size - 1), dtype=np.float64)
    n_pix = np.zeros(n, dtype=np.int64)
    n_gas = np.zeros(n, dtype=np.int64)
    n_kept = np.zeros(n, dtype=np.int64)

    with h5py.File(snapshot_path(SNAP), "r", rdcc_nbytes=64 * 1024 * 1024) as fs, h5py.File(
        fof_path(SNAP), "r", rdcc_nbytes=128 * 1024 * 1024
    ) as fg, h5py.File(gas_field_path(SNAP, "IntCoordinates"), "r", rdcc_nbytes=192 * 1024 * 1024) as fc, h5py.File(
        gas_field_path(SNAP, "Masses"), "r", rdcc_nbytes=192 * 1024 * 1024
    ) as fm, h5py.File(gas_field_path(SNAP, "HII_Fraction"), "r", rdcc_nbytes=192 * 1024 * 1024) as fhii:
        box_code = float(fs["Header"].attrs["BoxSize"])
        a = float(fs["Header"].attrs["Time"])
        h = float(fs["Parameters"].attrs["HubbleParam"])
        int_scale = float(fs["Header"].attrs.get("IntToCoordFactor", box_code / (2**32)))
        coord_factor = int_scale * a / h
        box_phys_pkpc = box_code * a / h
        mass_unit_msun = 1.0e10 / h

        group = fg["Group"]
        offsets = np.asarray(group["GroupOffsetType"][gid_sorted, 0], dtype=np.int64)
        lengths = np.asarray(group["GroupLenType"][gid_sorted, 0], dtype=np.int64)
        centers = (np.asarray(group["GroupPos"][gid_sorted], dtype=np.float64) % box_code) * a / h
        rvir = np.asarray(group["Group_R_Crit200"][gid_sorted], dtype=np.float64) * a / h
        coord_ds = fc["IntCoordinates"]
        mass_ds = fm["Masses"]
        hii_ds = fhii["HII_Fraction"]
        circle = unit_circle_mask()

        for sorted_pos, (start, count) in enumerate(zip(offsets, lengths)):
            out_pos = int(order[sorted_pos])
            n_gas[out_pos] = int(count)
            if count <= 0 or start < 0 or not np.isfinite(rvir[sorted_pos]) or rvir[sorted_pos] <= 0.0:
                continue
            stop = int(start + count)
            coords = np.asarray(coord_ds[start:stop], dtype=np.float64) * coord_factor
            mass = np.asarray(mass_ds[start:stop], dtype=np.float64) * mass_unit_msun
            hii = np.clip(np.asarray(hii_ds[start:stop], dtype=np.float64), 0.0, 1.0)
            dr = minimal_image(coords - centers[sorted_pos], box_phys_pkpc)
            dist = np.linalg.norm(dr, axis=1)
            keep = (
                (dist <= rvir[sorted_pos])
                & np.isfinite(mass)
                & (mass > 0.0)
                & np.isfinite(hii)
            )
            n_kept[out_pos] = int(np.count_nonzero(keep))
            if not np.any(keep):
                continue
            neutral_atoms = mass[keep] * MSUN_G * HYDROGEN_MASSFRAC * (1.0 - hii[keep]) / M_PROTON_G
            cf_i, trans_i, hist_i, n_pix_i = halo_column_stats(dr[keep], neutral_atoms, float(rvir[sorted_pos]), circle)
            cf[out_pos] = cf_i
            trans[out_pos] = trans_i
            hist[out_pos] = hist_i
            n_pix[out_pos] = n_pix_i
            if (sorted_pos + 1) % 200 == 0 or sorted_pos + 1 == gid_sorted.size:
                print(f"[NHI] {sorted_pos + 1:,}/{gid_sorted.size:,} halos", flush=True)

    payload: dict[str, np.ndarray | float] = {
        "snap": np.asarray(SNAP, dtype=np.int32),
        "z": np.asarray(table["z"], dtype=np.float64),
        "gid": gid,
        "log_mhalo": np.asarray(table["log_mhalo"], dtype=np.float64),
        "log_mstar": np.asarray(table["log_mstar"], dtype=np.float64),
        "log_ndot": np.asarray(table["log_ndot"], dtype=np.float64),
        "fesc": np.asarray(table["fesc"], dtype=np.float64),
        "cf_tau1": cf,
        "trans_hi": trans,
        "hist_lognhi": hist,
        "n_pix": n_pix,
        "n_gas": n_gas,
        "n_gas_in_rvir": n_kept,
        "logn_edges": LOGN_EDGES,
        "mass_bin": np.asarray(MASS_BIN, dtype=np.float64),
    }
    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)
    return payload


def binned_median(x: np.ndarray, y: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (bins[:-1] + bins[1:])
    med = np.full(centers.size, np.nan)
    lo = np.full_like(med, np.nan)
    hi = np.full_like(med, np.nan)
    for i in range(centers.size):
        sel = np.isfinite(x) & np.isfinite(y) & (x >= bins[i]) & (x < bins[i + 1])
        if np.count_nonzero(sel) >= 10:
            lo[i], med[i], hi[i] = np.nanpercentile(y[sel], [16, 50, 84])
    return centers, lo, med, hi


def pdf_from_hist(hist: np.ndarray) -> np.ndarray:
    summed = np.sum(hist, axis=0)
    width = np.diff(LOGN_EDGES)
    total = np.sum(summed)
    return np.divide(summed, total * width, out=np.zeros_like(summed, dtype=np.float64), where=total > 0.0)


def angular_effective_columns(gid: np.ndarray) -> dict[str, np.ndarray]:
    gid = np.asarray(gid, dtype=np.int64)
    with h5py.File(catalog_path(), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
        order = np.argsort(massive_gid)
        sorted_gid = massive_gid[order]
        loc = np.searchsorted(sorted_gid, gid)
        ok = (loc < sorted_gid.size) & (sorted_gid[np.clip(loc, 0, sorted_gid.size - 1)] == gid)
        if not np.all(ok):
            raise RuntimeError("Could not match all gids to massive angular maps")
        rows = order[loc]
        read_order = np.argsort(rows)
        rows_sorted = rows[read_order]
        maps_sorted = np.asarray(handle["map"][rows_sorted], dtype=np.float64)
        unsort = np.empty_like(read_order)
        unsort[read_order] = np.arange(read_order.size)
        maps = maps_sorted[unsort]

    fmap = np.clip(maps, 1.0e-8, 1.0)
    tau = -np.log(fmap)
    neff = tau / SIGMA_HI_912
    cf_eff = np.mean(tau > 1.0, axis=1)
    trans_eff = np.mean(np.exp(-tau), axis=1)
    log_neff = np.log10(np.clip(neff, 10.0**LOGN_FLOOR, None))
    hist = np.vstack([np.histogram(row, bins=LOGN_EDGES)[0] for row in log_neff]).astype(np.float64)
    return {
        "cf_eff": cf_eff,
        "trans_eff": trans_eff,
        "hist_eff": hist,
    }


def plot_figure(force: bool = False) -> Path:
    setup_style()
    data = build_cache(force=force)
    fesc = np.asarray(data["fesc"], dtype=np.float64)
    gid = np.asarray(data["gid"], dtype=np.int64)
    eff = angular_effective_columns(gid)
    cf = np.asarray(eff["cf_eff"], dtype=np.float64)
    trans = np.asarray(eff["trans_eff"], dtype=np.float64)
    log_mhalo = np.asarray(data["log_mhalo"], dtype=np.float64)
    hist = np.asarray(eff["hist_eff"], dtype=np.float64)
    z = float(np.asarray(data["z"]))

    good = np.isfinite(fesc) & np.isfinite(cf) & np.isfinite(trans)
    q_lo, q_hi = np.nanpercentile(fesc[good], [20, 80])
    low = good & (fesc <= q_lo)
    high = good & (fesc >= q_hi)
    rho_cf = spearmanr(cf[good], fesc[good]).statistic
    rho_trans = spearmanr(trans[good], fesc[good]).statistic

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.05))
    ax0, ax1 = axes
    cmap = plt.get_cmap("viridis")
    norm = mcolors.Normalize(MASS_BIN[0], MASS_BIN[1])

    sc = ax0.scatter(cf[good], fesc[good], c=log_mhalo[good], cmap=cmap, norm=norm, s=8, alpha=0.55, lw=0, rasterized=True)
    bins_cf = np.linspace(0.0, 1.0, 11)
    centers, lo, med, hi = binned_median(cf[good], fesc[good], bins_cf)
    ok = np.isfinite(med)
    ax0.plot(centers[ok], med[ok], color="black", lw=1.35)
    ax0.fill_between(centers[ok], lo[ok], hi[ok], color="black", alpha=0.12, lw=0)
    ax0.set_xlabel(r"$C_f(N_{\rm HI}^{\rm eff}>10^{17.2}{\rm\,cm}^{-2})$")
    ax0.set_ylabel(r"Halo $f_{\rm esc}$")
    ax0.set_xlim(-0.02, 1.02)
    ax0.set_ylim(-0.02, 1.02)
    ax0.text(0.05, 0.08, rf"$\rho_S={rho_cf:.2f}$", transform=ax0.transAxes, fontsize=7.2)

    pdf_low = pdf_from_hist(hist[low])
    pdf_high = pdf_from_hist(hist[high])
    ax1.semilogy(LOGN_CENTERS, np.clip(pdf_low, 1.0e-5, None), color="#1f5fbf", lw=1.45, label=rf"low $f_{{\rm esc}}$ ({np.count_nonzero(low)})")
    ax1.semilogy(LOGN_CENTERS, np.clip(pdf_high, 1.0e-5, None), color="#d9483b", lw=1.45, label=rf"high $f_{{\rm esc}}$ ({np.count_nonzero(high)})")
    ax1.axvline(NHI_TAU1_LOG, color="0.15", lw=0.9, ls="--")
    ax1.text(NHI_TAU1_LOG + 0.08, 0.45, r"$\tau_{912}=1$", rotation=90, va="center", ha="left", fontsize=7.0)
    ax1.set_xlabel(r"$\log N_{\rm HI}^{\rm eff}\;({\rm cm}^{-2})$")
    ax1.set_ylabel(r"$P(\log N_{\rm HI}^{\rm eff})$")
    ax1.set_xlim(13.0, 22.5)
    ax1.set_ylim(1.0e-4, 1.3)
    ax1.legend(loc="upper left", handlelength=1.8)

    for ax in axes:
        ax.grid(True, which="major", color="0.86", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)

    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax0, orientation="horizontal", fraction=0.075, pad=0.22)
    cbar.set_label(r"$\log M_{\rm halo}/M_\odot$")
    cbar.ax.tick_params(labelsize=6.8, direction="in")

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.275, top=0.960, wspace=0.34)

    out = OUT_DIR / "fig15_nhi_covering_fraction_escape.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

    summary = OUT_DIR / "fig15_nhi_covering_fraction_escape_summary.txt"
    lines = [
        "Effective neutral-column covering fraction diagnostic",
        "N_HI_eff = -ln[f_esc(Omega)] / sigma_HI from COLT angular maps",
        f"snap {SNAP:03d}",
        f"z {z:.8f}",
        f"mass_bin_logMhalo {MASS_BIN[0]:.3f} {MASS_BIN[1]:.3f}",
        f"n_halos {int(np.count_nonzero(good))}",
        f"threshold_logNHI {NHI_TAU1_LOG:.3f}",
        f"spearman_cf_fesc {rho_cf:.6f}",
        f"spearman_trans_fesc {rho_trans:.6f}",
        f"low_fesc_cut_p20 {q_lo:.6f}",
        f"high_fesc_cut_p80 {q_hi:.6f}",
        f"median_cf_low_high {np.nanmedian(cf[low]):.6f} {np.nanmedian(cf[high]):.6f}",
        f"median_trans_low_high {np.nanmedian(trans[low]):.6f} {np.nanmedian(trans[high]):.6f}",
    ]
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    print(f"[write] {summary}", flush=True)
    return out


def main() -> None:
    plot_figure(force=False)


if __name__ == "__main__":
    main()
