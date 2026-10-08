#!/usr/bin/env python3
"""
Fixed-mass LyC escape outlier anatomy.

Select low/median/high escape-fraction halos within a narrow halo-mass bin and
compare independent diagnostics: angular anisotropy, viewing-angle profiles,
spectral escape, absorption distance, radial emission structure, and dust
suppression.
"""

from __future__ import annotations

from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.cm import ScalarMappable

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CAT_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SNAP = 121
F_ESC_CLOUD = 0.18
NSIDE = 10
KPC_CM = 3.0856775814913673e21
MASS_BIN = (11.80, 12.00)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 8.3,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.78,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(variant: str) -> Path:
    return CAT_DIR / f"ion_{SNAP:03d}_{variant}.hdf5"


def ring_pixel_centers(nside: int) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = [], []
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


LON, LAT = ring_pixel_centers(NSIDE)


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
        raise RuntimeError("Could not match massive gids")
    return idx


def load_variant(variant: str) -> dict[str, np.ndarray | float]:
    path = catalog_path(variant)
    print(f"[read] {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        idx = scalar_indices_for_massive(handle)
        return {
            "z": z,
            "h": h,
            "gid": np.asarray(handle["massive_gid"][:], dtype=np.int64),
            "idx": idx,
            "mhalo": np.asarray(handle["M_200"][idx], dtype=np.float64) * mass_unit,
            "sfr": np.asarray(handle["SFR_200"][idx], dtype=np.float64),
            "r200_pkpc": np.asarray(handle["R_200"][idx], dtype=np.float64) / h / (1.0 + z),
            "f_abs": np.asarray(handle["f_abs"][idx], dtype=np.float64),
            "f_hi": np.asarray(handle["f_HI"][idx], dtype=np.float64),
            "f_hei": np.asarray(handle["f_HeI"][idx], dtype=np.float64),
            "f_heii": np.asarray(handle["f_HeII"][idx], dtype=np.float64),
            "map": np.asarray(handle["map"][:], dtype=np.float32) * F_ESC_CLOUD,
            "mu": np.asarray(handle["mu"][:], dtype=np.float32) * F_ESC_CLOUD,
            "radial_avg": np.asarray(handle["radial_avg"][:], dtype=np.float32),
            "bin_edges_ev": np.asarray(handle["bin_edges_eV"][:], dtype=np.float64),
            "bin_ndot": np.asarray(handle["bin_Ndot"][:], dtype=np.float64),
            "bin_fesc": np.asarray(handle["bin_f_esc"][:], dtype=np.float64) * F_ESC_CLOUD,
            "bin_labs": np.asarray(handle["bin_l_abs"][:], dtype=np.float64),
        }


def match_dustfree(dtm: dict[str, np.ndarray | float], df: dict[str, np.ndarray | float]) -> np.ndarray:
    gid_d = np.asarray(dtm["gid"])
    gid_f = np.asarray(df["gid"])
    order = np.argsort(gid_f)
    pos = np.searchsorted(gid_f[order], gid_d)
    ok = (pos < gid_f.size) & (gid_f[order[np.minimum(pos, gid_f.size - 1)]] == gid_d)
    out = np.full(gid_d.size, -1, dtype=np.int64)
    out[ok] = order[pos[ok]]
    return out


def pick_outliers(dtm: dict[str, np.ndarray | float], df_rows: np.ndarray) -> np.ndarray:
    logm = np.log10(np.asarray(dtm["mhalo"]))
    fesc = np.asarray(dtm["map"]).mean(axis=1)
    ok = (df_rows >= 0) & (logm >= MASS_BIN[0]) & (logm < MASS_BIN[1]) & np.isfinite(fesc) & (fesc > 0)
    pool = np.flatnonzero(ok)
    if pool.size < 6:
        raise RuntimeError("Not enough halos in selected mass bin")
    qs = np.quantile(fesc[pool], [0.03, 0.18, 0.50, 0.82, 0.97])
    chosen = []
    for q in qs:
        order = np.argsort(np.abs(fesc[pool] - q))
        for pos in order:
            idx = int(pool[pos])
            if idx not in chosen:
                chosen.append(idx)
                break
    return np.asarray(chosen, dtype=np.int64)


def angular_stats(map_arr: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(map_arr))
    sigma_norm = float(np.std(map_arr) / mean) if mean > 0 else np.nan
    top10 = float(np.mean(np.sort(map_arr)[-120:]) / mean) if mean > 0 else np.nan
    return mean, sigma_norm, top10


def radial_norm_profile(profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.linspace(0.0, 1.5, profile.size, endpoint=False) + 0.75 / profile.size
    p = np.clip(profile.astype(float), 0.0, None)
    med = np.nanmedian(p[p > 0]) if np.any(p > 0) else 1.0
    return r, p / med


def draw_moll(ax: plt.Axes, values: np.ndarray) -> None:
    ax.scatter(
        LON,
        LAT,
        c=100.0 * values,
        s=9.0,
        marker="s",
        cmap="inferno",
        norm=Normalize(0.0, 18.0),
        linewidths=0,
        rasterized=True,
    )
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(False)


def main() -> None:
    setup_style()
    dtm = load_variant("dtm")
    df = load_variant("dustfree")
    df_rows = match_dustfree(dtm, df)
    chosen = pick_outliers(dtm, df_rows)
    labels = ["low", "mid-low", "median", "mid-high", "high"]

    logm = np.log10(np.asarray(dtm["mhalo"]))
    fesc_all = np.asarray(dtm["map"]).mean(axis=1)
    z = float(dtm["z"])
    edges_ev = np.asarray(dtm["bin_edges_ev"])
    ecent = np.sqrt(edges_ev[:-1] * edges_ev[1:])
    evalid = (ecent >= 13.6) & (ecent <= 80.0)
    mu_cent = np.linspace(0.005, 0.995, np.asarray(dtm["mu"]).shape[1])

    fig = plt.figure(figsize=(10.6, 9.7))
    gs = fig.add_gridspec(
        len(chosen) + 1,
        5,
        height_ratios=[1.55] + [1.0] * len(chosen),
        left=0.07,
        right=0.975,
        top=0.955,
        bottom=0.06,
        hspace=0.34,
        wspace=0.30,
    )

    ax0 = fig.add_subplot(gs[0, :])
    valid = np.isfinite(logm) & np.isfinite(fesc_all) & (fesc_all > 0)
    hb = ax0.hexbin(logm[valid], fesc_all[valid], gridsize=62, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    mb = np.linspace(MASS_BIN[0], MASS_BIN[1], 2)
    ax0.axvspan(*MASS_BIN, color="#d94801", alpha=0.08, lw=0)
    ax0.plot(mb, [np.nanmedian(fesc_all[(logm >= MASS_BIN[0]) & (logm < MASS_BIN[1])])] * 2, color="#d94801", lw=0.9)
    colors = plt.cm.plasma(np.linspace(0.10, 0.92, len(chosen)))
    for i, idx in enumerate(chosen):
        ax0.scatter(logm[idx], fesc_all[idx], s=48, facecolor="none", edgecolor=colors[i], lw=1.45, zorder=5)
        ax0.text(logm[idx] + 0.015, fesc_all[idx] * 1.05, chr(65 + i), color=colors[i], weight="bold")
    ax0.set_yscale("log")
    ax0.set_xlim(11.15, 12.65)
    ax0.set_ylim(0.012, 0.19)
    ax0.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")
    ax0.set_ylabel(r"$\langle f_{\rm esc,LyC}(\Omega)\rangle$")
    ax0.text(0.015, 0.94, rf"$z={z:.2f}$; selected at fixed mass $10^{{{MASS_BIN[0]:.1f}-{MASS_BIN[1]:.1f}}}M_\odot$", transform=ax0.transAxes, va="top")
    cb0 = fig.colorbar(hb, ax=ax0, pad=0.01, fraction=0.042)
    cb0.set_label("halo count")

    col_titles = [
        r"$f_{\rm esc}(\Omega)$",
        r"$f_{\rm esc}(\mu)$",
        r"$f_{\rm esc}(E)$",
        r"$\ell_{\rm abs}(E)/R_{200}$",
        r"radial profile",
    ]

    for row, idx in enumerate(chosen, start=1):
        df_idx = int(df_rows[idx])
        mean, aniso, top10 = angular_stats(np.asarray(dtm["map"])[idx])
        mean_df = float(np.mean(np.asarray(df["map"])[df_idx]))
        dust_supp = mean / mean_df if mean_df > 0 else np.nan

        ax = fig.add_subplot(gs[row, 0], projection="mollweide")
        draw_moll(ax, np.asarray(dtm["map"])[idx])
        if row == 1:
            ax.set_title(col_titles[0])
        ax.text(
            -0.16,
            0.50,
            f"{chr(64 + row)} {labels[row-1]}\n"
            rf"$f_{{esc}}={mean:.3f}$" + "\n"
            rf"$\sigma/\mu={aniso:.2f}$" + "\n"
            rf"$f_{{dust}}={dust_supp:.2f}$",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=6.7,
        )

        ax = fig.add_subplot(gs[row, 1])
        ax.plot(mu_cent, np.asarray(dtm["mu"])[idx], color=colors[row - 1], lw=1.15, label="DTM")
        ax.plot(mu_cent, np.asarray(df["mu"])[df_idx], color="0.2", lw=0.9, ls="--", label="dust-free")
        ax.axhline(mean, color=colors[row - 1], lw=0.6, alpha=0.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.19)
        if row == 1:
            ax.set_title(col_titles[1])
            ax.legend(loc="upper right", frameon=False, fontsize=5.8)
        if row == len(chosen):
            ax.set_xlabel(r"$\mu=\cos\theta$")
        ax.set_ylabel(r"$f_{\rm esc}$")

        ax = fig.add_subplot(gs[row, 2])
        ax.plot(ecent[evalid], np.asarray(dtm["bin_fesc"])[idx, evalid], color=colors[row - 1], lw=1.15)
        ax.plot(ecent[evalid], np.asarray(df["bin_fesc"])[df_idx, evalid], color="0.2", lw=0.9, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([15, 30, 60])
        ax.set_xticklabels(["15", "30", "60"])
        ax.set_ylim(0, 0.22)
        if row == 1:
            ax.set_title(col_titles[2])
        if row == len(chosen):
            ax.set_xlabel(r"$E\ [{\rm eV}]$")
        ax.set_ylabel(r"$f_{\rm esc}$")

        ax = fig.add_subplot(gs[row, 3])
        r200_cm = float(np.asarray(dtm["r200_pkpc"])[idx] * KPC_CM)
        labs = np.asarray(dtm["bin_labs"])[idx] / r200_cm
        labs_df = np.asarray(df["bin_labs"])[df_idx] / r200_cm
        ax.plot(ecent[evalid], np.clip(labs[evalid], 1.0e-3, 1.0e2), color=colors[row - 1], lw=1.15)
        ax.plot(ecent[evalid], np.clip(labs_df[evalid], 1.0e-3, 1.0e2), color="0.2", lw=0.9, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([15, 30, 60])
        ax.set_xticklabels(["15", "30", "60"])
        ax.set_yscale("log")
        ax.set_ylim(1.0e-2, 5.0e1)
        if row == 1:
            ax.set_title(col_titles[3])
        if row == len(chosen):
            ax.set_xlabel(r"$E\ [{\rm eV}]$")
        ax.set_ylabel(r"$\ell/R_{200}$")

        ax = fig.add_subplot(gs[row, 4])
        r, prof = radial_norm_profile(np.asarray(dtm["radial_avg"])[idx])
        rdf, prof_df = radial_norm_profile(np.asarray(df["radial_avg"])[df_idx])
        ax.plot(r, prof, color=colors[row - 1], lw=1.15)
        ax.plot(rdf, prof_df, color="0.2", lw=0.9, ls="--")
        ax.set_yscale("log")
        ax.set_xlim(0, 1.5)
        ax.set_ylim(1.0e-2, 1.0e3)
        if row == 1:
            ax.set_title(col_titles[4])
        if row == len(chosen):
            ax.set_xlabel(r"$R/R_{200}$")
        ax.set_ylabel(r"$I/\widetilde{I}$")

    cax = fig.add_axes([0.092, 0.027, 0.17, 0.012])
    sm = ScalarMappable(norm=Normalize(0.0, 18.0), cmap="inferno")
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(r"map $f_{\rm esc}$ (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2)

    out = OUT_DIR / f"fixed_mass_escape_outlier_anatomy_snap{SNAP:03d}.png"
    pdf = out.with_suffix(".pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out}", flush=True)


if __name__ == "__main__":
    main()
