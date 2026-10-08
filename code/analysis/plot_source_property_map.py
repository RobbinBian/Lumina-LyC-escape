#!/usr/bin/env python3
"""Exploratory matched-quartile diagnostic, no longer used in the manuscript.

The figure avoids fitting a single power law to visibly curved relations.
Within each 0.25-dex halo-mass cell it compares the median escape fraction
of the upper and lower property quartiles.  A second row reweights the two
quartiles to the same joint distribution of halo mass and intrinsic photon
rate, exposing associations that are not inherited from either variable.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from plot_source_property_slopes import load_all

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

M_EDGES = np.arange(9.0, 12.25 + 1.0e-9, 0.25)
MIN_HALOS = 2000
MIN_QUARTILE = 300
MIN_STRATUM = 8
MIN_MATCHED = 200
N_MASS_STRATA = 4
N_NDOT_STRATA = 6
LOG_RATIO_LIMIT = np.log10(2.0)

PROPS = (
    ("r_src", r"$r_{\rm src}\,/\,R_{200}$", 1),
    ("age_ndot", r"$\langle {\rm age}\rangle_{\dot N}$", 1),
    ("neff", r"$n_{\rm eff,src}$", 10),
)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cutoff = 0.5 * weights.sum()
    return float(values[np.searchsorted(np.cumsum(weights), cutoff, side="left")])


def log_median_ratio(high: np.ndarray, low: np.ndarray) -> float:
    med_high = np.median(high)
    med_low = np.median(low)
    if med_high <= 0.0 or med_low <= 0.0:
        return np.nan
    return float(np.log10(med_high / med_low))


def matched_log_ratio(logm: np.ndarray, log_ndot: np.ndarray,
                      fesc: np.ndarray, is_high: np.ndarray,
                      is_low: np.ndarray) -> float:
    """Coarsened exact reweighting in mass and intrinsic photon rate."""
    m_edges = np.linspace(logm.min(), logm.max(), N_MASS_STRATA + 1)
    n_edges = np.unique(np.quantile(log_ndot, np.linspace(0.0, 1.0,
                                                          N_NDOT_STRATA + 1)))
    if n_edges.size < 3:
        return np.nan
    m_bin = np.clip(np.digitize(logm, m_edges[1:-1]), 0, N_MASS_STRATA - 1)
    n_bin = np.clip(np.digitize(log_ndot, n_edges[1:-1]), 0, n_edges.size - 2)
    stratum = m_bin * (n_edges.size - 1) + n_bin

    high_indices = []
    low_indices = []
    high_weights = []
    low_weights = []
    common_total = 0
    for cell in np.unique(stratum):
        hi = np.flatnonzero(is_high & (stratum == cell))
        lo = np.flatnonzero(is_low & (stratum == cell))
        if hi.size < MIN_STRATUM or lo.size < MIN_STRATUM:
            continue
        common = min(hi.size, lo.size)
        common_total += common
        high_indices.append(hi)
        low_indices.append(lo)
        high_weights.append(np.full(hi.size, common / hi.size))
        low_weights.append(np.full(lo.size, common / lo.size))
    if common_total < MIN_MATCHED:
        return np.nan

    hi = np.concatenate(high_indices)
    lo = np.concatenate(low_indices)
    wh = np.concatenate(high_weights)
    wl = np.concatenate(low_weights)
    med_high = weighted_median(fesc[hi], wh)
    med_low = weighted_median(fesc[lo], wl)
    if med_high <= 0.0 or med_low <= 0.0:
        return np.nan
    return float(np.log10(med_high / med_low))


def property_contrasts(d: dict[str, np.ndarray], key: str, min_stars: int,
                       indices: np.ndarray) -> tuple[float, float]:
    q = d[key][indices]
    fesc = d["fesc"][indices]
    logm = d["logm"][indices]
    ndot = d["ndot"][indices]
    n_star = d["n_star"][indices]
    valid = ((n_star >= min_stars) & np.isfinite(q) & (q > 0.0)
             & np.isfinite(fesc) & (fesc >= 0.0)
             & np.isfinite(ndot) & (ndot > 0.0))
    if np.count_nonzero(valid) < MIN_HALOS:
        return np.nan, np.nan

    q = q[valid]
    fesc = fesc[valid]
    logm = logm[valid]
    log_ndot = np.log10(ndot[valid])
    q25, q75 = np.quantile(q, [0.25, 0.75])
    if q25 >= q75:
        return np.nan, np.nan
    is_low = q <= q25
    is_high = q >= q75
    if min(is_low.sum(), is_high.sum()) < MIN_QUARTILE:
        return np.nan, np.nan

    raw = log_median_ratio(fesc[is_high], fesc[is_low])
    matched = matched_log_ratio(logm, log_ndot, fesc, is_high, is_low)
    return raw, matched


def redshift_edges(zs: np.ndarray) -> np.ndarray:
    mid = 0.5 * (zs[1:] + zs[:-1])
    return np.concatenate([[zs[0] - (mid[0] - zs[0])], mid,
                           [zs[-1] + (zs[-1] - mid[-1])]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    data = load_all()
    zs = np.array(sorted(data))
    n_mass = M_EDGES.size - 1
    grids = {key: [np.full((n_mass, zs.size), np.nan),
                   np.full((n_mass, zs.size), np.nan)] for key, *_ in PROPS}

    for j, z in enumerate(zs):
        d = data[z]
        mass_bin = np.digitize(d["logm"], M_EDGES) - 1
        for i in range(n_mass):
            indices = np.flatnonzero(mass_bin == i)
            if indices.size < MIN_HALOS:
                continue
            for key, _label, min_stars in PROPS:
                raw, matched = property_contrasts(d, key, min_stars, indices)
                grids[key][0][i, j] = raw
                grids[key][1][i, j] = matched
        print(f"  z={z:.2f} done", flush=True)

    norm = TwoSlopeNorm(vmin=-LOG_RATIO_LIMIT, vcenter=0.0,
                        vmax=LOG_RATIO_LIMIT)
    z_edge = redshift_edges(zs)
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.55), sharex=True,
                             sharey=True, gridspec_kw={"hspace": 0.08,
                                                      "wspace": 0.08})
    mesh = None
    for col, (key, label, _min_stars) in enumerate(PROPS):
        for row in range(2):
            ax = axes[row, col]
            ax.set_facecolor("0.88")
            mesh = ax.pcolormesh(z_edge, M_EDGES,
                                 np.ma.masked_invalid(grids[key][row]),
                                 cmap="RdBu_r", norm=norm, shading="flat",
                                 rasterized=True)
            ax.tick_params(which="both", direction="in", top=True, right=True,
                           labelsize=7.5)
            if row == 0:
                ax.set_title(label, fontsize=9.0, pad=4.0)
            if row == 1:
                ax.set_xlabel("Redshift", fontsize=8.5)
            if col == 0:
                ax.set_ylabel(r"$\log_{10}(M_{200}\,/\,M_\odot)$", fontsize=8.5)
    axes[0, 0].set_xlim(z_edge[-1], z_edge[0])
    axes[0, 0].set_ylim(M_EDGES[0], M_EDGES[-1])
    axes[0, 0].set_yticks(np.arange(9.0, 12.26, 0.5))

    fig.text(0.018, 0.705, "Within mass cells", rotation=90, ha="center",
             va="center", fontsize=8.0, color="0.25")
    fig.text(0.018, 0.285, r"Matched in $M_{200}$ and $\dot N_{\rm int}$",
             rotation=90, ha="center", va="center", fontsize=8.0,
             color="0.25")
    fig.subplots_adjust(left=0.115, right=0.87, bottom=0.105, top=0.94)
    cax = fig.add_axes([0.895, 0.105, 0.018, 0.835])
    cb = fig.colorbar(mesh, cax=cax, extend="both")
    ticks = np.log10([0.5, 0.7, 1.0, 1.4, 2.0])
    cb.set_ticks(ticks)
    cb.set_ticklabels(["0.5", "0.7", "1", "1.4", "2"])
    cb.set_label(r"$\mathrm{median}(f_{\rm esc}\mid q\geq Q_{75})\,/\,"
                 r"\mathrm{median}(f_{\rm esc}\mid q\leq Q_{25})$",
                 fontsize=8.0, labelpad=5.0)
    cb.ax.tick_params(labelsize=7.2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_source_property_map"
    np.savez_compressed(out.with_suffix(".npz"), redshift=zs,
                        mass_edges=M_EDGES,
                        **{f"{key}_{name}": grids[key][row]
                           for key, *_ in PROPS
                           for row, name in enumerate(("raw", "matched"))})
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print("\nupper/lower-quartile median f_esc ratios (raw, matched)")
    for target_z in (8.0, 5.99, 4.75):
        j = int(np.argmin(np.abs(zs - target_z)))
        for target_m in (9.125, 10.125, 11.125):
            i = int(np.searchsorted(M_EDGES, target_m) - 1)
            values = []
            for key, _label, _min_stars in PROPS:
                raw, matched = grids[key][0][i, j], grids[key][1][i, j]
                values.append(f"{key}={10**raw:.2f},{10**matched:.2f}")
            print(f"  z={zs[j]:.2f} logM={M_EDGES[i]:.2f}-{M_EDGES[i+1]:.2f}: "
                  + "  ".join(values))


if __name__ == "__main__":
    main()
