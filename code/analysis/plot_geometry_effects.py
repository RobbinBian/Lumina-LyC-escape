#!/usr/bin/env python3
"""
Explore which figures best expose ISM/CGM geometry effects on LyC escape.

The analysis deliberately uses dustfree angular maps as the primary geometry
probe, so the x-axis geometry is not itself a dust artefact.  DTM is then used
as a controlled dust-filter comparison.

Outputs:
  geometry_fesc_residual_metrics.png
  geometry_dust_coupling.png
  geometry_phase_plane.png
  geometry_mu_profiles.png
  geometry_effects_summary.txt
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize


CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUT_DIR = "/home/yuanbian/project/LyC/figures/geometry_effects"
os.makedirs(OUT_DIR, exist_ok=True)

CACHE_PATH = os.path.join(OUT_DIR, "geometry_metrics_no086_v1.npz")
SUMMARY_PATH = os.path.join(OUT_DIR, "geometry_effects_summary.txt")

FIG_FESC = os.path.join(OUT_DIR, "geometry_fesc_residual_metrics.png")
FIG_DUST = os.path.join(OUT_DIR, "geometry_dust_coupling.png")
FIG_PLANE = os.path.join(OUT_DIR, "geometry_phase_plane.png")
FIG_MU = os.path.join(OUT_DIR, "geometry_mu_profiles.png")
FIG_BEST = os.path.join(OUT_DIR, "geometry_best_broadness_summary.png")

F_ESC_CLOUD = 0.18
KPC_CM = 3.0856775814671916e21

# Snap048 has only 3 common massive angular maps, so it is not useful here.
SNAPS = [57, 80, 121]
MIN_BIN = 25

REDSHIFT_CMAP = LinearSegmentedColormap.from_list(
    "geometry_z",
    ["#111111", "0.28", "#E69F00", "0.42", "#66A61E", "#009E73", "#0072B2", "#3B7BBF", "#5E3C99"],
)


@dataclass
class SnapMetrics:
    snap: int
    z: float
    gid: np.ndarray
    log_mhalo: np.ndarray
    log_mstar: np.ndarray
    log_sfr: np.ndarray
    log_ndot: np.ndarray
    fesc_df: np.ndarray
    fesc_dtm: np.ndarray
    nesc_df: np.ndarray
    nesc_dtm: np.ndarray
    fesc_resid_df: np.ndarray
    fesc_resid_dtm: np.ndarray
    dust_supp: np.ndarray
    a50_df: np.ndarray
    gini_df: np.ndarray
    top10_df: np.ndarray
    face_edge_df: np.ndarray
    labs_r200_df: np.ndarray
    mu_df: np.ndarray
    mu_dtm: np.ndarray


def catalog_path(snap: int, variant: str) -> str:
    return os.path.join(CAT_DIR, f"ion_{snap:03d}_{variant}.hdf5")


def gini_rows(arr: np.ndarray) -> np.ndarray:
    sorted_arr = np.sort(np.clip(arr, 0.0, None), axis=1)
    total = sorted_arr.sum(axis=1)
    n_pix = arr.shape[1]
    ii = np.arange(1, n_pix + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        gini = (2.0 * (sorted_arr * ii).sum(axis=1) / (n_pix * total)) - (n_pix + 1.0) / n_pix
    return np.where(total > 0, gini, np.nan)


def half_flux_area(arr: np.ndarray) -> np.ndarray:
    sorted_desc = np.sort(np.clip(arr, 0.0, None), axis=1)[:, ::-1]
    total = sorted_desc.sum(axis=1)
    cumsum = np.cumsum(sorted_desc, axis=1)
    hit = cumsum >= 0.5 * total[:, None]
    idx = np.argmax(hit, axis=1) + 1
    return np.where(total > 0, idx / arr.shape[1], np.nan)


def top_fraction(arr: np.ndarray, frac: float = 0.10) -> np.ndarray:
    values = np.clip(arr, 0.0, None)
    n_top = max(1, int(round(values.shape[1] * frac)))
    part = np.partition(values, -n_top, axis=1)[:, -n_top:]
    total = values.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, part.sum(axis=1) / total, np.nan)


def fold_mu(mu: np.ndarray) -> np.ndarray:
    # Input has 100 bins from cos(theta)=-1 to 1. Fold to |cos theta|.
    south = mu[:, :50]
    north = mu[:, 99:49:-1]
    folded = 0.5 * (south + north)
    return folded[:, ::-1]  # edge-on to face-on


def face_edge_ratio(mu: np.ndarray) -> np.ndarray:
    folded = fold_mu(np.clip(mu, 0.0, None))
    edge = np.nanmean(folded[:, :10], axis=1)
    face = np.nanmean(folded[:, -10:], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(edge > 0, face / edge, np.nan)


def running_mass_residual(log_mass: np.ndarray, fesc: np.ndarray) -> np.ndarray:
    logf = np.log10(np.clip(fesc, 1.0e-9, None))
    order = np.argsort(log_mass)
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    sorted_logf = logf[order]
    n = len(order)
    win = max(21, min(701, n // 15 if n >= 600 else n // 3))
    if win % 2 == 0:
        win += 1
    half = win // 2
    med = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        med[i] = np.nanmedian(sorted_logf[lo:hi])
    return logf - med[inv]


def load_snapshot_metrics(snap: int) -> SnapMetrics:
    print(f"[load] snap{snap:03d}", flush=True)
    with h5py.File(catalog_path(snap, "dtm"), "r", rdcc_nbytes=64 * 1024 * 1024) as fd, h5py.File(
        catalog_path(snap, "dustfree"), "r", rdcc_nbytes=64 * 1024 * 1024
    ) as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        mg_d = fd["massive_gid"][:].astype(np.int64) if "massive_gid" in fd else np.array([], dtype=np.int64)
        mg_f = ff["massive_gid"][:].astype(np.int64) if "massive_gid" in ff else np.array([], dtype=np.int64)
        common, idx_d, idx_f = np.intersect1d(mg_d, mg_f, return_indices=True)
        if common.size == 0:
            raise RuntimeError(f"snap{snap:03d}: no common massive angular maps")

        gid_d = fd["gid"][:]
        gid_f = ff["gid"][:]
        main_d = np.searchsorted(gid_d, common)
        main_f = np.searchsorted(gid_f, common)
        ok = (
            (main_d < gid_d.size)
            & (gid_d[main_d] == common)
            & (main_f < gid_f.size)
            & (gid_f[main_f] == common)
        )
        common = common[ok]
        idx_d = idx_d[ok]
        idx_f = idx_f[ok]
        main_d = main_d[ok]
        main_f = main_f[ok]

        mhalo = fd["M_200"][main_d] * mass_unit
        mstar = fd["M_stars"][main_d] * mass_unit
        sfr = fd["SFR_200"][main_d]
        ndot = fd["Ndot_int"][main_d]
        fesc_dtm = F_ESC_CLOUD * fd["f_esc"][main_d]
        fesc_df = F_ESC_CLOUD * ff["f_esc"][main_f]
        l_abs_df = ff["l_abs"][main_f]
        r200_ckpc_h = fd["R_200"][main_d]
        r200_cm = r200_ckpc_h / h / (1.0 + z) * KPC_CM

        map_df = ff["map"][idx_f].astype(np.float32) * F_ESC_CLOUD
        mu_df = ff["mu"][idx_f].astype(np.float32) * F_ESC_CLOUD
        mu_dtm = fd["mu"][idx_d].astype(np.float32) * F_ESC_CLOUD

    valid = (
        (mhalo > 0)
        & (mstar > 0)
        & np.isfinite(ndot)
        & (ndot > 0)
        & np.isfinite(fesc_df)
        & (fesc_df > 0)
        & np.isfinite(fesc_dtm)
    )

    gid = common[valid]
    log_mhalo = np.log10(mhalo[valid])
    log_mstar = np.log10(mstar[valid])
    log_sfr = np.log10(np.clip(sfr[valid], 1.0e-8, None))
    log_ndot = np.log10(ndot[valid])
    fesc_df = np.clip(fesc_df[valid], 0.0, F_ESC_CLOUD)
    fesc_dtm = np.clip(fesc_dtm[valid], 0.0, F_ESC_CLOUD)
    ndot = ndot[valid]
    map_df = map_df[valid]
    mu_df = mu_df[valid]
    mu_dtm = mu_dtm[valid]
    l_abs_df = l_abs_df[valid]
    r200_cm = r200_cm[valid]

    with np.errstate(divide="ignore", invalid="ignore"):
        dust_supp = 1.0 - fesc_dtm / fesc_df
        labs_r200 = l_abs_df / r200_cm
    dust_supp = np.clip(dust_supp, -0.2, 1.0)

    return SnapMetrics(
        snap=snap,
        z=z,
        gid=gid,
        log_mhalo=log_mhalo,
        log_mstar=log_mstar,
        log_sfr=log_sfr,
        log_ndot=log_ndot,
        fesc_df=fesc_df,
        fesc_dtm=fesc_dtm,
        nesc_df=ndot * fesc_df,
        nesc_dtm=ndot * fesc_dtm,
        fesc_resid_df=running_mass_residual(log_mhalo, fesc_df),
        fesc_resid_dtm=running_mass_residual(log_mhalo, np.clip(fesc_dtm, 1.0e-9, None)),
        dust_supp=dust_supp,
        a50_df=half_flux_area(map_df),
        gini_df=gini_rows(map_df),
        top10_df=top_fraction(map_df, 0.10),
        face_edge_df=face_edge_ratio(mu_df),
        labs_r200_df=labs_r200,
        mu_df=mu_df,
        mu_dtm=mu_dtm,
    )


def save_metrics(rows: list[SnapMetrics]) -> None:
    payload: dict[str, np.ndarray] = {}
    for row in rows:
        prefix = f"snap{row.snap:03d}_"
        for key, value in row.__dict__.items():
            if key == "snap":
                payload[prefix + key] = np.array(value, dtype=np.int32)
            elif key == "z":
                payload[prefix + key] = np.array(value, dtype=np.float64)
            else:
                payload[prefix + key] = value
    payload["snaps"] = np.array([row.snap for row in rows], dtype=np.int32)
    np.savez(CACHE_PATH, **payload)
    print(f"[write] {CACHE_PATH}", flush=True)


def load_metrics(rebuild: bool = False) -> list[SnapMetrics]:
    if os.path.exists(CACHE_PATH) and not rebuild:
        print(f"[cache] {CACHE_PATH}", flush=True)
        data = np.load(CACHE_PATH)
        rows = []
        for snap in data["snaps"]:
            prefix = f"snap{int(snap):03d}_"
            rows.append(
                SnapMetrics(
                    snap=int(data[prefix + "snap"]),
                    z=float(data[prefix + "z"]),
                    gid=data[prefix + "gid"],
                    log_mhalo=data[prefix + "log_mhalo"],
                    log_mstar=data[prefix + "log_mstar"],
                    log_sfr=data[prefix + "log_sfr"],
                    log_ndot=data[prefix + "log_ndot"],
                    fesc_df=data[prefix + "fesc_df"],
                    fesc_dtm=data[prefix + "fesc_dtm"],
                    nesc_df=data[prefix + "nesc_df"],
                    nesc_dtm=data[prefix + "nesc_dtm"],
                    fesc_resid_df=data[prefix + "fesc_resid_df"],
                    fesc_resid_dtm=data[prefix + "fesc_resid_dtm"],
                    dust_supp=data[prefix + "dust_supp"],
                    a50_df=data[prefix + "a50_df"],
                    gini_df=data[prefix + "gini_df"],
                    top10_df=data[prefix + "top10_df"],
                    face_edge_df=data[prefix + "face_edge_df"],
                    labs_r200_df=data[prefix + "labs_r200_df"],
                    mu_df=data[prefix + "mu_df"],
                    mu_dtm=data[prefix + "mu_dtm"],
                )
            )
        return rows

    rows = []
    for snap in SNAPS:
        try:
            rows.append(load_snapshot_metrics(snap))
        except Exception as exc:
            print(f"[skip] snap{snap:03d}: {type(exc).__name__}: {exc}", flush=True)
    save_metrics(rows)
    return rows


def binned_percentiles(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = MIN_BIN):
    centers = 0.5 * (edges[:-1] + edges[1:])
    p16 = np.full(centers.size, np.nan)
    med = np.full(centers.size, np.nan)
    p84 = np.full(centers.size, np.nan)
    count = np.zeros(centers.size, dtype=int)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & (x < hi) & np.isfinite(x) & np.isfinite(y)
        count[i] = int(np.count_nonzero(m))
        if count[i] >= min_count:
            p16[i], med[i], p84[i] = np.nanpercentile(y[m], [16, 50, 84])
    return centers, p16, med, p84, count


def z_norm(rows: list[SnapMetrics]) -> Normalize:
    z = np.array([row.z for row in rows])
    return Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z)))


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.0,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 220,
        }
    )


def plot_fesc_residual_metrics(rows: list[SnapMetrics]) -> None:
    metric_defs = [
        ("a50_df", r"$A_{50}$ dustfree", np.linspace(0.32, 0.51, 13), "broad"),
        ("gini_df", "Gini dustfree", np.linspace(0.0, 0.32, 13), "anisotropic"),
        ("labs_r200_df", r"$\ell_{\rm abs}/R_{200}$ dustfree", np.linspace(0.0, 2.5, 14), "longer path"),
        ("face_edge_df", r"face/edge dustfree", np.linspace(0.4, 2.6, 14), "orientation"),
    ]

    fig, axes = plt.subplots(len(metric_defs), len(rows), figsize=(3.0 * len(rows), 9.6), sharey="row")
    if len(rows) == 1:
        axes = axes[:, None]

    for col, row in enumerate(sorted(rows, key=lambda item: item.z)):
        for r, (attr, xlabel, edges, _note) in enumerate(metric_defs):
            ax = axes[r, col]
            x = getattr(row, attr)
            y = row.fesc_resid_df
            if attr == "labs_r200_df":
                x = np.clip(x, edges[0], edges[-1] - 1.0e-6)
            if attr == "face_edge_df":
                x = np.clip(x, edges[0], edges[-1] - 1.0e-6)
            centers, p16, med, p84, count = binned_percentiles(x, y, edges)
            ok = np.isfinite(med)
            ax.axhline(0.0, color="0.55", lw=0.8, ls=":")
            ax.plot(centers[ok], med[ok], color="#2563eb", lw=1.8)
            ax.fill_between(centers[ok], p16[ok], p84[ok], color="#93c5fd", alpha=0.25, lw=0)
            top = row.fesc_resid_df >= np.nanpercentile(row.fesc_resid_df, 90)
            ctrl = row.fesc_resid_df <= np.nanpercentile(row.fesc_resid_df, 10)
            if np.any(top) and np.any(ctrl):
                ax.axvline(np.nanmedian(x[top]), color="#dc2626", lw=1.0, ls="-", alpha=0.9)
                ax.axvline(np.nanmedian(x[ctrl]), color="#64748b", lw=1.0, ls="--", alpha=0.9)
            if r == 0:
                ax.set_title(rf"$z={row.z:.1f}$" + f"\nN={len(row.gid):,}", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$\Delta\log f_{\rm esc}^{\rm dustfree}$" + "\nfixed $M_{\\rm halo}$")
            else:
                ax.set_yticklabels([])
            if r == len(metric_defs) - 1:
                ax.set_xlabel(xlabel)
            else:
                ax.set_xticklabels([])
            ax.set_ylim(-0.42, 0.24)
            ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle("Geometry metrics versus dustfree escape residual", y=1.01, fontsize=13)
    fig.savefig(FIG_FESC, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_FESC}", flush=True)


def plot_dust_coupling(rows: list[SnapMetrics]) -> None:
    fig, axes = plt.subplots(2, len(rows), figsize=(3.1 * len(rows), 6.3), sharey="row")
    if len(rows) == 1:
        axes = axes[:, None]

    for col, row in enumerate(sorted(rows, key=lambda item: item.z)):
        metrics = [
            (row.a50_df, np.linspace(0.32, 0.51, 13), r"$A_{50}^{\rm dustfree}$"),
            (row.gini_df, np.linspace(0.0, 0.32, 13), r"Gini$^{\rm dustfree}$"),
        ]
        for r, (x, edges, xlabel) in enumerate(metrics):
            ax = axes[r, col]
            centers, p16, med, p84, count = binned_percentiles(x, row.dust_supp, edges)
            ok = np.isfinite(med)
            ax.axhline(0.0, color="0.55", lw=0.8, ls=":")
            ax.plot(centers[ok], med[ok], color="#be123c", lw=1.8)
            ax.fill_between(centers[ok], p16[ok], p84[ok], color="#fb7185", alpha=0.20, lw=0)
            if r == 0:
                ax.set_title(rf"$z={row.z:.1f}$", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$1-f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$")
            else:
                ax.set_yticklabels([])
            ax.set_xlabel(xlabel)
            ax.set_ylim(-0.05, 0.65)
            ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle("Does dust preferentially filter certain escape geometries?", y=1.01, fontsize=13)
    fig.savefig(FIG_DUST, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_DUST}", flush=True)


def plot_phase_plane(rows: list[SnapMetrics]) -> None:
    fig, axes = plt.subplots(1, len(rows), figsize=(3.15 * len(rows), 3.6), sharex=True, sharey=True)
    if len(rows) == 1:
        axes = [axes]

    xedges = np.linspace(0.32, 0.51, 16)
    yedges = np.linspace(0.0, 2.2, 16)

    for ax, row in zip(axes, sorted(rows, key=lambda item: item.z)):
        x = np.clip(row.a50_df, xedges[0], xedges[-1] - 1.0e-6)
        y = np.clip(row.labs_r200_df, yedges[0], yedges[-1] - 1.0e-6)
        val = row.fesc_resid_df
        sum_val = np.histogram2d(x, y, bins=[xedges, yedges], weights=val)[0]
        count = np.histogram2d(x, y, bins=[xedges, yedges])[0]
        med_like = np.divide(sum_val, count, out=np.full_like(sum_val, np.nan), where=count >= 8)
        im = ax.imshow(
            med_like.T,
            origin="lower",
            extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
            aspect="auto",
            cmap="coolwarm",
            vmin=-0.25,
            vmax=0.15,
            interpolation="nearest",
        )
        ax.set_title(rf"$z={row.z:.1f}$", fontsize=9.5)
        ax.set_xlabel(r"$A_{50}^{\rm dustfree}$")
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[0].set_ylabel(r"$\ell_{\rm abs}/R_{200}$ dustfree")
    cb = fig.colorbar(im, ax=axes, fraction=0.032, pad=0.02)
    cb.set_label(r"Mean $\Delta\log f_{\rm esc}^{\rm dustfree}$")
    fig.suptitle("Broad escape plus long absorption length phase plane", y=1.02, fontsize=13)
    fig.savefig(FIG_PLANE, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_PLANE}", flush=True)


ABS_MU = 0.01 + np.arange(50) * 0.02


def normalized_folded_mu(mu: np.ndarray) -> np.ndarray:
    prof = fold_mu(mu)
    mean = np.nanmean(prof, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(prof, mean[:, None], out=np.full_like(prof, np.nan), where=mean[:, None] > 0)


def band(arr: np.ndarray):
    return np.nanpercentile(arr, [16, 50, 84], axis=0)


def plot_mu_profiles(rows: list[SnapMetrics]) -> None:
    fig, axes = plt.subplots(len(rows), 2, figsize=(6.6, 2.15 * len(rows)), sharex=True, sharey=True)
    if len(rows) == 1:
        axes = axes[None, :]

    for r, row in enumerate(sorted(rows, key=lambda item: item.z)):
        high = row.fesc_resid_df >= np.nanpercentile(row.fesc_resid_df, 90)
        low = row.fesc_resid_df <= np.nanpercentile(row.fesc_resid_df, 10)
        for col, (label, mu, color) in enumerate(
            [
                ("Dustfree", row.mu_df, "#2563eb"),
                ("DTM", row.mu_dtm, "#be123c"),
            ]
        ):
            ax = axes[r, col]
            prof = normalized_folded_mu(mu)
            for mask, ls, name, alpha in [
                (high, "-", "high residual", 0.18),
                (low, "--", "low residual", 0.10),
            ]:
                if np.count_nonzero(mask) < 3:
                    continue
                p16, med, p84 = band(prof[mask])
                ax.fill_between(ABS_MU, p16, p84, color=color, alpha=alpha, lw=0)
                ax.plot(ABS_MU, med, color=color, ls=ls, lw=1.6, label=name)
            ax.axhline(1.0, color="0.55", lw=0.8, ls=":")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.45, 1.9)
            if r == 0:
                ax.set_title(label, fontsize=10)
            if col == 0:
                ax.set_ylabel(rf"$z={row.z:.1f}$" + "\n" + r"$f_{\rm esc}(|\cos\theta|)/\langle f_{\rm esc}\rangle$")
                if r == 0:
                    ax.legend(fontsize=8, loc="upper left")
            else:
                ax.set_yticklabels([])
            if r == len(rows) - 1:
                ax.set_xlabel(r"$|\cos\theta|$ (0=edge-on, 1=face-on)")
            else:
                ax.set_xticklabels([])
            ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle("Orientation profiles for high/low dustfree fesc residuals", y=1.005, fontsize=13)
    fig.savefig(FIG_MU, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_MU}", flush=True)


def plot_best_broadness_summary(rows: list[SnapMetrics]) -> None:
    """Compact candidate main figure for the geometry result."""
    rows_sorted = sorted(rows, key=lambda item: item.z)
    norm = z_norm(rows_sorted)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.65), constrained_layout=True)
    ax_a50, ax_gini, ax_dust = axes

    for row in rows_sorted:
        color = REDSHIFT_CMAP(norm(row.z))
        min_count = 5 if len(row.gid) < 500 else MIN_BIN

        edges = np.linspace(0.32, 0.505, 13)
        centers, p16, med, p84, _count = binned_percentiles(
            row.a50_df, row.fesc_resid_df, edges, min_count=min_count
        )
        ok = np.isfinite(med)
        if np.any(ok):
            ax_a50.plot(centers[ok], med[ok], color=color, lw=2.0, marker="o", ms=3.3, label=rf"$z={row.z:.1f}$")
            if len(row.gid) >= 500:
                ax_a50.fill_between(centers[ok], p16[ok], p84[ok], color=color, alpha=0.10, lw=0)

        edges = np.linspace(0.0, 0.32, 13)
        centers, p16, med, p84, _count = binned_percentiles(
            row.gini_df, row.fesc_resid_df, edges, min_count=min_count
        )
        ok = np.isfinite(med)
        if np.any(ok):
            ax_gini.plot(centers[ok], med[ok], color=color, lw=2.0, marker="o", ms=3.3, label=rf"$z={row.z:.1f}$")
            if len(row.gid) >= 500:
                ax_gini.fill_between(centers[ok], p16[ok], p84[ok], color=color, alpha=0.10, lw=0)

        # The dust trend is only informative where dust suppression is measurable.
        if row.z <= 7.1:
            edges = np.linspace(0.32, 0.505, 13)
            centers, p16, med, p84, _count = binned_percentiles(
                row.a50_df, row.dust_supp, edges, min_count=min_count
            )
            ok = np.isfinite(med)
            if np.any(ok):
                ax_dust.plot(centers[ok], med[ok], color=color, lw=2.0, marker="o", ms=3.3, label=rf"$z={row.z:.1f}$")
                if len(row.gid) >= 500:
                    ax_dust.fill_between(centers[ok], p16[ok], p84[ok], color=color, alpha=0.10, lw=0)

    for ax in [ax_a50, ax_gini]:
        ax.axhline(0.0, color="0.50", lw=0.8, ls=":")
        ax.set_ylim(-0.36, 0.16)
        ax.set_ylabel(r"$\Delta\log f_{\rm esc}^{\rm dustfree}$ at fixed $M_{\rm halo}$")
    ax_a50.set_xlabel(r"$A_{50}^{\rm dustfree}$  (larger = broader escape)")
    ax_gini.set_xlabel(r"Gini$^{\rm dustfree}$  (larger = narrower escape)")
    ax_a50.set_title("Broad angular escape raises fesc")
    ax_gini.set_title("Narrow angular escape lowers fesc")

    ax_dust.axhline(0.0, color="0.50", lw=0.8, ls=":")
    ax_dust.set_ylim(-0.05, 0.65)
    ax_dust.set_xlabel(r"$A_{50}^{\rm dustfree}$")
    ax_dust.set_ylabel(r"$1-f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$")
    ax_dust.set_title("Dust filters narrow escape more strongly")

    ax_a50.legend(fontsize=8, loc="lower right")
    ax_dust.legend(fontsize=8, loc="upper right")
    fig.savefig(FIG_BEST, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_BEST}", flush=True)


def spearman_like(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(m) < 5:
        return np.nan
    xr = np.argsort(np.argsort(x[m])).astype(np.float64)
    yr = np.argsort(np.argsort(y[m])).astype(np.float64)
    if np.std(xr) == 0 or np.std(yr) == 0:
        return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def write_summary(rows: list[SnapMetrics]) -> None:
    lines = [
        "Geometry effects preliminary summary",
        "=" * 44,
        "",
        "Definitions:",
        "  A50: sky fraction needed to carry 50% of dustfree map flux; larger means broader escape.",
        "  Gini/top10: angular concentration; larger means narrower/more anisotropic escape.",
        "  face/edge: folded mu profile ratio for |cos theta|>0.8 vs <0.2.",
        "  residual: Delta log fesc relative to running median at fixed halo mass.",
        "",
        "snap   z      Nmap   rho(A50,resid)  rho(Gini,resid)  rho(labs/R200,resid)  rho(A50,dust_supp)",
    ]
    for row in sorted(rows, key=lambda item: item.z):
        lines.append(
            f"{row.snap:03d}  {row.z:5.2f}  {len(row.gid):6,d}       "
            f"{spearman_like(row.a50_df, row.fesc_resid_df):7.3f}          "
            f"{spearman_like(row.gini_df, row.fesc_resid_df):7.3f}             "
            f"{spearman_like(row.labs_r200_df, row.fesc_resid_df):7.3f}             "
            f"{spearman_like(row.a50_df, row.dust_supp):7.3f}"
        )

        high = row.fesc_resid_df >= np.nanpercentile(row.fesc_resid_df, 90)
        low = row.fesc_resid_df <= np.nanpercentile(row.fesc_resid_df, 10)
        lines.append(
            f"      high/low residual medians: "
            f"A50={np.nanmedian(row.a50_df[high]):.3f}/{np.nanmedian(row.a50_df[low]):.3f}, "
            f"Gini={np.nanmedian(row.gini_df[high]):.3f}/{np.nanmedian(row.gini_df[low]):.3f}, "
            f"labs/R200={np.nanmedian(row.labs_r200_df[high]):.3f}/{np.nanmedian(row.labs_r200_df[low]):.3f}, "
            f"dust_supp={np.nanmedian(row.dust_supp[high]):.3f}/{np.nanmedian(row.dust_supp[low]):.3f}"
        )

    with open(SUMMARY_PATH, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {SUMMARY_PATH}", flush=True)


def main() -> None:
    setup_style()
    rows = load_metrics(rebuild=False)
    if not rows:
        raise RuntimeError("No geometry metrics available")
    plot_fesc_residual_metrics(rows)
    plot_dust_coupling(rows)
    plot_phase_plane(rows)
    plot_mu_profiles(rows)
    plot_best_broadness_summary(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
