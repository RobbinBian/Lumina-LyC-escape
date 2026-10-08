#!/usr/bin/env python3
"""
Simple LyC escape residual diagnostics.

The goal is deliberately modest: make easy-to-read scatter plots where the
y-axis is an escape-fraction residual after controlling for either halo mass or
SFR, and the x-axis is one independent diagnostic dimension.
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CAT_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "simple_residual_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SNAP = 121
F_ESC_CLOUD = 0.18
KPC_CM = 3.0856775814913673e21
HEI_EDGE_EV = 24.59
CACHE = CACHE_DIR / f"simple_residual_metrics_snap{SNAP:03d}_v1.npz"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.3,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.linewidth": 0.8,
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
        raise RuntimeError("Could not match all massive_gid rows")
    return idx


def match_rows(gid_left: np.ndarray, gid_right: np.ndarray) -> np.ndarray:
    order = np.argsort(gid_right)
    sorted_gid = gid_right[order]
    pos = np.searchsorted(sorted_gid, gid_left)
    ok = (pos < sorted_gid.size) & (sorted_gid[np.minimum(pos, sorted_gid.size - 1)] == gid_left)
    out = np.full(gid_left.size, -1, dtype=np.int64)
    out[ok] = order[pos[ok]]
    return out


def radial_r50(radial_avg: np.ndarray) -> np.ndarray:
    prof = np.clip(np.asarray(radial_avg, dtype=np.float64), 0.0, None)
    nbin = prof.shape[1]
    edges = np.linspace(0.0, 1.5, nbin + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    annulus = edges[1:] ** 2 - edges[:-1] ** 2
    flux = prof * annulus[None, :]
    total = np.sum(flux, axis=1)
    cdf = np.cumsum(flux, axis=1)
    out = np.full(prof.shape[0], np.nan)
    for i in range(prof.shape[0]):
        if total[i] > 0.0 and np.isfinite(total[i]):
            out[i] = np.interp(0.5, cdf[i] / total[i], centers)
    return out


def build_cache() -> dict[str, np.ndarray]:
    print("[read] DTM and dust-free massive-halo diagnostics", flush=True)
    with h5py.File(catalog_path("dtm"), "r", rdcc_nbytes=256 * 1024 * 1024) as fd, h5py.File(
        catalog_path("dustfree"), "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        idx_d = scalar_indices_for_massive(fd)
        idx_f = scalar_indices_for_massive(ff)
        gid_d = np.asarray(fd["massive_gid"], dtype=np.int64)
        gid_f = np.asarray(ff["massive_gid"], dtype=np.int64)
        row_f = match_rows(gid_d, gid_f)
        matched = row_f >= 0

        map_d = np.asarray(fd["map"], dtype=np.float32) * F_ESC_CLOUD
        map_f = np.asarray(ff["map"], dtype=np.float32) * F_ESC_CLOUD
        mean_fesc = map_d.mean(axis=1)
        mean_fesc_df = np.full(gid_d.size, np.nan)
        mean_fesc_df[matched] = map_f[row_f[matched]].mean(axis=1)
        anisotropy = np.divide(map_d.std(axis=1), mean_fesc, out=np.full_like(mean_fesc, np.nan), where=mean_fesc > 0)

        edges = np.asarray(fd["bin_edges_eV"], dtype=np.float64)
        hard = edges[:-1] >= HEI_EDGE_EV
        ndot = np.asarray(fd["bin_Ndot"], dtype=np.float64)
        fesc_bin = np.clip(np.asarray(fd["bin_f_esc"], dtype=np.float64), 0.0, None) * F_ESC_CLOUD
        nesc = ndot * fesc_bin
        int_hard_frac = np.divide(ndot[:, hard].sum(axis=1), ndot.sum(axis=1), out=np.full(gid_d.size, np.nan), where=ndot.sum(axis=1) > 0)
        esc_hard_frac = np.divide(nesc[:, hard].sum(axis=1), nesc.sum(axis=1), out=np.full(gid_d.size, np.nan), where=nesc.sum(axis=1) > 0)
        hardness_boost = np.divide(esc_hard_frac, int_hard_frac, out=np.full(gid_d.size, np.nan), where=int_hard_frac > 0)

        labs = np.asarray(fd["bin_l_abs"], dtype=np.float64)
        r200_pkpc = np.asarray(fd["R_200"][idx_d], dtype=np.float64) / h / (1.0 + z)
        r200_cm = r200_pkpc * KPC_CM
        labs_r200 = np.divide(labs, r200_cm[:, None], out=np.full_like(labs, np.nan), where=r200_cm[:, None] > 0)
        labs_hi = np.nanmean(labs_r200[:, hard], axis=1)

        payload = {
            "z": np.asarray(z),
            "gid": gid_d,
            "log_mhalo": np.log10(np.asarray(fd["M_200"][idx_d], dtype=np.float64) * mass_unit),
            "log_sfr": np.log10(np.clip(np.asarray(fd["SFR_200"][idx_d], dtype=np.float64), 1.0e-6, None)),
            "log_fesc": np.log10(np.clip(mean_fesc, 1.0e-5, None)),
            "anisotropy": anisotropy,
            "hardness_boost": hardness_boost,
            "radial_r50": radial_r50(np.asarray(fd["radial_avg"], dtype=np.float32)),
            "dust_suppression": np.divide(mean_fesc, mean_fesc_df, out=np.full(gid_d.size, np.nan), where=mean_fesc_df > 0),
            "labs_hi_r200": labs_hi,
            "f_HI": np.asarray(fd["f_HI"][idx_d], dtype=np.float64),
            "f_He": np.asarray(fd["f_HeI"][idx_d], dtype=np.float64) + np.asarray(fd["f_HeII"][idx_d], dtype=np.float64),
            "f_abs": np.asarray(fd["f_abs"][idx_d], dtype=np.float64),
        }

    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[cache] {CACHE}", flush=True)
    return payload


def load_metrics(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        with np.load(CACHE, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    return build_cache()


def residual(y: np.ndarray, control: np.ndarray, bins: np.ndarray, min_count: int = 80) -> np.ndarray:
    out = np.full(y.size, np.nan)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (control >= lo) & (control < hi) & np.isfinite(y)
        if np.count_nonzero(m) >= min_count:
            out[m] = y[m] - np.nanmedian(y[m])
    return out


def rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    good = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(good) < 10:
        return np.nan
    xr = np.argsort(np.argsort(x[good])).astype(float)
    yr = np.argsort(np.argsort(y[good])).astype(float)
    return float(np.corrcoef(xr, yr)[0, 1])


def binned_median(x: np.ndarray, y: np.ndarray, nbins: int = 12) -> tuple[np.ndarray, np.ndarray]:
    good = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(good) < nbins * 5:
        return np.array([]), np.array([])
    edges = np.nanquantile(x[good], np.linspace(0.0, 1.0, nbins + 1))
    edges = np.unique(edges)
    cx, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = good & (x >= lo) & (x <= hi)
        if np.count_nonzero(m) >= 20:
            cx.append(np.nanmedian(x[m]))
            med.append(np.nanmedian(y[m]))
    return np.asarray(cx), np.asarray(med)


def plot_panel(ax: plt.Axes, x: np.ndarray, y: np.ndarray, xlabel: str, xlog: bool = False) -> None:
    good = np.isfinite(x) & np.isfinite(y)
    if xlog:
        good &= x > 0
        xp = np.log10(x)
        xlabel = r"$\log_{10}$ " + xlabel
    else:
        xp = x
    rng = np.random.default_rng(12345)
    idx = np.flatnonzero(good)
    if idx.size > 7000:
        idx = rng.choice(idx, size=7000, replace=False)
    ax.scatter(xp[idx], y[idx], s=3.0, c="0.15", alpha=0.14, lw=0, rasterized=True)
    cx, med = binned_median(xp[good], y[good])
    if cx.size:
        ax.plot(cx, med, color="#d94801", lw=1.45)
    ax.axhline(0.0, color="0.35", lw=0.7, ls=":")
    rho = rank_corr(xp[good], y[good])
    ax.text(0.05, 0.92, rf"$\rho_s={rho:.2f}$", transform=ax.transAxes, ha="left", va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\Delta\log_{10} f_{\rm esc}$")


def make_residual_figure(data: dict[str, np.ndarray], control_key: str, control_label: str, out_stem: str) -> Path:
    y = residual(
        np.asarray(data["log_fesc"]),
        np.asarray(data[control_key]),
        np.linspace(np.nanpercentile(data[control_key], 1), np.nanpercentile(data[control_key], 99), 24),
    )
    panels = [
        ("anisotropy", r"$\sigma[f_{\rm esc}(\Omega)]/\langle f_{\rm esc}\rangle$", False),
        ("hardness_boost", r"hardness boost", True),
        ("radial_r50", r"$R_{50}/R_{200}$", False),
        ("dust_suppression", r"$f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$", False),
        ("labs_hi_r200", r"$\langle \ell_{\rm abs}\rangle_{\rm hard}/R_{200}$", True),
        ("f_HI", r"$f_{\rm HI,abs}$", False),
    ]

    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(8.7, 5.2), sharey=True)
    for ax, (key, label, xlog) in zip(axes.ravel(), panels):
        plot_panel(ax, np.asarray(data[key]), y, label, xlog=xlog)
    z = float(np.asarray(data["z"]))
    fig.suptitle(rf"Simple residual diagnostics at $z={z:.2f}$, controlling for {control_label}", y=0.995, fontsize=9.6)
    fig.tight_layout(pad=0.9)
    out = OUT_DIR / f"{out_stem}_snap{SNAP:03d}.png"
    pdf = out.with_suffix(".pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out}", flush=True)
    return out


def make_absorption_figure(data: dict[str, np.ndarray]) -> Path:
    logf = np.asarray(data["log_fesc"])
    q = np.nanquantile(logf[np.isfinite(logf)], np.linspace(0.0, 1.0, 6))
    centers, hi, he, esc = [], [], [], []
    for lo, hi_edge in zip(q[:-1], q[1:]):
        m = (logf >= lo) & (logf <= hi_edge)
        if np.count_nonzero(m) < 20:
            continue
        centers.append(np.nanmedian(logf[m]))
        hi.append(np.nanmedian(np.asarray(data["f_HI"])[m]))
        he.append(np.nanmedian(np.asarray(data["f_He"])[m]))
        esc.append(np.nanmedian(10.0 ** logf[m]))
    centers = np.asarray(centers)
    hi = np.asarray(hi)
    he = np.asarray(he)
    esc = np.asarray(esc)
    other_abs = np.clip(1.0 - hi - he - esc, 0.0, 1.0)

    setup_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    width = 0.14
    x = np.arange(centers.size)
    ax.bar(x, esc, width=0.75, color="#2ca25f", label="escaped")
    ax.bar(x, hi, bottom=esc, width=0.75, color="#3182bd", label="HI absorbed")
    ax.bar(x, he, bottom=esc + hi, width=0.75, color="#756bb1", label="He absorbed")
    ax.bar(x, other_abs, bottom=esc + hi + he, width=0.75, color="0.75", label="other absorbed")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{10**v:.3f}" for v in centers], rotation=0)
    ax.set_xlabel(r"median $f_{\rm esc}$ bin")
    ax.set_ylabel("median photon fate fraction")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    fig.tight_layout()
    out = OUT_DIR / f"simple_absorption_channels_snap{SNAP:03d}.png"
    pdf = out.with_suffix(".pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out}", flush=True)
    return out


def main() -> None:
    data = load_metrics()
    make_residual_figure(data, "log_mhalo", r"$M_{200}$", "simple_mass_controlled_residuals")
    make_residual_figure(data, "log_sfr", "SFR", "simple_sfr_controlled_residuals")
    make_absorption_figure(data)


if __name__ == "__main__":
    main()
