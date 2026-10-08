#!/usr/bin/env python3
"""
Available observational-proxy diagnostic for LyC escape.

The LyC catalogs do not contain M_UV, UV slope beta, O32, or Hbeta equivalent
width.  This figure only uses proxies that are directly available or safely
derived: SFR and a stellar-size SFR surface density.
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

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
from config import get_simpath  # noqa: E402


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SNAPS = [57, 74, 80, 92, 97, 121]
VARIANT = "dtm"
F_ESC_CLOUD = 0.18
MASS_BIN = (11.35, 11.85)
CHUNK = 1_500_000
MIN_BIN = 30
CACHE = CACHE_DIR / "observational_proxy_available_massbin_no086_v1.npz"
MAX_CONTIGUOUS_REFF_READ = 5_000_000

SNAP_Z_COLORS = {
    24: "#6a3d9a",
    36: "#3182bd",
    48: "#00a1a7",
    57: "#2f9e44",
    74: "#84af25",
    80: "#d89c27",
    92: "#cf4c2a",
    97: "#c44c24",
    121: "#111111",
}

PROXIES = {
    "sfr": {
        "label": r"$\log{\rm SFR}_{200}\;(M_\odot\,{\rm yr}^{-1})$",
        "edges": np.linspace(-0.5, 2.6, 16),
    },
    "sigma_sfr_star": {
        "label": r"$\log\Sigma_{\rm SFR,*}\;(M_\odot\,{\rm yr}^{-1}\,{\rm kpc}^{-2})$",
        "edges": np.linspace(-1.8, 2.4, 18),
    },
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.82,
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


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


def fof_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def read_reff_pkpc(snap: int, subhalo_id: np.ndarray, z: float, h: float) -> np.ndarray:
    out = np.full(subhalo_id.size, np.nan, dtype=np.float64)
    ok = np.isfinite(subhalo_id) & (subhalo_id >= 0)
    if not np.any(ok):
        return out
    ids = subhalo_id[ok].astype(np.int64)
    path = fof_path(snap)
    with h5py.File(path, "r", rdcc_nbytes=128 * 1024 * 1024) as handle:
        ds = handle["Subhalo/SubhaloHalfmassRadType"]
        n_sub = int(ds.shape[0])
        valid = ids < n_sub
        vals = np.full(ids.size, np.nan, dtype=np.float64)
        if np.any(valid):
            valid_ids = ids[valid]
            lo = int(np.min(valid_ids))
            hi = int(np.max(valid_ids)) + 1
            if hi - lo <= MAX_CONTIGUOUS_REFF_READ:
                block = np.asarray(ds[lo:hi, 4], dtype=np.float64)
                vals[valid] = block[valid_ids - lo]
            else:
                order = np.argsort(valid_ids)
                sorted_ids = valid_ids[order]
                vals_valid = np.full(sorted_ids.size, np.nan, dtype=np.float64)
                step = MAX_CONTIGUOUS_REFF_READ
                pos = 0
                while pos < sorted_ids.size:
                    win_lo = int(sorted_ids[pos])
                    win_hi = min(win_lo + step, n_sub)
                    end = int(np.searchsorted(sorted_ids, win_hi, side="left"))
                    block = np.asarray(ds[win_lo:win_hi, 4], dtype=np.float64)
                    vals_valid[pos:end] = block[sorted_ids[pos:end] - win_lo]
                    pos = end
                inv = np.empty_like(order)
                inv[order] = np.arange(order.size)
                vals[valid] = vals_valid[inv]
    out[np.flatnonzero(ok)] = vals / h / (1.0 + z)
    return out


def collect_snap(snap: int) -> dict[str, np.ndarray | float | int] | None:
    path = catalog_path(snap)
    if not path.exists():
        print(f"[skip {snap:03d}] missing catalog", flush=True)
        return None
    try:
        handle_cm = h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024)
    except OSError as exc:
        print(f"[skip {snap:03d}] cannot open catalog: {exc}", flush=True)
        return None

    with handle_cm as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        unit_mass = 1.0e10 / h
        n_total = int(handle["M_200"].shape[0])
        sfr_chunks: list[np.ndarray] = []
        fesc_chunks: list[np.ndarray] = []
        sid_chunks: list[np.ndarray] = []

        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            slc = slice(start, stop)
            mhalo = np.asarray(handle["M_200"][slc], dtype=np.float64) * unit_mass
            with np.errstate(divide="ignore", invalid="ignore"):
                log_mhalo = np.log10(mhalo)
            sel = (
                (log_mhalo >= MASS_BIN[0])
                & (log_mhalo < MASS_BIN[1])
                & np.isfinite(log_mhalo)
            )
            if not np.any(sel):
                continue
            sfr = np.asarray(handle["SFR_200"][slc], dtype=np.float64)[sel]
            fesc = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"][slc], dtype=np.float64)[sel], 0.0, 1.0)
            sid = np.asarray(handle["subhalo_id"][slc], dtype=np.int64)[sel]
            valid = np.isfinite(sfr) & (sfr > 0.0) & np.isfinite(fesc)
            if np.any(valid):
                sfr_chunks.append(sfr[valid])
                fesc_chunks.append(fesc[valid])
                sid_chunks.append(sid[valid])

    if not sfr_chunks:
        return None

    sfr = np.concatenate(sfr_chunks)
    fesc = np.concatenate(fesc_chunks)
    sid = np.concatenate(sid_chunks)
    reff = read_reff_pkpc(snap, sid, z, h)
    sigma_sfr = np.divide(sfr, np.pi * reff**2, out=np.full_like(sfr, np.nan), where=reff > 0.0)
    print(f"[snap {snap:03d}] z={z:.2f} N={sfr.size:,} with Reff={np.count_nonzero(np.isfinite(sigma_sfr)):,}", flush=True)
    return {
        "snap": snap,
        "z": z,
        "sfr": sfr,
        "sigma_sfr_star": sigma_sfr,
        "fesc": fesc,
        "n": int(sfr.size),
        "n_sigma": int(np.count_nonzero(np.isfinite(sigma_sfr))),
    }


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        return {key: value for key, value in np.load(CACHE).items()}

    payload: dict[str, np.ndarray] = {"snaps": np.asarray(SNAPS, dtype=np.int32)}
    for key, spec in PROXIES.items():
        payload[f"{key}_edges"] = np.asarray(spec["edges"], dtype=np.float64)
        payload[f"{key}_centers"] = 0.5 * (spec["edges"][:-1] + spec["edges"][1:])

    good_snaps: list[int] = []
    for snap in SNAPS:
        data = collect_snap(snap)
        if data is None:
            continue
        good_snaps.append(snap)
        prefix = f"snap{snap:03d}"
        payload[f"{prefix}_z"] = np.asarray(float(data["z"]), dtype=np.float64)
        payload[f"{prefix}_n"] = np.asarray(int(data["n"]), dtype=np.int32)
        payload[f"{prefix}_n_sigma"] = np.asarray(int(data["n_sigma"]), dtype=np.int32)
        for key in PROXIES:
            x = np.log10(np.asarray(data[key], dtype=np.float64))
            y = np.asarray(data["fesc"], dtype=np.float64)
            edges = np.asarray(PROXIES[key]["edges"], dtype=np.float64)
            centers = 0.5 * (edges[:-1] + edges[1:])
            q16 = np.full(centers.size, np.nan)
            q50 = np.full(centers.size, np.nan)
            q84 = np.full(centers.size, np.nan)
            count = np.zeros(centers.size, dtype=np.int32)
            for i in range(centers.size):
                sel = np.isfinite(x) & np.isfinite(y) & (x >= edges[i]) & (x < edges[i + 1])
                count[i] = int(np.count_nonzero(sel))
                if count[i] >= MIN_BIN:
                    q16[i], q50[i], q84[i] = np.nanpercentile(y[sel], [16.0, 50.0, 84.0])
            payload[f"{prefix}_{key}_count"] = count
            payload[f"{prefix}_{key}_q16"] = q16
            payload[f"{prefix}_{key}_q50"] = q50
            payload[f"{prefix}_{key}_q84"] = q84

    payload["good_snaps"] = np.asarray(good_snaps, dtype=np.int32)
    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)
    return payload


def redshift_colormap(snaps: list[int], data: dict[str, np.ndarray]) -> tuple[mcolors.Colormap, mcolors.Normalize]:
    z_values = {snap: float(data[f"snap{snap:03d}_z"]) for snap in snaps}
    z_min = min(z_values.values())
    z_max = max(z_values.values())
    ordered = sorted(snaps, key=lambda snap: z_values[snap])
    stops = [((z_values[snap] - z_min) / (z_max - z_min), SNAP_Z_COLORS.get(snap, "0.4")) for snap in ordered]
    return mcolors.LinearSegmentedColormap.from_list("lumina_proxy_redshift", stops), mcolors.Normalize(z_min, z_max)


def plot(force: bool = False) -> Path:
    setup_style()
    data = build_cache(force=force)
    snaps = [int(s) for s in np.asarray(data["good_snaps"], dtype=np.int32)]
    cmap, norm = redshift_colormap(snaps, data)

    fig, axes = plt.subplots(1, 2, figsize=(6.65, 3.05), sharey=True)
    for ax, key in zip(axes, PROXIES):
        centers = np.asarray(data[f"{key}_centers"], dtype=np.float64)
        for snap in snaps:
            prefix = f"snap{snap:03d}"
            z = float(data[f"{prefix}_z"])
            color = cmap(norm(z))
            q16 = np.asarray(data[f"{prefix}_{key}_q16"], dtype=np.float64)
            q50 = np.asarray(data[f"{prefix}_{key}_q50"], dtype=np.float64)
            q84 = np.asarray(data[f"{prefix}_{key}_q84"], dtype=np.float64)
            count = np.asarray(data[f"{prefix}_{key}_count"], dtype=np.int32)
            ok = np.isfinite(q50) & (count >= MIN_BIN)
            if not np.any(ok):
                continue
            ax.fill_between(centers[ok], q16[ok], q84[ok], color=color, alpha=0.10, lw=0)
            ax.plot(centers[ok], q50[ok], color=color, lw=1.35)
        ax.set_xlabel(PROXIES[key]["label"])
        ax.grid(True, which="major", color="0.88", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_ylim(0.0, F_ESC_CLOUD)
    axes[0].set_ylabel(r"Halo $f_{\rm esc}$")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.075, pad=0.24)
    cbar.set_label(r"Redshift $z$")
    cbar.ax.tick_params(labelsize=6.8, direction="in")
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.305, top=0.955, wspace=0.08)
    out = OUT_DIR / "fig17_observational_proxy_available.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

    summary = OUT_DIR / "fig17_observational_proxy_available_summary.txt"
    lines = [
        "Available observational-proxy diagnostic",
        "M_UV, beta_UV, O32, and EW(Hbeta) are not present in the LyC catalogs.",
        "Figure therefore uses only SFR_200 and Sigma_SFR,* = SFR_200/(pi R_half,*^2).",
        f"variant {VARIANT}",
        f"fesc_cloud_factor {F_ESC_CLOUD:.6f}",
        f"mass_bin_logMhalo {MASS_BIN[0]:.3f} {MASS_BIN[1]:.3f}",
        f"min_per_proxy_bin {MIN_BIN}",
        "snap z N N_with_finite_sigma_sfr",
    ]
    for snap in snaps:
        prefix = f"snap{snap:03d}"
        lines.append(
            f"{snap:03d} {float(data[f'{prefix}_z']):.8f} "
            f"{int(data[f'{prefix}_n']):d} {int(data[f'{prefix}_n_sigma']):d}"
        )
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    print(f"[write] {summary}", flush=True)
    return out


def main() -> None:
    plot()


if __name__ == "__main__":
    main()
