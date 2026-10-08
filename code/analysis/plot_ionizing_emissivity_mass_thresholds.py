#!/usr/bin/env python3
"""
Ionizing emissivity as a function of stellar and halo mass thresholds.

This figure uses only catalog quantities:
  intrinsic emissivity: sum(Ndot_int)
  escaped emissivity:  sum(Ndot_int * f_esc_DTM)

No local escape-fraction parameter is introduced.  The top panels show
differential emissivity per dex; the bottom panels show cumulative emissivity
below a mass threshold.  Vertical dotted lines mark the threshold enclosing
90 per cent of the escaped emissivity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "ionizing_emissivity_mass_thresholds_allz_no086_v1.npz"

SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 121)
CHUNK_SIZE = 850_000
L_BOX_CMPC = 500.0
VOLUME_CMPC3 = L_BOX_CMPC**3

MSTAR_EDGES = 10.0 ** np.arange(5.6, 11.25, 0.12)
MVIR_EDGES = 10.0 ** np.arange(8.8, 13.35, 0.12)

@dataclass(frozen=True)
class MassAxis:
    key: str
    label: str
    edges: np.ndarray


MASS_AXES = (
    MassAxis("mstar", r"$M_\star/M_\odot$", MSTAR_EDGES),
    MassAxis("mvir", r"$M_{\rm vir}/M_\odot$", MVIR_EDGES),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 8.9,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.85,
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
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def redshift_label(z: float) -> str:
    return rf"$z={z:.1f}$"


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"snaps": np.asarray(SNAPS, dtype=np.int32)}
    for axis in MASS_AXES:
        payload[f"{axis.key}_edges"] = axis.edges
        payload[f"{axis.key}_centers"] = 10.0 ** (
            0.5 * (np.log10(axis.edges[:-1]) + np.log10(axis.edges[1:]))
        )
        payload[f"{axis.key}_dex_width"] = np.diff(np.log10(axis.edges))

    for snap in SNAPS:
        path = catalog_path(snap)
        print(f"[read] snap{snap:03d} {path}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as f:
            z = float(f.attrs["Redshift"])
            h = float(f.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(f["M_200"].shape[0])
            payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)

            for axis in MASS_AXES:
                nbin = len(axis.edges) - 1
                payload[f"snap{snap:03d}_{axis.key}_int"] = np.zeros(nbin, dtype=np.float64)
                payload[f"snap{snap:03d}_{axis.key}_esc"] = np.zeros(nbin, dtype=np.float64)
                payload[f"snap{snap:03d}_{axis.key}_int2"] = np.zeros(nbin, dtype=np.float64)
                payload[f"snap{snap:03d}_{axis.key}_esc2"] = np.zeros(nbin, dtype=np.float64)

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                mstar = np.asarray(f["M_stars"][start:stop], dtype=np.float64) * mass_unit
                mvir = np.asarray(f["M_200"][start:stop], dtype=np.float64) * mass_unit
                ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
                fesc = np.clip(np.asarray(f["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
                nesc = ndot * fesc
                base = np.isfinite(ndot) & (ndot > 0) & np.isfinite(fesc)

                values = {"mstar": mstar, "mvir": mvir}
                for axis in MASS_AXES:
                    x = values[axis.key]
                    ok = base & np.isfinite(x) & (x > 0)
                    if not np.any(ok):
                        continue
                    payload[f"snap{snap:03d}_{axis.key}_int"] += np.histogram(
                        x[ok], bins=axis.edges, weights=ndot[ok]
                    )[0]
                    payload[f"snap{snap:03d}_{axis.key}_esc"] += np.histogram(
                        x[ok], bins=axis.edges, weights=nesc[ok]
                    )[0]
                    payload[f"snap{snap:03d}_{axis.key}_int2"] += np.histogram(
                        x[ok], bins=axis.edges, weights=ndot[ok] ** 2
                    )[0]
                    payload[f"snap{snap:03d}_{axis.key}_esc2"] += np.histogram(
                        x[ok], bins=axis.edges, weights=nesc[ok] ** 2
                    )[0]

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def load_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE.exists():
        return build_cache()
    with np.load(CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
        return build_cache()
    return payload


def threshold_for_fraction(x: np.ndarray, cumulative: np.ndarray, fraction: float = 0.9) -> float:
    total = float(cumulative[-1]) if cumulative.size else np.nan
    if not np.isfinite(total) or total <= 0:
        return np.nan
    target = fraction * total
    ok = np.isfinite(cumulative) & (cumulative > 0)
    if np.count_nonzero(ok) < 2:
        return np.nan
    return float(np.interp(target, cumulative[ok], x[ok]))


def plot(force: bool = False) -> Path:
    setup_style()
    stats = load_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]
    cmap, norm = redshift_cmap_norm()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.75, 5.0),
        sharex="col",
        gridspec_kw={"hspace": 0.0, "wspace": 0.0},
    )

    for col, axis in enumerate(MASS_AXES):
        centers = np.asarray(stats[f"{axis.key}_centers"], dtype=float)
        dex_width = np.asarray(stats[f"{axis.key}_dex_width"], dtype=float)
        for snap in snaps:
            z = float(stats[f"snap{snap:03d}_z"])
            color = cmap(norm(z))
            sum_int = np.asarray(stats[f"snap{snap:03d}_{axis.key}_int"], dtype=float)
            sum_esc = np.asarray(stats[f"snap{snap:03d}_{axis.key}_esc"], dtype=float)
            sum_esc2 = np.asarray(stats[f"snap{snap:03d}_{axis.key}_esc2"], dtype=float)

            phi_int = sum_int / VOLUME_CMPC3 / dex_width
            phi_esc = sum_esc / VOLUME_CMPC3 / dex_width
            phi_esc_err = np.sqrt(sum_esc2) / VOLUME_CMPC3 / dex_width
            phi_esc_err = np.minimum(phi_esc_err, 0.75 * phi_esc)
            ok_top = (phi_esc > 0) & np.isfinite(phi_esc)

            axes[0, col].plot(centers[phi_int > 0], phi_int[phi_int > 0], color=color, lw=1.05, ls="--")
            axes[0, col].errorbar(
                centers[ok_top],
                phi_esc[ok_top],
                yerr=phi_esc_err[ok_top],
                color=color,
                lw=1.1,
                elinewidth=0.55,
                capsize=1.3,
                errorevery=2,
                label=redshift_label(z),
            )

            cum_int = np.cumsum(sum_int) / VOLUME_CMPC3
            cum_esc = np.cumsum(sum_esc) / VOLUME_CMPC3
            ok_int = cum_int > 0
            ok_esc = cum_esc > 0
            axes[1, col].plot(centers[ok_int], cum_int[ok_int], color=color, lw=1.05, ls="--")
            axes[1, col].plot(centers[ok_esc], cum_esc[ok_esc], color=color, lw=1.2)

            m90 = threshold_for_fraction(centers, cum_esc, 0.9)
            if np.isfinite(m90):
                axes[1, col].axvline(m90, color=color, lw=0.75, ls=":", alpha=0.95)

        for row in range(2):
            axes[row, col].set_xscale("log")
            axes[row, col].set_yscale("log")
            axes[row, col].tick_params(which="both", direction="in", top=True, right=True)
        axes[1, col].set_xlabel(axis.label)
        axes[0, col].tick_params(labelbottom=False)

    axes[0, 0].set_ylabel(r"$\dot n_{\rm ion}\ [{\rm s}^{-1}\,{\rm cMpc}^{-3}\,{\rm dex}^{-1}]$")
    axes[1, 0].set_ylabel(r"$\dot n_{\rm ion}(<M)\ [{\rm s}^{-1}\,{\rm cMpc}^{-3}]$")
    axes[0, 1].set_yticklabels([])
    axes[1, 1].set_yticklabels([])

    style_handles = [
        Line2D([0], [0], color="0.05", lw=1.15, label=r"escaped"),
        Line2D([0], [0], color="0.05", lw=1.05, ls="--", label=r"intrinsic"),
        Line2D([0], [0], color="0.05", lw=0.8, ls=":", label=r"$M_{90}^{\rm esc}$"),
    ]
    leg1 = axes[0, 0].legend(handles=style_handles, loc="lower left", handlelength=1.8)
    axes[0, 0].add_artist(leg1)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.33, 0.935, 0.34, 0.016])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Redshift", labelpad=-27)
    cb.set_ticks(REDSHIFT_TICKS)
    cb.set_ticklabels(REDSHIFT_TICK_LABELS)
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.105, top=0.9)
    out = OUT_DIR / "fig12_ionizing_emissivity_mass_thresholds.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    plot(force=False)


if __name__ == "__main__":
    main()
