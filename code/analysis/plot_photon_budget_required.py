#!/usr/bin/env python3
"""
Lumina escaped photon budget versus the Madau et al. recombination demand.

This figure compares the existing Lumina fiducial DTM escaped emissivity to
the emissivity required to keep the IGM ionized under the photon-budget
condition dot(n)_ion = n_H / t_rec.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"

CACHE_CANDIDATES = (
    CACHE_DIR / "global_emissivity_overview_v7.npz",
    CACHE_DIR / "global_emissivity_overview_no086_v1.npz",
    CACHE_DIR / "global_emissivity_overview_v6.npz",
)
REQUIRED_CACHE_FIELDS = ("z", "volume", "total_esc", "total_int")

DEFAULT_H = 0.6766
DEFAULT_OMEGA_BARYON = 0.04897468161
DEFAULT_X_H = 0.76
DEFAULT_Y_HE = 0.24
DEFAULT_ALPHA_B = 2.6e-13  # cm^3 s^-1 at T ~= 10^4 K
CLUMPING_FACTORS = (3.0, 10.0, 30.0)

G_CGS = 6.67430e-8
M_PROTON_CGS = 1.67262192369e-24
MPC_CM = 3.0856775814913673e24
KM_CM = 1.0e5

FID = "0.07"
BLUE = "#0072B2"
RED = "#C71F50"
GOLD = "#E69F00"


@dataclass(frozen=True)
class Cosmology:
    h: float
    omega_baryon: float
    source: str


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.82,
            "lines.linewidth": 1.35,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.width": 0.78,
            "ytick.major.width": 0.78,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.minor.size": 2.2,
            "ytick.minor.size": 2.2,
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def find_cache(path: Path | None = None) -> Path:
    candidates = (path,) if path is not None else CACHE_CANDIDATES
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        with np.load(candidate) as data:
            missing = [field for field in REQUIRED_CACHE_FIELDS if field not in data.files]
        if missing:
            raise RuntimeError(f"{candidate} is missing required fields: {', '.join(missing)}")
        return candidate
    raise FileNotFoundError(
        "No usable global emissivity cache found. Checked: "
        + ", ".join(str(candidate) for candidate in candidates if candidate is not None)
    )


def load_budget_cache(path: Path | None = None) -> tuple[Path, dict[str, np.ndarray]]:
    cache_path = find_cache(path)
    with np.load(cache_path) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}
    z = np.asarray(payload["z"], dtype=np.float64)
    order = np.argsort(z)
    for key in ("snap", "z", "volume", "total_esc", "total_int", "n_valid"):
        if key in payload and payload[key].shape[:1] == z.shape[:1]:
            payload[key] = np.asarray(payload[key])[order]
    return cache_path, payload


def read_cosmology_from_catalogs(snaps: np.ndarray, catalog_dir: Path) -> Cosmology:
    for snap in np.asarray(snaps, dtype=np.int32):
        path = catalog_dir / f"ion_{int(snap):03d}_dtm.hdf5"
        if not path.exists():
            continue
        try:
            with h5py.File(path, "r") as handle:
                h = float(handle.attrs.get("HubbleParam", DEFAULT_H))
                omega_b = float(handle.attrs.get("OmegaBaryon", DEFAULT_OMEGA_BARYON))
        except OSError:
            continue
        if np.isfinite(h) and h > 0.0 and np.isfinite(omega_b) and omega_b > 0.0:
            return Cosmology(h=h, omega_baryon=omega_b, source=str(path))
    return Cosmology(
        h=DEFAULT_H,
        omega_baryon=DEFAULT_OMEGA_BARYON,
        source="fallback defaults",
    )


def mean_hydrogen_density_cm3(cosmology: Cosmology, x_h: float) -> float:
    h0 = 100.0 * cosmology.h * KM_CM / MPC_CM
    rho_crit0 = 3.0 * h0**2 / (8.0 * np.pi * G_CGS)
    return x_h * cosmology.omega_baryon * rho_crit0 / M_PROTON_CGS


def required_emissivity(
    z: np.ndarray,
    c_hii: float,
    *,
    n_h0_cm3: float,
    alpha_b: float,
    x_h: float,
    y_he: float,
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(z, dtype=np.float64)
    chi = y_he / (4.0 * x_h)
    t_rec = 1.0 / (c_hii * alpha_b * (1.0 + 2.0 * chi) * n_h0_cm3 * (1.0 + z) ** 3)
    dotn_req = n_h0_cm3 * MPC_CM**3 / t_rec
    return dotn_req, t_rec


def positive_log_limits(values: list[np.ndarray], pad_dex: float = 0.18) -> tuple[float, float]:
    merged = np.concatenate([np.ravel(np.asarray(value, dtype=np.float64)) for value in values])
    good = merged[np.isfinite(merged) & (merged > 0.0)]
    if good.size == 0:
        return 1.0, 10.0
    logs = np.log10(good)
    return float(10.0 ** (np.nanmin(logs) - pad_dex)), float(10.0 ** (np.nanmax(logs) + pad_dex))


def apply_redshift_axis(ax: plt.Axes, z: np.ndarray) -> None:
    z = np.asarray(z, dtype=np.float64)
    ax.set_xlim(float(np.nanmax(z)) + 0.35, float(np.nanmin(z)) - 0.35)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2.0))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.5))


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.045,
        0.92,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
    )


def build_summary_lines(
    *,
    cache_path: Path,
    output_stem: Path,
    cosmology: Cosmology,
    z: np.ndarray,
    snap: np.ndarray | None,
    ndot_int: np.ndarray,
    ndot_esc: np.ndarray,
    req: dict[float, np.ndarray],
    t_rec: dict[float, np.ndarray],
    n_h0_cm3: float,
    alpha_b: float,
    x_h: float,
    y_he: float,
) -> list[str]:
    lines = [
        "Lumina photon budget required figure",
        "source Madau et al. 1999, arXiv:astro-ph/9809058, equations 20 and 24",
        f"cache {cache_path}",
        f"output_png {output_stem.with_suffix('.png')}",
        f"output_pdf {output_stem.with_suffix('.pdf')}",
        "lumina_escaped_definition total_esc / volume from fiducial DTM cache",
        "q_hii_ode_not_integrated true",
        f"cosmology_h {cosmology.h:.8f}",
        f"cosmology_omega_baryon {cosmology.omega_baryon:.11f}",
        f"cosmology_source {cosmology.source}",
        f"hydrogen_mass_fraction {x_h:.8f}",
        f"helium_mass_fraction {y_he:.8f}",
        f"alpha_B_cm3_s {alpha_b:.8e}",
        f"n_H0_cm3 {n_h0_cm3:.8e}",
        "clumping_factors " + " ".join(f"{c:g}" for c in sorted(req)),
        (
            "sanity_z6_log10_required "
            + " ".join(
                f"C{c:g}={np.log10(np.interp(6.0, z, req[c])):.5f}"
                for c in sorted(req)
            )
        ),
        (
            "snap z log10_ndot_int log10_ndot_esc fesc_global "
            "log10_req_C3 log10_req_C10 log10_req_C30 "
            "ratio_C3 ratio_C10 ratio_C30 t_rec_Gyr_C10"
        ),
    ]
    snap_values = snap if snap is not None else np.full(z.shape, -1, dtype=np.int32)
    for i in range(z.size):
        fesc_global = ndot_esc[i] / ndot_int[i] if ndot_int[i] > 0.0 else np.nan
        req3 = req[3.0][i]
        req10 = req[10.0][i]
        req30 = req[30.0][i]
        lines.append(
            f"{int(snap_values[i]):03d} {z[i]:.8f} "
            f"{np.log10(ndot_int[i]):.8f} {np.log10(ndot_esc[i]):.8f} {fesc_global:.8f} "
            f"{np.log10(req3):.8f} {np.log10(req10):.8f} {np.log10(req30):.8f} "
            f"{ndot_esc[i] / req3:.8e} {ndot_esc[i] / req10:.8e} {ndot_esc[i] / req30:.8e} "
            f"{t_rec[10.0][i] / 3.15576e16:.8e}"
        )
    return lines


def plot_photon_budget(
    *,
    cache_path: Path | None = None,
    catalog_dir: Path = CATALOG_DIR,
    out_dir: Path = OUT_DIR,
    output_stem: str = "fig_photon_budget_required",
    alpha_b: float = DEFAULT_ALPHA_B,
    x_h: float = DEFAULT_X_H,
    y_he: float = DEFAULT_Y_HE,
) -> Path:
    setup_style()
    cache_path_found, payload = load_budget_cache(cache_path)
    z = np.asarray(payload["z"], dtype=np.float64)
    volume = np.asarray(payload["volume"], dtype=np.float64)
    total_int = np.asarray(payload["total_int"], dtype=np.float64)
    total_esc = np.asarray(payload["total_esc"], dtype=np.float64)
    snap = np.asarray(payload["snap"], dtype=np.int32) if "snap" in payload else None

    valid = (
        np.isfinite(z)
        & np.isfinite(volume)
        & (volume > 0.0)
        & np.isfinite(total_int)
        & (total_int > 0.0)
        & np.isfinite(total_esc)
        & (total_esc > 0.0)
    )
    if np.count_nonzero(valid) == 0:
        raise RuntimeError("No finite positive emissivity rows found in the cache.")
    z = z[valid]
    volume = volume[valid]
    total_int = total_int[valid]
    total_esc = total_esc[valid]
    if snap is not None:
        snap = snap[valid]

    order = np.argsort(z)
    z = z[order]
    volume = volume[order]
    total_int = total_int[order]
    total_esc = total_esc[order]
    if snap is not None:
        snap = snap[order]

    ndot_int = total_int / volume
    ndot_esc = total_esc / volume

    cosmology = read_cosmology_from_catalogs(snap if snap is not None else np.array([], dtype=int), catalog_dir)
    n_h0 = mean_hydrogen_density_cm3(cosmology, x_h)
    req: dict[float, np.ndarray] = {}
    t_rec: dict[float, np.ndarray] = {}
    for c_hii in CLUMPING_FACTORS:
        req[c_hii], t_rec[c_hii] = required_emissivity(
            z,
            c_hii,
            n_h0_cm3=n_h0,
            alpha_b=alpha_b,
            x_h=x_h,
            y_he=y_he,
        )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(4.25, 5.15),
        sharex=True,
        gridspec_kw={"height_ratios": (1.35, 1.0), "hspace": 0.06},
    )
    ax_top, ax_ratio = axes

    ax_top.fill_between(
        z,
        req[3.0],
        req[30.0],
        color=GOLD,
        alpha=0.20,
        lw=0.0,
        label=r"required, $C_{\rm HII}=3$--$30$",
    )
    ax_top.plot(
        z,
        req[10.0],
        color=GOLD,
        lw=1.35,
        ls="--",
        label=r"required, $C_{\rm HII}=10$",
    )
    ax_top.plot(
        z,
        ndot_esc,
        color=RED,
        marker="s",
        ms=3.4,
        lw=1.75,
        label=r"Lumina escaped, DTM",
        zorder=5,
    )
    ax_top.set_yscale("log")
    ax_top.set_ylim(positive_log_limits([ndot_esc, req[3.0], req[30.0]], pad_dex=0.12))
    ax_top.set_ylabel(r"$\dot n_{\rm ion}\ [{\rm s}^{-1}\,{\rm cMpc}^{-3}]$")
    ax_top.legend(loc="lower right", handlelength=2.1, borderpad=0.2, labelspacing=0.35)
    panel_label(ax_top, "(a)")

    ratio_styles = {
        3.0: dict(color=BLUE, ls="-", marker="o", label=r"$C_{\rm HII}=3$"),
        10.0: dict(color=FID, ls="-", marker="s", label=r"$C_{\rm HII}=10$"),
        30.0: dict(color=GOLD, ls="-", marker="^", label=r"$C_{\rm HII}=30$"),
    }
    for c_hii in CLUMPING_FACTORS:
        ax_ratio.plot(
            z,
            ndot_esc / req[c_hii],
            lw=1.35,
            ms=3.0,
            **ratio_styles[c_hii],
        )
    ax_ratio.axhline(1.0, color="0.45", lw=0.9, ls=":")
    ax_ratio.set_yscale("log")
    ax_ratio.set_ylim(
        positive_log_limits([ndot_esc / req[c] for c in CLUMPING_FACTORS] + [np.asarray([1.0])], pad_dex=0.16)
    )
    ax_ratio.set_ylabel(r"$\dot n_{\rm esc}/\dot n_{\rm req}$")
    ax_ratio.set_xlabel(r"Redshift $z$")
    panel_label(ax_ratio, "(b)")

    for ax in axes:
        apply_redshift_axis(ax, z)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    ax_top.tick_params(labelbottom=False)

    # Add a compact visual key for the unity threshold without crowding the legend.
    ax_ratio.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=1.35, ls="-", marker="o", markersize=3.8, label=r"$C_{\rm HII}=3$"),
            Line2D([0], [0], color=FID, lw=1.35, ls="-", marker="s", markersize=3.8, label=r"$C_{\rm HII}=10$"),
            Line2D([0], [0], color=GOLD, lw=1.35, ls="-", marker="^", markersize=4.2, label=r"$C_{\rm HII}=30$"),
            Line2D([0], [0], color="0.45", lw=0.9, ls=":", label=r"unity"),
        ],
        loc="lower right",
        ncol=2,
        handlelength=1.55,
        columnspacing=0.8,
        borderpad=0.2,
        labelspacing=0.25,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_dir / output_stem
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.105, top=0.985)
    for ext in ("png", "pdf"):
        out = out_base.with_suffix(f".{ext}")
        fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
        print(f"[write] {out}", flush=True)
    plt.close(fig)

    summary_lines = build_summary_lines(
        cache_path=cache_path_found,
        output_stem=out_base,
        cosmology=cosmology,
        z=z,
        snap=snap,
        ndot_int=ndot_int,
        ndot_esc=ndot_esc,
        req=req,
        t_rec=t_rec,
        n_h0_cm3=n_h0,
        alpha_b=alpha_b,
        x_h=x_h,
        y_he=y_he,
    )
    summary_path = out_base.with_name(f"{out_base.name}_summary.txt")
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[write] {summary_path}", flush=True)
    return out_base.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None, help="global emissivity cache to read")
    parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR, help="catalog directory for cosmology attrs")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="figure output directory")
    parser.add_argument("--output-stem", default="fig_photon_budget_required", help="output filename stem")
    parser.add_argument("--alpha-b", type=float, default=DEFAULT_ALPHA_B, help="case-B recombination coefficient [cm^3 s^-1]")
    parser.add_argument("--x-h", type=float, default=DEFAULT_X_H, help="hydrogen mass fraction")
    parser.add_argument("--y-he", type=float, default=DEFAULT_Y_HE, help="helium mass fraction")
    args = parser.parse_args()
    plot_photon_budget(
        cache_path=args.cache,
        catalog_dir=args.catalog_dir,
        out_dir=args.out_dir,
        output_stem=args.output_stem,
        alpha_b=args.alpha_b,
        x_h=args.x_h,
        y_he=args.y_he,
    )


if __name__ == "__main__":
    main()
