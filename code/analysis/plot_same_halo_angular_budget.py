#!/usr/bin/env python3
"""Trial: same-halo spectra, spin-frame maps, signed profiles, and photon budgets.

Run with ~/.conda/envs/astro/bin/python. Catalog map pixels are equal-area
HEALPix RING pixels. Selection and concentration use original pixels, never
the projected image. No smoothing or outside-source correction is applied.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import plot_representative_lyc_escape_spectra as spectra

ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_080_dustfree.hdf5")
CACHE = ROOT / "figures/_intermediate_cache/modern_astrophysics_series/massive_leaker_morphology_lines_v1.npz"
OUT = ROOT / "figures/_prototype/fig_same_halo_angular_budget_z7"
QUANTILES = (0.05, 0.50, 0.95)
MASS_RANGE = (11.45, 11.65)
F_ESC_CLOUD = 0.18
VALID_FLAGS = (b"stable_plateau", b"no_plateau_fallback", b"ok")
ROW_COLORS = ("#a95428", "#346f91", "#4d7c43")


def angular_budget(values):
    """Whole-pixel A50, consistent with the existing anisotropy figures."""
    values = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values < 0) or values.sum() <= 0:
        raise ValueError("Angular maps must be finite, nonnegative, and nonzero")
    order = np.argsort(-values, kind="stable")
    area = np.arange(values.size + 1) / values.size
    share = np.r_[0., np.cumsum(values[order]) / values.sum()]
    count = int(np.searchsorted(share, .5))
    mask = np.zeros(values.size, dtype=float)
    mask[order[:count]] = 1.
    return area, share, count / values.size, mask


def spin_basis(axis):
    ez = np.asarray(axis, dtype=float)
    ez = ez / np.linalg.norm(ez)
    ref = np.array([1., 0., 0.])
    if abs(ref @ ez) > .95:
        ref = np.array([0., 1., 0.])
    ex = ref - (ref @ ez) * ez
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    basis = np.column_stack((ex, ey, ez))
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    assert np.linalg.det(basis) > .999999
    return basis


def spin_image(values, axis, xsize=900):
    basis = spin_basis(axis)
    nside = hp.npix2nside(len(values))
    proj = hp.projector.MollweideProj(xsize=xsize, flipconv="geo")

    def original_pixel(x, y, z):
        native = basis @ np.array([x, y, z])
        return hp.vec2pix(nside, *native, nest=False)

    return np.ma.masked_less(proj.projmap(values, original_pixel), -1.e30)


def load_cases():
    with np.load(CACHE, allow_pickle=False) as cache:
        gid = cache["snap080_gid"]
        logmass = cache["snap080_log_mhalo"]
        cached_a50 = cache["snap080_a50_dustfree"]
    band = np.flatnonzero((logmass >= MASS_RANGE[0]) & (logmass < MASS_RANGE[1])
                         & np.isfinite(cached_a50))
    with h5py.File(CATALOG, "r") as f:
        # The current catalog has scalar row == gid for this mass band. Verify
        # this fast path, and match explicitly if a later catalog changes it.
        ids = gid[band].astype(np.int64)
        order = np.argsort(ids)
        sorted_ids = ids[order]
        direct = sorted_ids[-1] < len(f["gid"])
        if direct:
            direct = np.array_equal(f["gid"][sorted_ids], sorted_ids)
        if direct:
            scalar = ids
        else:
            all_gid = f["gid"][:]
            sort = np.argsort(all_gid)
            scalar = sort[np.searchsorted(all_gid[sort], ids)]
            np.testing.assert_array_equal(all_gid[scalar], ids)
        sort = np.argsort(scalar)
        flags = np.empty(len(scalar), dtype=object)
        axes = np.empty((len(scalar), 3))
        flags[sort] = f["L_flag"][scalar[sort]]
        axes[sort] = f["L_hat"][scalar[sort]]
        valid = np.isin(flags, VALID_FLAGS) & np.all(np.isfinite(axes), axis=1)
        valid &= np.linalg.norm(axes, axis=1) > 0
        valid_positions = np.flatnonzero(valid)
        pool = band[valid_positions]
        massive_gid = f["massive_gid"][:]
        energy_edges = np.asarray(f["bin_edges_eV"], dtype=float)
        energy_centers = np.sqrt(energy_edges[:-1] * energy_edges[1:])
        dex_width = np.diff(np.log10(energy_edges))
        assert np.all(dex_width > 0)
        cases = []
        for q in QUANTILES:
            target = np.quantile(cached_a50[pool], q)
            # Quantized A50 ties are resolved by distance from the same mass.
            ranking = np.lexsort((gid[pool], abs(logmass[pool] - 11.55),
                                  abs(cached_a50[pool] - target)))
            pos = valid_positions[ranking[0]]
            cache_row, scalar_row = int(band[pos]), int(scalar[pos])
            map_row = int(np.flatnonzero(massive_gid == gid[cache_row])[0])
            sky = np.asarray(f["map"][map_row], dtype=float)
            profile = np.asarray(f["mu"][map_row], dtype=float)
            area, share, a50, mask = angular_budget(sky)
            np.testing.assert_allclose(a50, cached_a50[cache_row], atol=1/sky.size)
            assert np.all(np.isfinite(profile)) and profile.mean() > 0
            mean = sky.mean()
            mu_mean = profile.mean()
            intrinsic, escaped, fesc_solid, fesc_dashed = spectra.case_curves(f, dex_width, map_row)
            log_mhalo = float(np.log10(f["M_200"][scalar_row] * 1.e10 / f.attrs["HubbleParam"]))
            np.testing.assert_allclose(log_mhalo, logmass[cache_row], atol=1.e-6)
            cases.append(dict(gid=int(gid[cache_row]), massive_row=map_row,
                              scalar_row=scalar_row, log_mhalo=log_mhalo,
                              quantile=q, a50=a50, mean_fesc=mean * F_ESC_CLOUD,
                              scalar_fesc=float(f["f_esc"][scalar_row]) * F_ESC_CLOUD,
                              mu_mean_fesc=mu_mean * F_ESC_CLOUD,
                              l_flag=flags[pos].decode(), l_hat=axes[pos].tolist(),
                              sky=sky / mean, profile=profile / mu_mean,
                              area=area, share=share, mask=mask,
                              energy=energy_centers.copy(), intrinsic=intrinsic, escaped=escaped,
                              fesc_solid=fesc_solid, fesc_dashed=fesc_dashed,
                              enclosed_share=float(share[int(round(a50 * sky.size))])))
        metadata = dict(catalog=str(CATALOG), cache=str(CACHE), redshift=float(f.attrs["Redshift"]),
                        log_mhalo_range=MASS_RANGE, n_valid_mass_matched=int(valid.sum()),
                        selection="Nearest 5th, 50th, 95th A50 percentiles after valid-spin cut; ties closest to logM=11.55",
                        a50_definition="Minimum number of brightest original equal-area pixels reaching >=50% of escaped photons, divided by 1200",
                        spin_frame="North = L_hat; longitude zero = projected simulation x (simulation y if |x dot L_hat| > 0.95)",
                        normalization="Each map/profile divided by its own full-sky mean; absolute means include the paper's 0.18 ISM factor; no outside-source correction",
                        spectral_normalization="Intrinsic and escaped photon densities divided by the SAME peak intrinsic dNdot/dlog10(E) for each halo; same bin-width normalization and reliability cuts as fig13",
                        spectral_reliability={"solid_intrinsic_peak_fraction": spectra.RELIABLE_FRAC, "extended_intrinsic_peak_fraction": spectra.EXTENDED_FRAC, "resolved_bin_fesc_clipping": "[0,1], following fig13; includes small Monte Carlo excursions in these selected halos"},
                        population_a50_quantiles={str(q): float(np.quantile(cached_a50[pool],q)) for q in QUANTILES})
    return cases, metadata


def add_spectral_panels(fig, cases):
    """Keep fig13's spectrum conventions, matched to the three map halos."""
    ax_spectrum = inch_axes(fig, .65, 4.22, 2.68, 1.43)
    ax_fesc = inch_axes(fig, 4.17, 4.22, 2.73, 1.43)
    names = ("More concentrated", "Intermediate", "More uniform")
    for i, (case, color, name) in enumerate(zip(cases, ROW_COLORS, names)):
        ax_spectrum.plot(case["energy"], case["intrinsic"], color=color,
                         lw=1.05, ls="--", alpha=.85)
        ax_spectrum.plot(case["energy"], case["escaped"], color=color, lw=1.8)
        ax_fesc.plot(case["energy"], case["fesc_solid"], color=color, lw=1.8,
                     label=f"({chr(97+i)})  {name}")
        ax_fesc.plot(case["energy"], case["fesc_dashed"], color=color,
                     lw=1.25, ls=(0, (2, 1.4)), alpha=.85)
    ax_spectrum.set_yscale("log")
    ax_spectrum.set_ylim(2.e-6, 2.)
    ax_spectrum.set_ylabel(r"$\dot N$  Density (normalized)", labelpad=3, fontsize=10.5)
    ax_spectrum.legend(handles=[Line2D([],[],color=".15",ls="--",lw=1.05,label="Intrinsic"),
                                Line2D([],[],color=".15",lw=1.8,label="Escaped")],
                       loc="lower left",fontsize=8.5,handlelength=1.6,borderaxespad=.6)
    ax_fesc.set_ylim(0., F_ESC_CLOUD * 1.08)
    ax_fesc.set_yticks([0., .05, .10, .15])
    ax_fesc.set_ylabel(r"$f_{\rm esc}(E)$",labelpad=4)
    ax_fesc.plot([], [], color=".4", lw=1.25, ls=(0, (2, 1.4)), label="Low-count tail")
    ax_fesc.legend(loc="lower left",fontsize=8.5,handlelength=1.6,
                   borderaxespad=.6,labelspacing=.3)
    for ax in (ax_spectrum, ax_fesc):
        spectra.setup_energy_axis(ax)
        spectra.edge_marks(ax, labels=True)
        spectra.add_wavelength_axis(ax)
        ax.tick_params(which="major",length=3.5,pad=3)
    return ax_spectrum, ax_fesc



def inch_axes(fig, x, y, width, height):
    """Place panels at fixed physical sizes in the compact paper layout."""
    return fig.add_axes([x / fig.get_figwidth(), y / fig.get_figheight(),
                         width / fig.get_figwidth(), height / fig.get_figheight()])


def plot():
    cases, metadata = load_cases()
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "axes.linewidth": .8, "pdf.fonttype": 42,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "legend.frameon": False})
    fig = plt.figure(figsize=(7.1, 6.1))
    add_spectral_panels(fig, cases)
    all_values = np.concatenate([c["sky"] for c in cases])
    vmin = min(.9, np.floor(all_values.min() * 10) / 10)
    vmax = max(1.1, np.ceil(all_values.max() * 10) / 10)
    norm = colors.TwoSlopeNorm(vmin=vmin, vcenter=1., vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")
    profile_values = np.concatenate([c["profile"] for c in cases])
    lo = np.floor(min(profile_values.min(), .98) * 20) / 20 - .02
    hi = np.ceil(max(profile_values.max(), 1.02) * 20) / 20 + .02
    names = ("More concentrated", "Intermediate", "More uniform")

    # Three maps retain their separate sightlines; curves share axes so that
    # their small differences can be compared directly at a readable size.
    ax_mu = inch_axes(fig, .65, .49, 2.68, 1.26)
    ax_budget = inch_axes(fig, 4.17, .49, 2.73, 1.26)
    ax_mu.axhline(1, color=".5", lw=.8, ls="--")
    ax_mu.axvline(0, color=".75", lw=.7, ls=":")
    ax_budget.plot([0,1], [0,1], color=".65", lw=.85, ls="--")
    ax_budget.axhline(.5, color=".75", lw=.7, ls=":")
    for i, (case, x0, color) in enumerate(zip(cases, (.14, 2.50, 4.86), ROW_COLORS)):
        ax_map = inch_axes(fig, x0, 2.38, 2.13, 1.10)
        sky = spin_image(case["sky"], case["l_hat"])
        mask = spin_image(case["mask"], case["l_hat"])
        ax_map.imshow(sky, origin="lower", extent=(-2,2,-1,1),
                      cmap=cmap, norm=norm, interpolation="nearest", rasterized=True)
        contour = ax_map.contour(np.linspace(-2,2,sky.shape[1]),
                                 np.linspace(-1,1,sky.shape[0]), mask, levels=[.5],
                                 colors="white", linewidths=.38)
        contour.set_path_effects([pe.Stroke(linewidth=.75, foreground="0.2", alpha=.4), pe.Normal()])
        ax_map.axhline(0, color="0.2", lw=.45, ls=":", alpha=.7)
        ax_map.add_patch(matplotlib.patches.Ellipse((0,0),4,2,fill=False,edgecolor=".25",lw=.65))
        ax_map.set(xlim=(-2.08,2.08), ylim=(-1.08,1.08))
        ax_map.set_axis_off()
        ax_map.text(.5,1.18, f"({chr(97+i)})  {names[i]}", transform=ax_map.transAxes,
                    ha="center", va="bottom", color=color, fontsize=10)
        ax_map.text(.5,1.025, rf"$\log_{{10}}(M_{{\rm h}}/M_\odot)={case['log_mhalo']:.2f}$"
                    + rf";  $\langle f_{{\rm esc}}\rangle={case['mean_fesc']:.3f}$",
                    transform=ax_map.transAxes, ha="center", va="bottom",fontsize=8.0)
        for x,y,label in [(.49,.91,r"$+\hat L$"),(.49,.02,r"$-\hat L$")]:
            ax_map.text(x,y,label,transform=ax_map.transAxes,ha="center",va="bottom",fontsize=8,
                        path_effects=[pe.withStroke(linewidth=1.6,foreground="white")])
        mu = np.linspace(-.99,.99,case["profile"].size)
        ax_mu.plot(mu,case["profile"],color=color,lw=1.25)
        ax_budget.plot(case["area"],case["share"],color=color,lw=1.4)
        ax_budget.plot([case["a50"],case["a50"]],[0,case["enclosed_share"]],
                       color=color,lw=.65,ls=":")
        ax_budget.plot(case["a50"],case["enclosed_share"],"o",ms=3,color=color,zorder=5)
        ax_budget.text(.045,.94-.135*i,rf"({chr(97+i)})  $A_{{50}}={case['a50']:.3f}$",
                       transform=ax_budget.transAxes,va="top",fontsize=9,color=color,
                       path_effects=[pe.withStroke(linewidth=1.8,foreground="white")])
    ax_mu.set(xlim=(-1,1),ylim=(lo,hi),xticks=[-1,0,1])
    ax_mu.set_ylabel(r"$\dfrac{f_{\rm esc}(\mu)}{\langle f_{\rm esc}\rangle}$",labelpad=5)
    ax_mu.set_xlabel(r"$\mu=\cos\theta_{L}$",labelpad=2)
    ax_budget.set(xlim=(0,1),ylim=(0,1.02),xticks=[0,.5,1],yticks=[0,.5,1])
    ax_budget.set_ylabel("Escaped-photon share",labelpad=3,fontsize=10)
    ax_budget.set_xlabel("Sky fraction (brightest first)",fontsize=10,labelpad=2)
    ax_budget.text(.66,.19,"Isotropic",rotation=26,color=".5",fontsize=8)
    for ax in (ax_mu, ax_budget):
        ax.tick_params(which="major",length=3.5,pad=3)

    # Shared map key occupies the shallow strip between maps and diagnostics.
    cax = inch_axes(fig, 2.78, 2.105, 1.55, .055)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation="horizontal")
    cb.set_ticks([norm.vmin,(norm.vmin+1)/2,1,norm.vmax])
    cb.ax.tick_params(labelsize=8,length=2,pad=1.5)
    cb.outline.set_linewidth(.65)
    fig.text(4.48/7.1,2.13/6.1,r"$f_{\rm esc}(\Omega)\,/\,\langle f_{\rm esc}\rangle$",fontsize=10,va="center")
    fig.text(.16/7.1,2.15/6.1,r"$z=6.99$  ·  Dust-free"+"\nWhite contours: ≥50% photons",fontsize=8.2,va="center",linespacing=1.15)

    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > 7.1 or bounds.y1 > 6.1:
        raise ValueError(f"Compact figure would clip labels: {bounds.extents}")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"),dpi=240)
    fig.savefig(OUT.with_suffix(".png"),dpi=200)
    plt.close(fig)
    array_keys = {"sky","profile","area","share","mask", "energy", "intrinsic", "escaped", "fesc_solid", "fesc_dashed"}
    metadata["cases"] = [{k:v for k,v in c.items() if k not in array_keys} for c in cases]
    metadata["map_color_limits"] = [norm.vmin,norm.vmax]
    metadata["figure_size_inches"] = [7.1,6.1]
    metadata["layout"] = "Two spectral panels, three maps, two overlaid angular diagnostic panels"
    OUT.with_suffix(".json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    plot()
