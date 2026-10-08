#!/usr/bin/env python3
"""Final two tests before rewriting Section 4.1's AGN paragraph.

Test 1 (SFR confound): within the intermediate band, does the f_esc jump
across the observed break (lambda = 0.03, corrected eps_r = 0.2 axis)
survive at fixed (M200, SFR_200)? If yes, "high lambda just means bursting"
is excluded.

Test 2 (luminosity collapse): split the band's BHs into M_BH terciles and
plot median f_esc against (a) lambda_Edd and (b) L_AGN ∝ lambda * M_BH.
If the tercile curves separate in (a) but collapse in (b), the driving
variable is the AGN's absolute radiative output, which is what the
on-the-fly RT injects (L ∝ mdot above lambda = 0.002).
"""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

ROOT = Path("/home/yuanbian/project/LyC")
sys.path.insert(0, str(ROOT / "code" / "analysis"))
sys.path.insert(0, str(ROOT / "code" / "pipeline"))
from lyc_plot_style import redshift_cmap_norm  # noqa: E402
from config import get_simpath  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
OUT_DIR = Path("/tmp/claude-214322/-orcd-home-002-yuanbian/99526132-fd9a-4694-a19a-9d23c68da4d0/scratchpad")
CACHE = OUT_DIR / "bh_chi_cache_v2.npz"

SNAPS = (57, 74, 92, 97, 111, 116, 121)
LOGM_MIN = 9.5
MDOT_UNIT = 1.0e10 / 0.978e9
EDD_COEFF = 1.11e-8            # eps_r = 0.2, matching the simulation
BREAK_LAMBDA = 0.03            # observed break on the corrected axis
BAND = (10.5, 11.5)
MIN_SIDE = 25


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        with np.load(CACHE) as d:
            return dict(d)
    payload: dict[str, np.ndarray] = {}
    for snap in SNAPS:
        with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_dustfree.hdf5", "r") as f:
            z = float(f.attrs["Redshift"])
            h = float(f.attrs["HubbleParam"])
            mu = 1.0e10 / h
            gid = np.asarray(f["gid"][:], dtype=np.int64)
            m200 = np.asarray(f["M_200"][:], dtype=np.float64) * mu
            fesc = np.clip(np.asarray(f["f_esc"][:], dtype=np.float64), 0.0, 1.0)
            sfr = np.asarray(f["SFR_200"][:], dtype=np.float64)
            ndot = np.asarray(f["Ndot_int"][:], dtype=np.float64)
        sel = m200 >= 10.0 ** LOGM_MIN
        gid, m200, fesc, sfr, ndot = gid[sel], m200[sel], fesc[sel], sfr[sel], ndot[sel]
        with h5py.File(Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5", "r") as g:
            bh_mdot = np.asarray(g["Group/GroupBHMdot"][: int(gid.max()) + 1], dtype=np.float64)
            bh_mass = np.asarray(g["Group/GroupBHMass"][: int(gid.max()) + 1], dtype=np.float64)
        payload[f"s{snap:03d}_z"] = np.asarray(z)
        payload[f"s{snap:03d}_logm"] = np.log10(m200).astype(np.float32)
        payload[f"s{snap:03d}_fesc"] = fesc.astype(np.float32)
        payload[f"s{snap:03d}_sfr"] = sfr.astype(np.float32)
        payload[f"s{snap:03d}_ndot"] = ndot.astype(np.float32)
        payload[f"s{snap:03d}_mdot"] = (bh_mdot[gid] * MDOT_UNIT).astype(np.float32)
        payload[f"s{snap:03d}_mbh"] = (bh_mass[gid] * mu).astype(np.float32)
        print(f"[snap{snap:03d}] z={z:.2f} cached {gid.size} halos", flush=True)
    np.savez_compressed(CACHE, **payload)
    return payload


def lam_of(payload, snap):
    md = payload[f"s{snap:03d}_mdot"].astype(np.float64)
    mb = payload[f"s{snap:03d}_mbh"].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = md / (EDD_COEFF * mb)
    return lam, mb, np.isfinite(lam) & (lam > 0) & (mb > 0)


def test_sfr_matched(payload) -> None:
    print("\n=== Test 1: f_esc jump across lambda=0.03 at fixed (M200, SFR) ===")
    print(f"{'z':>6} {'unmatched':>10} {'SFR-matched':>12} {'cells':>6} {'coherent':>9}")
    for snap in SNAPS:
        z = float(payload[f"s{snap:03d}_z"])
        lm = payload[f"s{snap:03d}_logm"].astype(np.float64)
        fe = payload[f"s{snap:03d}_fesc"].astype(np.float64)
        sfr = payload[f"s{snap:03d}_sfr"].astype(np.float64)
        lam, mb, live = lam_of(payload, snap)
        base = (lm >= BAND[0]) & (lm < BAND[1]) & live & (sfr > 0)
        if base.sum() < 500:
            continue
        hi = base & (lam >= BREAK_LAMBDA)
        lo = base & (lam < BREAK_LAMBDA)
        if hi.sum() < MIN_SIDE or lo.sum() < MIN_SIDE:
            continue
        unmatched = np.median(fe[hi]) - np.median(fe[lo])
        lsfr = np.log10(sfr[base])
        diffs = []
        for m_lo in np.arange(BAND[0], BAND[1], 0.25):
            for s_lo in np.arange(np.floor(lsfr.min() * 2) / 2, lsfr.max(), 0.5):
                cell = base & (lm >= m_lo) & (lm < m_lo + 0.25)
                cell &= (sfr > 0)
                with np.errstate(divide="ignore"):
                    ls = np.where(sfr > 0, np.log10(np.maximum(sfr, 1e-30)), -np.inf)
                cell &= (ls >= s_lo) & (ls < s_lo + 0.5)
                chi_, clo = cell & (lam >= BREAK_LAMBDA), cell & (lam < BREAK_LAMBDA)
                if chi_.sum() >= MIN_SIDE and clo.sum() >= MIN_SIDE:
                    diffs.append(np.median(fe[chi_]) - np.median(fe[clo]))
        if diffs:
            diffs = np.asarray(diffs)
            coherent = np.mean(diffs > 0)
            print(f"{z:6.2f} {unmatched:10.3f} {np.median(diffs):12.3f} {diffs.size:6d} {coherent:9.2f}")
        else:
            print(f"{z:6.2f} {unmatched:10.3f} {'(no cells)':>12}")


def test_luminosity_collapse(payload) -> None:
    print("\n=== Test 2: separation of M_BH terciles in lambda vs in L_AGN ===")
    print("metric: mean |median-f_esc gap between top and bottom M_BH tercile|")
    print("        averaged over interior bins with >=25 halos in every tercile")
    cmap, norm = redshift_cmap_norm()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"wspace": 0.26})
    print(f"{'z':>6} {'sep(lambda)':>12} {'sep(L_AGN)':>12} {'verdict':>28}")
    for snap in SNAPS:
        z = float(payload[f"s{snap:03d}_z"])
        lm = payload[f"s{snap:03d}_logm"].astype(np.float64)
        fe = payload[f"s{snap:03d}_fesc"].astype(np.float64)
        lam, mb, live = lam_of(payload, snap)
        base = (lm >= BAND[0]) & (lm < BAND[1]) & live
        if base.sum() < 2000:
            continue
        color = cmap(norm(z))
        seps = {}
        for ax, (tag, xval, edges) in zip(axes, (
            ("lambda", lam, np.logspace(-2.7, -0.3, 9)),
            ("L_AGN", lam * mb * 1.26e38, np.logspace(42.0, 44.6, 9)),
        )):
            xc = np.sqrt(edges[1:] * edges[:-1])
            gaps = []
            for style, pick in (("-", "lo"), ("--", "hi")):
                med = np.full(xc.size, np.nan)
                for i, (a_, b_) in enumerate(zip(edges[:-1], edges[1:])):
                    inb = base & (xval >= a_) & (xval < b_)
                    if inb.sum() < 3 * MIN_SIDE:
                        continue
                    q33, q67 = np.percentile(mb[inb], [33.3, 66.7])
                    sel = inb & ((mb <= q33) if pick == "lo" else (mb >= q67))
                    if sel.sum() >= MIN_SIDE:
                        med[i] = np.median(fe[sel])
                ok = np.isfinite(med)
                ax.plot(xc[ok], med[ok], style, lw=1.4, color=color)
                gaps.append(med)
            gap = np.abs(gaps[1] - gaps[0])
            seps[tag] = np.nanmean(gap)
        verdict = "L_AGN collapses better" if seps["L_AGN"] < seps["lambda"] else "lambda collapses better"
        print(f"{z:6.2f} {seps['lambda']:12.4f} {seps['L_AGN']:12.4f} {verdict:>28}")
    for ax, xl in zip(axes, (r"$\lambda_{\rm Edd}$", r"$L_{\rm AGN}\propto\lambda M_{\rm BH}$ [erg s$^{-1}$]")):
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel(r"median $f_{\rm esc}$ (resolved)")
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[0].set_title("solid: bottom / dashed: top $M_{\\rm BH}$ tercile", fontsize=8.2)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.16, top=0.86)
    pos = axes[1].get_position()
    cax = fig.add_axes([pos.x0, pos.y1 + 0.02, pos.width, 0.025])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)
    out = OUT_DIR / "check_C_luminosity_collapse.png"
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"[write] {out}")


def test_agn_vs_stellar_budget(payload) -> None:
    print("\n=== Context: AGN ionizing output vs stellar, at the break ===")
    print("L_AGN = 0.9 * obsc * lambda * L_Edd;  Ndot_AGN ~ 0.3*L/30eV (rough)")
    for snap in (92, 121):
        z = float(payload[f"s{snap:03d}_z"])
        lm = payload[f"s{snap:03d}_logm"].astype(np.float64)
        ndot = payload[f"s{snap:03d}_ndot"].astype(np.float64)
        lam, mb, live = lam_of(payload, snap)
        base = (lm >= BAND[0]) & (lm < BAND[1]) & live
        mbh_med = np.median(mb[base])
        ndot_med = np.median(ndot[base & (ndot > 0)])
        ledd = 1.26e38 * mbh_med
        for lam0 in (0.01, BREAK_LAMBDA, 0.1):
            lpre = 0.9 * lam0 * ledd
            obsc = 0.3 * (lpre / 1e46) ** 0.07
            lagn = obsc * lpre
            nagn = 0.3 * lagn / (30 * 1.602e-12)
            print(f"z={z:.2f} lam={lam0:5.3f}: L_AGN={lagn:.2e} erg/s  "
                  f"Ndot_AGN~{nagn:.2e} vs stellar median {ndot_med:.2e}  "
                  f"ratio {nagn / ndot_med:.3f}")


def main() -> None:
    payload = build_cache()
    test_sfr_matched(payload)
    test_luminosity_collapse(payload)
    test_agn_vs_stellar_budget(payload)


if __name__ == "__main__":
    main()
