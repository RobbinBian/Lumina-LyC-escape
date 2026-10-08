#!/usr/bin/env python3
"""Does AGN activity track LyC escape at fixed halo mass?

For halos in the AGN-relevant mass range, split each halo-mass bin by the
central black-hole accretion rate (GroupBHMdot quartiles) and compare the
resolved f_esc distributions. A direct test of the interpretation that the
f_esc upturn near M_200 ~ 1e11 Msun is associated with AGN feedback.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm, paper_inset_colorbar
from scipy.stats import ks_2samp

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_simpath  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_global_emissivity_overview import cosmic_time_gyr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
# v11: added the group-summed BH_MdotBondi field (mdotbondi), needed for the
# S = Mdot/MdotBondi > 0.95 overlay on the mass-grid figure. Renamed rather
# than adding a force=True call so a stale v10 cache missing the new field
# cannot be silently loaded.
CACHE = CACHE_DIR / "bh_activity_fesc_split_v11_lowmass_dustfree_all15.npz"
# --compare: the same measurement on gid-matched halos of both radiative
# transfer configurations, so the accretion-state signal can be read with and
# without dust.  Kept in its own cache because it carries two f_esc columns.
COMPARE_CACHE = CACHE_DIR / "bh_activity_fesc_dustcompare_v1_all14.npz"

# 2026-07-27: every snapshot that can support this measurement. It needs
# GroupBHMdot from the simulation group catalog (so 48/74/80 are out: their
# subfind tree is gone) and enough halos above 10^10.5 to fill quartiles (so
# z>7 is out). Low-mass incompleteness of the z<4.75 backfill does not matter
# here -- only M200 > 10^10.5 is used.
# 2026-08-09: 126/136 dropped. They sit past the z=4.75 transition to an
# imposed uniform UV background, where the f_esc-M200 relation itself
# inverts, so plotting them on the same redshift continuum contradicts the
# paper's own policy (Section 2) of restricting continuous-trend statements
# to z >= 4.75. Their Delta f_esc ~ 0 was carrying the "switches off by z=4"
# claim on its own, while z=4.75 still shows +0.096 at logM = 11.38.
# 2026-08-19: 102/106 ADDED. They were held out while their catalogs were
# being rebuilt. Both are now promoted in catalogs_newgc (25.83M/27.26M rows)
# and clear both checks: _diag_vintage_crossing.py gives 0.00% of Ndot_int>0
# rows on star-free groups and a bit-identical M_200 against the group
# catalogue, and _diag_gid_gaps.py puts their largest contiguous gid gap at
# 180k/206k, on the same smooth trend as 97 (131k) and 111 (236k), not the
# 15.6M/7.5M an older note claimed. Their 1e8-1e9 Msun share is 8.5%/7.8%,
# likewise on trend between 97 (9.0%) and 111 (6.9%).
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# Verified rather than assumed: snap057 (z=8.9) and snap074 (z=7.5) have
# 28,699 and 144,909 halos above 10^10.5 Msun and readable group tables,
# so they do populate the bins. 066 (z=8.0) added 2026-08-27, now computed
# and complete (0.85 star-proxy ratio). Still unusable: 080 and 048
# (subfind tree gone), 086 (excluded paper-wide), 024/036 (too few
# massive halos at z >= 11.9).
REF_SNAP = 92  # epoch shown in the left panel
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
# 2026-08-09: the old window was a bare np.arange(10.5, 12.55, 0.25) with no
# stated reason. It is now a lower cut only. LOGM_MIN = 9.5 reaches well below
# the mass where IllustrisTNG seeds black holes (~10^10.87, where the
# occupation fraction runs 1.1% at 10^10.25-10^10.5, 11.6% at 10^10.5-10^10.75
# and 78% at 10^10.75-10^11), so the onset is measured rather than assumed,
# and the top edge sits above the most massive halo in the box (10^13.2 at
# z = 4.75) so nothing is discarded.
LOGM_MIN = 9.5
LOGM_EDGES = np.arange(LOGM_MIN, 13.75, 0.25)
# Arepo/TNG code units: GroupBHMdot is in 1e10 Msun / (0.978 Gyr / h).
MDOT_UNIT_MSUN_PER_YR = 1.0e10 / (0.978e9)
# Eddington rate per Msun of black hole: Mdot_Edd = L_Edd / (eps_r c^2).
# 2026-08-14: was 2.2e-8, i.e. eps_r = 0.1, which is not what the simulation
# ran. Lumina sets BlackHoleRadiativeEfficiency = 0.2 (confirmed in
# /orcd/data/mvogelsb/005/Lumina/Lumina_simulation_codes/{above,below}_z4p75/
# param.txt, identical in both branches), and arepo's own
# blackhole_mdot_eddington() divides by exactly that parameter. Using 0.1
# understated every lambda_Edd on these axes by a factor of two.
BH_RADIATIVE_EFFICIENCY = 0.2
EDD_COEFF_MSUN_PER_YR = 1.11e-8  # per Msun of BH, eps_r = 0.2
# 2026-08-14: was SPLIT_LAMBDA = 0.01, annotated as the TNG kinetic/quasar
# feedback threshold. That was wrong twice over. The simulation's actual
# switch is mass-dependent, chi = min[0.002 (M_BH/1e8 Msun)^2, 0.1]
# (BH_ADIOS_WIND_WITH_VARIABLE_QUASARTHRESHOLD; criterion and parameters
# confirmed from the snapshot headers' Config/Parameters groups), which for
# the near-seed-mass black holes on these axes evaluates to chi ~ 3e-7 --
# every black hole plotted is in the thermal (quasar) mode, and no
# kinetic/quasar comparison exists here at all. And the measured break of
# the f_esc(lambda) relation sits at 0.035-0.066 (logistic midpoints,
# moving right with decreasing z), not at 0.01. The split below is a fixed
# working point just under the measured break, so the two sides read
# "below/above the onset of the rise". It is NOT a model threshold.
SPLIT_LAMBDA = 0.03
# Fitted range of the break midpoint across snapshots (z=7.46 -> 4.75).
BREAK_BAND = (0.035, 0.066)
# The only hard discontinuity the source model places inside this axis: below
# this ratio the radiative transfer injects no AGN luminosity at all (the
# radiatively-inefficient branch of RT_get_agn_luminosity, which collapses to
# exactly zero because RadioFeedbackFactor = 1). Unlike the feedback-mode
# switch it carries no M_BH scaling, so it sits at the same place for every
# black hole. Drawn to let the reader check that f_esc does not respond to it.
RT_RADIATION_LAMBDA = 0.002
# Below this the accretion model throttles the Bondi rate (the pressure
# criterion of Config.sh, verified against the source: mdot *= (P/P_th)^2
# whenever the ambient pressure falls under P_th = Ref_BH_Pressure *
# M_BH/Ref_BH_Mass). The rolloff is gradual, so the boundary is set where the
# throttled fraction of halos falls under 1%, not where the median recovers.
# Measured per black hole as Mdot/MdotBondi over the whole box: the median
# returns to unity already at 0.014, but 23% of halos are still throttled
# between there and 0.022. The 0.022 boundary comes out identical at all
# seven redshifts and in all three mass bands, because these black holes all
# sit near the seed mass and so share one threshold. Unlike fig21g-k this
# figure keeps the throttled halos, so the shading marks a region where the
# x coordinate itself is set by the accretion model rather than by Bondi
# inflow. Shaded rather than lined because it is a rolloff, not a switch.
# The ratio itself was briefly drawn over these panels on a second y axis
# (bh_throttle_ratio_cache.py still builds it, and the numbers behind the
# 0.022 boundary come from there). Dropped: it crowded panels that already
# carry seven redshifts in two dust variants, and the shading plus the label
# say what the reader needs without it.
THROTTLE_CLEAR = 0.022
# Total escape fraction = f_esc^ISM * resolved f_esc (paper notation).
F_ESC_ISM = 0.18
MIN_PER_QUARTILE = 25
# Reference halo-mass band and Eddington-ratio binning of the left panel.
REF_MASS = (10.75, 11.25)
LAMBDA_EDGES = np.logspace(-3.2, -0.4, 11)


FRAME_LW = 1.45
# fig06c line treatment: thick colour lines on a white outline, no
# markers, over a faint horizontal grid.
LINE_EDGE = "white"
PANEL_GRID = "#e3e7ee"
MASS_GRID_LW = 2.65
MASS_GRID_COUNT_LW = 2.0


def line_outline(lw: float, extra: float = 1.35) -> list[pe.AbstractPathEffect]:
    return [pe.Stroke(linewidth=float(lw) + float(extra), foreground=LINE_EDGE),
            pe.Normal()]


def setup_style() -> None:
    # House style, shared with fig5/fig6 and the restyled fig09c/fig19/fig20.
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.labelsize": 10.7,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
            "axes.linewidth": FRAME_LW,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def group_table_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def read_catalog(snap: int, variant: str):
    """gid, M_200 [Msun] and resolved f_esc over the AGN-relevant mass range."""
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5", "r") as f:
        z = float(f.attrs["Redshift"])
        mass_unit = 1.0e10 / float(f.attrs["HubbleParam"])
        gid = np.asarray(f["gid"][:], dtype=np.int64)
        m200 = np.asarray(f["M_200"][:], dtype=np.float64) * mass_unit
        fesc = np.clip(np.asarray(f["f_esc"][:], dtype=np.float64), 0.0, 1.0)
    sel = m200 >= 10.0 ** LOGM_MIN  # lower cut only, nothing trimmed at the top
    return gid[sel], m200[sel], fesc[sel], z, mass_unit


def read_bh(snap: int, gid: np.ndarray, mass_unit: float):
    with h5py.File(group_table_path(snap), "r") as g:
        # Massive FoF groups sit at low gid; one contiguous read suffices.
        bh_mdot = np.asarray(g["Group/GroupBHMdot"][: int(gid.max()) + 1], dtype=np.float64)
        bh_mass = np.asarray(g["Group/GroupBHMass"][: int(gid.max()) + 1], dtype=np.float64)
    return bh_mdot[gid], bh_mass[gid] * mass_unit


def read_bh_mdotbondi_sum(snap: int, gid: np.ndarray) -> np.ndarray:
    """Group-summed BH_MdotBondi for gid, in the same raw code units as
    GroupBHMdot, so mdot_raw / mdotbondi_raw is directly the throttle ratio.

    The group catalogue has no GroupBHMdotBondi field (verified: only
    GroupBHMass and GroupBHMdot exist), so this sums PartType5/BH_MdotBondi
    per FoF group by hand from GroupLenType/GroupOffsetType, the same
    reduceat-by-cumsum trick as bh_throttle_ratio_cache.py.
    """
    hi = int(gid.max()) + 1
    with h5py.File(group_table_path(snap), "r") as f:
        lent5 = f["Group/GroupLenType"][:hi, 5].astype(np.int64)
        offt5 = f["Group/GroupOffsetType"][:hi, 5].astype(np.int64)
    snap_file = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    with h5py.File(snap_file, "r") as f:
        bbondi = f["PartType5"]["BH_MdotBondi"][:].astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(bbondi)))
    starts, ends = offt5[gid], offt5[gid] + lent5[gid]
    return csum[ends] - csum[starts]


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        with np.load(CACHE) as data:
            return dict(data)
    payload: dict[str, np.ndarray] = {"logm_edges": LOGM_EDGES}
    for snap in SNAPS:
        cat = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
        with h5py.File(cat, "r") as f:
            z = float(f.attrs["Redshift"])
            h = float(f.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            gid = np.asarray(f["gid"][:], dtype=np.int64)
            m200 = np.asarray(f["M_200"][:], dtype=np.float64) * mass_unit
            fesc = np.clip(np.asarray(f["f_esc"][:], dtype=np.float64), 0.0, 1.0)
        sel = m200 >= 10.0 ** LOGM_MIN  # lower cut only, nothing trimmed at the top
        gid, m200, fesc = gid[sel], m200[sel], fesc[sel]
        print(f"[snap{snap:03d}] z={z:.3f}: {gid.size} halos in mass range, max gid {gid.max()}", flush=True)

        # DTM (dust) f_esc for the same gids, gid-matched so the mass-grid
        # dashed line is directly comparable to the dust-free solid line.
        with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5", "r") as f:
            gid_dt = np.asarray(f["gid"][:], dtype=np.int64)
            fesc_dt_all = np.clip(np.asarray(f["f_esc"][:], dtype=np.float64), 0.0, 1.0)
        common, i_df, i_dt = np.intersect1d(gid, gid_dt, return_indices=True)
        fesc_dtm = np.full(gid.size, np.nan, dtype=np.float64)
        fesc_dtm[i_df] = fesc_dt_all[i_dt]

        with h5py.File(group_table_path(snap), "r") as g:
            # Massive FoF groups sit at low gid; one contiguous read suffices.
            bh_mdot = np.asarray(g["Group/GroupBHMdot"][: int(gid.max()) + 1], dtype=np.float64)
            bh_mass = np.asarray(g["Group/GroupBHMass"][: int(gid.max()) + 1], dtype=np.float64)
        mdot = bh_mdot[gid]
        mbh = bh_mass[gid] * mass_unit
        mdotbondi = read_bh_mdotbondi_sum(snap, gid)

        # float32: the window now reaches 10^9.5, so float64 would make the
        # payload several GB. Medians and ratios do not need the precision.
        payload[f"snap{snap:03d}_z"] = np.asarray(z)
        payload[f"snap{snap:03d}_logm"] = np.log10(m200).astype(np.float32)
        payload[f"snap{snap:03d}_fesc"] = fesc.astype(np.float32)
        payload[f"snap{snap:03d}_fesc_dtm"] = fesc_dtm.astype(np.float32)
        payload[f"snap{snap:03d}_mdot"] = mdot.astype(np.float32)
        payload[f"snap{snap:03d}_mbh"] = mbh.astype(np.float32)
        payload[f"snap{snap:03d}_mdotbondi"] = mdotbondi.astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)
    return payload


def build_compare_cache(force: bool = False) -> dict[str, np.ndarray]:
    """Dust-free and dust f_esc for the same halos, plus their accretion state.

    Both configurations run the same halo list, so the gid intersection is a
    formality at these masses; it is done anyway so that a partially rebuilt
    catalog cannot silently pair two different halo sets.
    """
    if COMPARE_CACHE.exists() and not force:
        with np.load(COMPARE_CACHE) as data:
            return dict(data)
    payload: dict[str, np.ndarray] = {"logm_edges": LOGM_EDGES}
    for snap in SNAPS:
        gid_df, m200_df, fesc_df, z, mass_unit = read_catalog(snap, "dustfree")
        gid_dt, _, fesc_dt, _, _ = read_catalog(snap, "dtm")
        common, i_df, i_dt = np.intersect1d(gid_df, gid_dt, return_indices=True)
        print(
            f"[snap{snap:03d}] z={z:.3f}: matched {common.size} halos "
            f"(dustfree {gid_df.size} / dtm {gid_dt.size})",
            flush=True,
        )
        mdot, mbh = read_bh(snap, common, mass_unit)
        payload[f"snap{snap:03d}_z"] = np.asarray(z)
        payload[f"snap{snap:03d}_logm"] = np.log10(m200_df[i_df])
        payload[f"snap{snap:03d}_fesc_dustfree"] = fesc_df[i_df]
        payload[f"snap{snap:03d}_fesc_dtm"] = fesc_dt[i_dt]
        payload[f"snap{snap:03d}_mdot"] = mdot
        payload[f"snap{snap:03d}_mbh"] = mbh
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = COMPARE_CACHE.with_name(f"{COMPARE_CACHE.stem}.tmp{COMPARE_CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(COMPARE_CACHE)
    print(f"[write] {COMPARE_CACHE}", flush=True)
    return payload


def quartile_split_medians(logm: np.ndarray, fesc: np.ndarray, mdot: np.ndarray):
    centers = 0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:])
    out = {k: np.full((len(centers), 3), np.nan) for k in ("hi", "lo")}
    ks_p = np.full(len(centers), np.nan)
    for i, (lo_e, hi_e) in enumerate(zip(LOGM_EDGES[:-1], LOGM_EDGES[1:])):
        in_bin = (logm >= lo_e) & (logm < hi_e)
        if np.count_nonzero(in_bin) < 4 * MIN_PER_QUARTILE:
            continue
        md, fe = mdot[in_bin], fesc[in_bin]
        q25, q75 = np.percentile(md, [25.0, 75.0])
        lo_sel, hi_sel = md <= q25, md >= q75
        if np.count_nonzero(lo_sel) < MIN_PER_QUARTILE or np.count_nonzero(hi_sel) < MIN_PER_QUARTILE:
            continue
        out["lo"][i] = np.percentile(fe[lo_sel], [16.0, 50.0, 84.0])
        out["hi"][i] = np.percentile(fe[hi_sel], [16.0, 50.0, 84.0])
        ks_p[i] = ks_2samp(fe[lo_sel], fe[hi_sel]).pvalue
    return centers, out, ks_p


def plot(payload: dict[str, np.ndarray]) -> None:
    """Left: the quartile split at the reference epoch. Right: the split
    itself, for every usable snapshot.

    An earlier version put one panel per redshift, which forced a choice of
    two to four epochs and still could not show when the high-mass ordering
    reverses. Plotting the median difference (weak minus rapid accretors)
    against mass puts every snapshot in one panel, and the sign change is
    then read directly off the zero line.
    """
    setup_style()
    cmap, norm = redshift_cmap_norm()
    fig, (ax_a, ax_d) = plt.subplots(1, 2, figsize=(7.05, 2.95),
                                     gridspec_kw={"wspace": 0.24})

    # Left: every redshift, one mass band. Colour encodes redshift in BOTH
    # panels so they share the colorbar; an earlier version coloured the left
    # panel by mass instead, which forced it down to a single epoch and made
    # the two halves of the figure speak different languages. The mass
    # dependence is the right panel's job.
    lam_edges = LAMBDA_EDGES
    lam_c = np.sqrt(lam_edges[1:] * lam_edges[:-1])
    # Halos with no black hole have no Eddington ratio, so their median
    # is parked on the left spine rather than at an invented x value.
    x_dorm = lam_edges[0] / 3.0
    for snap in SNAPS:
        z = float(payload[f"snap{snap:03d}_z"])
        lm_s = payload[f"snap{snap:03d}_logm"]
        fe_s = payload[f"snap{snap:03d}_fesc"]
        md_s = payload[f"snap{snap:03d}_mdot"] * MDOT_UNIT_MSUN_PER_YR
        mb_s = payload[f"snap{snap:03d}_mbh"]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam_s = md_s / (EDD_COEFF_MSUN_PER_YR * mb_s)
        live_s = np.isfinite(lam_s) & (lam_s > 0)
        base = (lm_s >= REF_MASS[0]) & (lm_s < REF_MASS[1])
        if np.count_nonzero(base) < 400:
            continue
        color = cmap(norm(z))
        med = np.array([
            np.median(fe_s[base & live_s & (lam_s >= a_) & (lam_s < b_)])
            if np.count_nonzero(base & live_s & (lam_s >= a_) & (lam_s < b_)) >= MIN_PER_QUARTILE
            else np.nan
            for a_, b_ in zip(lam_edges[:-1], lam_edges[1:])])
        # Marker area tracks the number of halos in each lambda bin, because
        # the kinetic side is sparse (only ~5% of this mass band sits below the
        # threshold at z=6.3): without it the reader cannot tell which parts of
        # the curve rest on 1e5 halos and which on a few hundred.
        cnt = np.array([
            np.count_nonzero(base & live_s & (lam_s >= a_) & (lam_s < b_))
            for a_, b_ in zip(lam_edges[:-1], lam_edges[1:])], dtype=float)
        ok = np.isfinite(med)
        ax_a.plot(lam_c[ok], med[ok], "-", lw=1.4, color=color)
        ax_a.scatter(lam_c[ok], med[ok], s=np.clip(2.5 * np.sqrt(cnt[ok]), 4.0, 42.0),
                     color=color, lw=0, zorder=3)
        nobh = base & (mb_s <= 0)
        if np.count_nonzero(nobh) >= MIN_PER_QUARTILE:
            ax_a.plot([x_dorm], [np.median(fe_s[nobh])], marker="s", ms=4.0,
                      color=color, lw=0, clip_on=False, zorder=4)
    ax_a.axvline(SPLIT_LAMBDA, color="0.45", lw=0.8, ls="--")
    ax_a.text(SPLIT_LAMBDA * 1.25, 0.06, "$\\lambda_{\\rm Edd}=0.03$ split",
              fontsize=6.0, color="0.35", ha="left", va="bottom")
    ax_a.set_xscale("log")
    ax_a.set_xlim(x_dorm, lam_edges[-1])
    ax_a.set_ylim(0.0, 1.0)
    ax_a.set_xlabel(r"$\lambda_{\rm Edd} = \dot M_{\rm BH}/\dot M_{\rm Edd}$")
    ax_a.set_ylabel(r"median $f_{\rm esc}^{\rm resolved}$")
    ax_a.set_title(
        rf"$10^{{{REF_MASS[0]:.2f}}}$-$10^{{{REF_MASS[1]:.2f}}}\,M_\odot$",
        fontsize=7.5, pad=6.0)
    ax_a.tick_params(which="both", direction="in", top=True, right=True)
    ax_a.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))

    # Right: the same quantity the left panel establishes, applied across mass
    # and redshift -- the change in median f_esc on crossing the TNG feedback
    # threshold. An earlier version differenced the top and bottom Mdot
    # quartiles, which mixed a statistical ranking into a figure whose other
    # half is expressed in physical units, and imposed a 25% cut of our own.
    for snap in SNAPS:
        z = float(payload[f"snap{snap:03d}_z"])
        lm_s = payload[f"snap{snap:03d}_logm"]
        fe_s = payload[f"snap{snap:03d}_fesc"]
        md_s = payload[f"snap{snap:03d}_mdot"] * MDOT_UNIT_MSUN_PER_YR
        mb_s = payload[f"snap{snap:03d}_mbh"]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam_s = md_s / (EDD_COEFF_MSUN_PER_YR * mb_s)
        live_s = np.isfinite(lam_s) & (lam_s > 0)
        cent = 0.5 * (LOGM_EDGES[1:] + LOGM_EDGES[:-1])
        diff = np.full(cent.size, np.nan)
        pval = np.full(cent.size, np.nan)
        n_kin = np.zeros(cent.size)
        for i, (lo_e, hi_e) in enumerate(zip(LOGM_EDGES[:-1], LOGM_EDGES[1:])):
            in_bin = (lm_s >= lo_e) & (lm_s < hi_e) & live_s
            hi_l = in_bin & (lam_s >= SPLIT_LAMBDA)
            lo_l = in_bin & (lam_s < SPLIT_LAMBDA)
            if (np.count_nonzero(hi_l) < MIN_PER_QUARTILE
                    or np.count_nonzero(lo_l) < MIN_PER_QUARTILE):
                continue
            diff[i] = np.median(fe_s[hi_l]) - np.median(fe_s[lo_l])
            pval[i] = ks_2samp(fe_s[lo_l], fe_s[hi_l]).pvalue
            n_kin[i] = np.count_nonzero(lo_l)
        ok = np.isfinite(diff)
        xx = 10.0**cent
        ax_d.plot(xx[ok], diff[ok], "-", lw=1.5, color=cmap(norm(z)))
        # No significance markers: with 1e5-1e6 halos per bin a KS test rejects
        # a common distribution essentially always (p underflows to 0 in places),
        # so the marker would report sample size rather than anything useful.
        # The effect size plotted here is the informative quantity.
        # Filled where the kinetic mode is well sampled, open where it rests on
        # fewer than 200 halos -- above ~10^11.5 almost every black hole is in
        # the quasar mode, so those points are the fragile ones.
        solid = ok & (n_kin >= 200)
        thin = ok & (n_kin < 200)
        ax_d.plot(xx[solid], diff[solid], "o", ms=3.2, lw=0, color=cmap(norm(z)))
        ax_d.plot(xx[thin], diff[thin], "o", ms=3.2, mfc="white",
                  mec=cmap(norm(z)), mew=0.9, lw=0)
    ax_d.axhline(0.0, color="0.5", lw=0.8)
    # Open-vs-filled meaning (kinetic mode sampled by <200 halos) is explained
    # in the caption, not on the panel.
    ax_d.set_xscale("log")
    ax_d.set_xlim(10.0 ** LOGM_EDGES[0], 10.0 ** LOGM_EDGES[-1])
    ax_d.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax_d.set_ylabel(r"$\Delta f_{\rm esc}$ (rapid $-$ slow accretors)")
    ax_d.tick_params(which="both", direction="in", top=True, right=True)

    pos = ax_d.get_position()
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.155, top=0.855)
    pos = ax_d.get_position()
    cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.018])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                        orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS); cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top"); cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig21_bh_activity_fesc_split.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    # Sync explicitly: this figure previously had no copy step, so text/fig
    # silently kept an older render.
    import shutil

    text_fig = ROOT / "text" / "fig" / "fig21_bh_activity_fesc_split.pdf"
    shutil.copy2(out.with_suffix(".pdf"), text_fig)
    print(f"[sync] {text_fig}", flush=True)


def eddington_ratio(payload: dict[str, np.ndarray], snap: int):
    md = payload[f"snap{snap:03d}_mdot"] * MDOT_UNIT_MSUN_PER_YR
    mb = payload[f"snap{snap:03d}_mbh"]
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = md / (EDD_COEFF_MSUN_PER_YR * mb)
    return lam, np.isfinite(lam) & (lam > 0)


def mode_difference(logm: np.ndarray, fesc: np.ndarray, lam: np.ndarray, live: np.ndarray):
    """Median f_esc above minus below the SPLIT_LAMBDA divide, per mass bin.

    Returns the difference and the kinetic-side count, which is what decides
    whether a point is trustworthy at the massive end.
    """
    cent = 0.5 * (LOGM_EDGES[1:] + LOGM_EDGES[:-1])
    diff = np.full(cent.size, np.nan)
    n_kin = np.zeros(cent.size)
    finite = np.isfinite(fesc)  # DTM carries NaN for the few gid-unmatched halos
    for i, (lo_e, hi_e) in enumerate(zip(LOGM_EDGES[:-1], LOGM_EDGES[1:])):
        in_bin = (logm >= lo_e) & (logm < hi_e) & live & finite
        hi_l = in_bin & (lam >= SPLIT_LAMBDA)
        lo_l = in_bin & (lam < SPLIT_LAMBDA)
        if (np.count_nonzero(hi_l) < MIN_PER_QUARTILE
                or np.count_nonzero(lo_l) < MIN_PER_QUARTILE):
            continue
        diff[i] = np.median(fesc[hi_l]) - np.median(fesc[lo_l])
        n_kin[i] = np.count_nonzero(lo_l)
    return cent, diff, n_kin


def plot_compare(payload: dict[str, np.ndarray]) -> None:
    """The accretion-state signal of Figure 17, with and without dust.

    Left and middle repeat the two panels of the paper figure for gid-matched
    halos of both radiative transfer configurations (solid: dust-free, dashed:
    dust).  Right gives the reason the two agree where they agree: the LyC dust
    transmission of the same halos, split by feedback mode, which stays within
    a per cent of unity below ~10^11.3 Msun and only bites above it.
    """
    setup_style()
    cmap, norm = redshift_cmap_norm()
    fig, (ax_a, ax_d, ax_t) = plt.subplots(1, 3, figsize=(10.4, 3.05),
                                           gridspec_kw={"wspace": 0.27})
    lam_c = np.sqrt(LAMBDA_EDGES[1:] * LAMBDA_EDGES[:-1])
    summary: list[str] = []

    for snap in SNAPS:
        z = float(payload[f"snap{snap:03d}_z"])
        lm = payload[f"snap{snap:03d}_logm"]
        lam, live = eddington_ratio(payload, snap)
        color = cmap(norm(z))
        base = (lm >= REF_MASS[0]) & (lm < REF_MASS[1])
        if np.count_nonzero(base) < 400:
            continue

        # (a) The lambda_Edd relation, both configurations.
        for variant, style in (("dustfree", "-"), ("dtm", "--")):
            fe = payload[f"snap{snap:03d}_fesc_{variant}"]
            med = np.array([
                np.median(fe[base & live & (lam >= a_) & (lam < b_)])
                if np.count_nonzero(base & live & (lam >= a_) & (lam < b_)) >= MIN_PER_QUARTILE
                else np.nan
                for a_, b_ in zip(LAMBDA_EDGES[:-1], LAMBDA_EDGES[1:])])
            ok = np.isfinite(med)
            ax_a.plot(lam_c[ok], med[ok], style, lw=1.35, color=color)

        # (b) The mode difference, both configurations.  Dust is carried by the
        # line style alone; filled versus open keeps the meaning it has in the
        # paper figure, a kinetic side sampled by at least 200 halos.
        diffs = {}
        for variant, style in (("dustfree", "-"), ("dtm", "--")):
            fe = payload[f"snap{snap:03d}_fesc_{variant}"]
            cent, diff, n_kin = mode_difference(lm, fe, lam, live)
            diffs[variant] = diff
            ok = np.isfinite(diff)
            xx = 10.0**cent
            ax_d.plot(xx[ok], diff[ok], style, lw=1.4, color=color)
            solid = ok & (n_kin >= 200)
            thin = ok & (n_kin < 200)
            ax_d.plot(xx[solid], diff[solid], "o", ms=3.0, lw=0, color=color)
            ax_d.plot(xx[thin], diff[thin], "o", ms=3.0, lw=0, mfc="white",
                      mec=color, mew=0.9)

        # (c) Dust transmission of the same halos, per mode.
        fe_df = payload[f"snap{snap:03d}_fesc_dustfree"]
        fe_dt = payload[f"snap{snap:03d}_fesc_dtm"]
        with np.errstate(divide="ignore", invalid="ignore"):
            trans = np.where(fe_df > 0.0, fe_dt / fe_df, np.nan)
        cent = 0.5 * (LOGM_EDGES[1:] + LOGM_EDGES[:-1])
        for mode, style in (("quasar", "-"), ("kinetic", "--")):
            keep = live & (lam >= SPLIT_LAMBDA if mode == "quasar" else lam < SPLIT_LAMBDA)
            med = np.array([
                np.nanmedian(trans[keep & (lm >= lo_e) & (lm < hi_e)])
                if np.count_nonzero(keep & (lm >= lo_e) & (lm < hi_e)) >= MIN_PER_QUARTILE
                else np.nan
                for lo_e, hi_e in zip(LOGM_EDGES[:-1], LOGM_EDGES[1:])])
            ok = np.isfinite(med)
            ax_t.plot(10.0 ** cent[ok], med[ok], style, lw=1.35, color=color)

        band = base & live
        t_band = np.nanmedian(trans[band]) if np.count_nonzero(band) else np.nan
        with np.errstate(invalid="ignore"):
            d_df = np.nanmax(np.abs(diffs["dustfree"]))
            d_dt = np.nanmax(np.abs(diffs["dtm"]))
        summary.append(
            f"  z={z:5.2f}  band transmission={t_band:.3f}   "
            f"max |delta f_esc|: dust-free={d_df:.3f}  dust={d_dt:.3f}"
        )

    ax_a.axvline(SPLIT_LAMBDA, color="0.45", lw=0.8, ls=":")
    ax_a.text(SPLIT_LAMBDA * 1.25, 0.06, "$\\lambda_{\\rm Edd}=0.03$ split",
              fontsize=6.0, color="0.35", ha="left", va="bottom")
    ax_a.set_xscale("log")
    ax_a.set_xlim(LAMBDA_EDGES[0] / 1.5, LAMBDA_EDGES[-1])
    ax_a.set_ylim(0.0, 1.0)
    ax_a.set_xlabel(r"$\lambda_{\rm Edd} = \dot M_{\rm BH}/\dot M_{\rm Edd}$")
    ax_a.set_ylabel(r"median $f_{\rm esc}^{\rm resolved}$")
    ax_a.set_title(rf"$10^{{{REF_MASS[0]:.2f}}}$-$10^{{{REF_MASS[1]:.2f}}}\,M_\odot$",
                   fontsize=7.5, pad=6.0)
    ax_a.text(0.04, 0.055, "solid: dust free    dashed: dust", transform=ax_a.transAxes,
              ha="left", va="bottom", fontsize=6.4, color="0.35")

    ax_d.axhline(0.0, color="0.5", lw=0.8)
    ax_d.set_xscale("log")
    ax_d.set_xlim(10.0 ** LOGM_EDGES[0], 10.0 ** LOGM_EDGES[-1])
    ax_d.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax_d.set_ylabel(r"$\Delta f_{\rm esc}^{\rm resolved}$ (rapid $-$ slow accretors)")
    ax_d.text(0.04, 0.94, "solid: dust free    dashed: dust", transform=ax_d.transAxes,
              ha="left", va="top", fontsize=6.4, color="0.35")

    ax_t.axhline(1.0, color="0.5", lw=0.8)
    ax_t.set_xscale("log")
    ax_t.set_xlim(10.0 ** LOGM_EDGES[0], 10.0 ** LOGM_EDGES[-1])
    ax_t.set_ylim(0.0, 1.05)
    ax_t.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax_t.set_ylabel(r"$f_{\rm esc}^{\rm resolved}/f_{\rm esc}^{\rm resolved,\,dust free}$")
    ax_t.text(0.04, 0.115, "solid: rapid    dashed: slow accretors",
              transform=ax_t.transAxes, ha="left", va="bottom", fontsize=6.4, color="0.35")

    for ax in (ax_a, ax_d, ax_t):
        ax.tick_params(which="both", direction="in", top=True, right=True)
    ax_a.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax_t.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))

    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.15, top=0.855)
    pos = ax_t.get_position()
    cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.018])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                        orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS); cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top"); cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig21b_bh_activity_fesc_dust_compare.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print("[dust compare] reference band " +
          f"10^{REF_MASS[0]:.2f}-10^{REF_MASS[1]:.2f} Msun", flush=True)
    for line in summary:
        print(line, flush=True)
    print(f"[write] {out}", flush=True)


VIOLIN_MAX_N = 30_000  # per side, subsampled for the KDE -- the shape does
# not change past a few thousand points and 3e5 is slow to fit.
VIOLIN_HALF_WIDTH = 0.42
# fig21f places its violins on the same axis fig6 uses, linear in cosmic
# time with redshift labelled non-uniformly on top of it. In Gyr the 14
# snapshots are far more evenly spaced than they are in z (a 2.8x spread
# between the widest and narrowest gap against 13x), so violins survive
# the change. The narrowest gap is 0.052 Gyr, so a half-width of 0.024
# keeps neighbours from touching while staying close to the old density.
VIOLIN_HALF_WIDTH_GYR = 0.024
VIOLIN_Z_TICKS = (5, 6, 7, 8, 10, 12, 15)
VIOLIN_GYR_TICKS = (0.3, 0.5, 0.7, 1.0, 1.3)


def violin_time_x(z):
    """Same transform as fig6: negative cosmic time, so high z sits right."""
    return -cosmic_time_gyr(z)


def _half_violin(ax, x0: float, vals: np.ndarray, side: str, color, alpha: float,
                 scale: float = 1.0, half_width: float | None = None):
    """One half of a split violin: kinetic to the left of x0, quasar to the
    right, sharing the same center line so redshift stays a single x axis
    instead of a pair of dodged bars per epoch. ``scale`` rescales the
    resolved f_esc values plotted (e.g. F_ESC_ISM, to show total f_esc)."""
    from scipy.stats import gaussian_kde

    vals = vals[np.isfinite(vals)]
    if vals.size < 20:
        return None
    vals = np.clip(vals, 0.0, 1.0) * scale
    kde = gaussian_kde(vals)
    y = np.linspace(0.0, scale, 200)
    dens = kde(y)
    hw = VIOLIN_HALF_WIDTH if half_width is None else half_width
    dens = dens / dens.max() * hw
    base = np.full_like(y, x0)
    xs = x0 - dens if side == "left" else x0 + dens
    lo, hi = (xs, base) if side == "left" else (base, xs)
    ax.fill_betweenx(y, lo, hi, facecolor=color, edgecolor="0.15",
                     lw=0.7, alpha=alpha, zorder=2)
    return float(np.median(vals))


def plot_violin(payload: dict[str, np.ndarray]) -> None:
    """Full f_esc distributions, kinetic vs quasar mode, across every
    redshift the measurement supports, at the same reference band
    (10^10.75-10^11.25 Msun) used by the left panel of
    Figure~\\ref{fig:bh_activity_split}.

    Split violins (kinetic to the left of each redshift's tick, quasar to
    the right) so the whole SNAPS redshift range is one axis instead of a
    handful of separately chosen epochs -- the mode-difference figures only
    ever show the two medians, this shows what they are standing in for at
    every epoch, not a chosen few.
    """
    setup_style()
    cmap, norm = redshift_cmap_norm()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.05, 3.15))

    zs, zticks = [], []
    for i, snap in enumerate(SNAPS):
        z = float(payload[f"snap{snap:03d}_z"])
        zs.append(z)
        lm = payload[f"snap{snap:03d}_logm"].astype(np.float64)
        fe = payload[f"snap{snap:03d}_fesc"].astype(np.float64)
        md = payload[f"snap{snap:03d}_mdot"].astype(np.float64) * MDOT_UNIT_MSUN_PER_YR
        mb = payload[f"snap{snap:03d}_mbh"].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = md / (EDD_COEFF_MSUN_PER_YR * mb)
        live = np.isfinite(lam) & (lam > 0)
        base = (lm >= REF_MASS[0]) & (lm < REF_MASS[1]) & live
        color = cmap(norm(z))
        ax.axvline(i, color="0.85", lw=0.6, zorder=1)

        for mode, side, alpha in (("kinetic", "left", 0.50), ("quasar", "right", 0.95)):
            sel = base & ((lam < SPLIT_LAMBDA) if mode == "kinetic" else (lam >= SPLIT_LAMBDA))
            vals = fe[sel]
            if vals.size > VIOLIN_MAX_N:
                vals = rng.choice(vals, size=VIOLIN_MAX_N, replace=False)
            med = _half_violin(ax, i, vals, side, color, alpha)
            if med is not None:
                xa, xb = (i - VIOLIN_HALF_WIDTH, i) if side == "left" else (i, i + VIOLIN_HALF_WIDTH)
                ax.plot([xa, xb], [med, med], color="0.1", lw=1.6, zorder=3)
        zticks.append(f"$z={z:.2f}$")

    ax.set_xticks(range(len(SNAPS)))
    ax.set_xticklabels(zticks, fontsize=8.4)
    ax.set_xlim(-0.75, len(SNAPS) - 0.25)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(r"$f_{\rm esc}^{\rm resolved}$")
    ax.set_title(
        rf"$10^{{{REF_MASS[0]:.2f}}}$-$10^{{{REF_MASS[1]:.2f}}}\,M_\odot$, "
        r"left half $\lambda_{\rm Edd}<0.03$, right half $\geq 0.03$", fontsize=9.0, pad=6.0)
    ax.tick_params(which="both", direction="in", top=True, right=True)

    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="0.5", alpha=0.50, edgecolor="0.15", label=r"$\lambda_{\rm Edd}<0.03$"),
        Patch(facecolor="0.5", alpha=0.95, edgecolor="0.15", label=r"$\lambda_{\rm Edd}\geq0.03$"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.8,
              handlelength=1.4, borderpad=0.35, labelspacing=0.3)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.12, top=0.87)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig21e_bh_activity_fesc_violin.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    import shutil

    text_fig = ROOT / "text" / "fig" / "fig21e_bh_activity_fesc_violin.pdf"
    shutil.copy2(out.with_suffix(".pdf"), text_fig)
    print(f"[sync] {text_fig}", flush=True)


def plot_mode_diff(payload: dict[str, np.ndarray]) -> None:
    """Standalone version of the right panel of Figure~\\ref{fig:bh_activity_split}.

    Same measurement (median f_esc across the kinetic-to-quasar threshold,
    against halo mass, from 10^9.5 Msun to the top of the box), solid for
    the dust-free variant and dashed for DTM, both from the same gid-matched
    cache used by the mass-grid figure.
    """
    setup_style()
    cmap, norm = redshift_cmap_norm()
    fig, ax = plt.subplots(figsize=(3.6, 3.05))
    fig.subplots_adjust(left=0.185, right=0.97, bottom=0.155, top=0.845)

    x_max = 10.0 ** LOGM_EDGES[0]
    for snap in SNAPS:
        z = float(payload[f"snap{snap:03d}_z"])
        lm = payload[f"snap{snap:03d}_logm"]
        md = payload[f"snap{snap:03d}_mdot"] * MDOT_UNIT_MSUN_PER_YR
        mb = payload[f"snap{snap:03d}_mbh"]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = md / (EDD_COEFF_MSUN_PER_YR * mb)
        live = np.isfinite(lam) & (lam > 0)
        color = cmap(norm(z))

        for field, style in (("fesc", "-"), ("fesc_dtm", "--")):
            fe = payload[f"snap{snap:03d}_{field}"]
            cent, diff, n_kin = mode_difference(lm, fe, lam, live)
            ok = np.isfinite(diff)
            xx = 10.0 ** cent
            ax.plot(xx[ok], diff[ok], style, lw=1.5, color=color)
            solid_pts = ok & (n_kin >= 200)
            thin_pts = ok & (n_kin < 200)
            ax.plot(xx[solid_pts], diff[solid_pts], "o", ms=3.2, lw=0, color=color)
            ax.plot(xx[thin_pts], diff[thin_pts], "o", ms=3.2, lw=0, mfc="white",
                    mec=color, mew=0.9)
            if np.count_nonzero(ok):
                x_max = max(x_max, float(xx[ok].max()))

    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xscale("log")
    # Crop to where a point is actually drawn: above ~10^11.9 Msun no
    # snapshot has 25+ halos on both sides of the mode threshold in the same
    # bin, so the upper decade of LOGM_EDGES is empty and not worth showing.
    ax.set_xlim(10.0 ** LOGM_EDGES[0], x_max * 10.0 ** 0.15)
    ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax.set_ylabel(r"$\Delta f_{\rm esc}^{\rm resolved}$ (rapid $-$ slow accretors)")
    ax.tick_params(which="both", direction="in", top=True, right=True)

    variant_handles = [
        plt.Line2D([], [], color="0.25", lw=1.6, ls="-", label="Dust free"),
        plt.Line2D([], [], color="0.25", lw=1.6, ls="--", label="DTM"),
    ]
    ax.legend(handles=variant_handles, loc="upper left", fontsize=7.6,
              handlelength=1.7, borderpad=0.30, labelspacing=0.28, frameon=False)

    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.03])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                        orientation="horizontal")
    cbar.ax.xaxis.set_ticks_position("top"); cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)
    # Crop to the range actually plotted, same convention as fig21c, instead
    # of showing the full 5-15 scale when only SNAPS' 4.75-8.9 is used.
    zs = [float(payload[f"snap{s_:03d}_z"]) for s_ in SNAPS]
    zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
    cbar.ax.set_xlim(zlo, zhi)
    keep = [(t, l) for t, l in zip(REDSHIFT_TICKS, REDSHIFT_TICK_LABELS) if zlo <= t <= zhi]
    cbar.set_ticks([t for t, _ in keep])
    cbar.set_ticklabels([l for _, l in keep])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig21d_bh_activity_fesc_mode_diff.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    import shutil

    text_fig = ROOT / "text" / "fig" / "fig21d_bh_activity_fesc_mode_diff.pdf"
    shutil.copy2(out.with_suffix(".pdf"), text_fig)
    print(f"[sync] {text_fig}", flush=True)


# Spans the full window, from below the black-hole seeding mass to the most
# massive halo in the box. The first two panels are where the measurement
# switches on, the last is where the kinetic side runs out.
# 2026-08-11/12. Two changes from the earlier list.
#
# (1) It used to carry REF_MASS (10.75-11.25) as an extra entry laid on top
#     of an otherwise clean partition, so that band double-counted halos
#     with both of its neighbours and the grid read as mislabeled. Dropped.
#
# (2) Regrouped into low / intermediate / high (Aaron). The boundaries are
#     measured, not round numbers -- see the occupation and quasar-fraction
#     diagnostic:
#       * BH occupation is a step function in halo mass and is essentially
#         redshift-independent: it crosses 5% at logM = 10.56 and 95% at
#         logM = 10.94 at every epoch here. So 10.5 is where black holes
#         first exist at all, and the AGN mechanism simply cannot operate
#         below it (f_occ = 0.002 at z = 4.75, and the measured mode gap
#         there scatters around zero, -0.002 to +0.078, i.e. noise).
#       * Above logM = 11.5 escape has saturated: the median resolved
#         f_esc is 0.95-0.97 and the mode gap collapses to +0.003..+0.015,
#         because both modes are already near the ceiling. Essentially every
#         black hole there is also accreting in the quasar mode, so the
#         kinetic comparison sample runs out (0-88 halos per epoch).
#     Between them, 10.5-11.5, black holes are present and escape still has
#     headroom, which is where the whole effect lives (+0.078..+0.255).
#
# Cost of the 3-way grouping, for the record: the previous 4-band split
# resolved the peak (10^11.0-10^11.5, +0.325 at z = 5.0) separately from the
# saturated tail, whereas "intermediate" now averages the rising part in
# with the peak and reports +0.255 (at z = 6.0). Restore the 4-band version
# by splitting the intermediate entry at 11.00 if that resolution is wanted.
# The pooled "all halos" panel was dropped 2026-08-12: with the three groups
# separated it only re-showed their sum, which is dominated by the low group
# (it holds >90% of the halos) and so duplicated that panel closely.
MASS_GRID_BANDS = (
    (9.50, 10.50, "$M_{\\rm halo} < 10^{10.5}\\,{\\rm M}_\\odot$"),
    (10.50, 11.50, "$M_{\\rm halo} = 10^{10.5}$--$10^{11.5}\\,{\\rm M}_\\odot$"),
    (11.50, 13.50, "$M_{\\rm halo} \\geq 10^{11.5}\\,{\\rm M}_\\odot$"),
)
# Panel the kinetic/quasar threshold annotation goes in. It sat in the first
# panel while that was the pooled one; the intermediate group is where the
# mode contrast actually lives, so it belongs there now.
MASS_GRID_MODE_LABEL_PANEL = 1
# Outside-the-panel type (axis labels, tick labels) for the mass-grid
# figures, sized so it renders at the same on-page size as
# fig08c_mhalo_ndot_density_atlas.pdf (12.39pt effective) once LaTeX scales
# this PDF to \textwidth. Set here rather than in setup_style(), which is
# shared with the other Figure 21 panels in this file.
AXLABEL_FS = 12.88
TICKLABEL_FS = 11.27
# In-panel annotation type, kept in the same proportion to TICKLABEL_FS
# that fig08c uses (9.42 against 11.77, i.e. 0.80). These were left at
# 7.6/7.2 when the axis type was enlarged, so the legend read small
# against its own tick labels.
LEGEND_FS = 9.02


def plot_mass_grid(payload: dict[str, np.ndarray]) -> None:
    """Diagnostic: the left-panel measurement repeated in every mass band.

    Answers "why only one band?" and shows where the measurement switches on
    and where it runs out. Each panel carries a short attached counts panel
    (same convention as the bottom row of the global-emissivity overview),
    giving N_halo per Eddington-ratio bin rather than one pooled number, so
    the reader can see which points of the curve above it are trustworthy.
    """
    setup_style()
    cmap, norm = redshift_cmap_norm()
    lam_edges = LAMBDA_EDGES
    lam_c = np.sqrt(lam_edges[1:] * lam_edges[:-1])
    # No-black-hole dashes sit on the left spine (set as the panel's left
    # xlim below) and grow inward, so they stay inside the axes and never
    # overlap the y tick labels of the first column.
    x_dorm = lam_edges[0] / 3.0
    nobh_x0, nobh_x1 = x_dorm, x_dorm * 1.5

    # Single row: the three groups sit side by side, low to high across.
    ncol = 3
    nrow = int(np.ceil(len(MASS_GRID_BANDS) / ncol))
    fig = plt.figure(figsize=(7.05, 3.35 * nrow))
    # bottom/left raised from 0.075/0.095: this figure is saved without
    # bbox_inches="tight", so the margins are the only room the axis labels
    # get, and at the enlarged (fig08c-matched) type the old bottom margin
    # was ~0.25in, which clipped the lambda_Edd label off the canvas.
    # Margins are the only room the axis labels get: this figure is saved
    # without bbox_inches="tight".


    outer = fig.add_gridspec(nrow, ncol, wspace=0.0, hspace=0.0,
                             left=0.115, right=0.985, bottom=0.135, top=0.985)

    # Redshifts that actually put ink on the figure. SNAPS spans z = 5-15,
    # but the per-band guards below (fewer than 400 halos, fewer than two
    # finite median points) drop the high-z end, so the colourbar is
    # cropped to what is drawn rather than to SNAPS.
    drawn_z: list[float] = []
    ax0 = axc0 = None
    for i, (lo_m, hi_m, label) in enumerate(MASS_GRID_BANDS):
        inner = outer[i // ncol, i % ncol].subgridspec(
            2, 1, height_ratios=[1.0, 0.36], hspace=0.0)
        ax = fig.add_subplot(inner[0], sharey=ax0)
        axc = fig.add_subplot(inner[1], sharex=ax, sharey=axc0)
        if ax0 is None:
            ax0, axc0 = ax, axc

        for snap in SNAPS:
            z = float(payload[f"snap{snap:03d}_z"])
            lm = payload[f"snap{snap:03d}_logm"]
            fe = payload[f"snap{snap:03d}_fesc"]
            fe_dt = payload[f"snap{snap:03d}_fesc_dtm"]
            md = payload[f"snap{snap:03d}_mdot"] * MDOT_UNIT_MSUN_PER_YR
            mb = payload[f"snap{snap:03d}_mbh"]
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = md / (EDD_COEFF_MSUN_PER_YR * mb)
            live = np.isfinite(lam) & (lam > 0)
            # S = Mdot/MdotBondi > 0.95: halos the pressure criterion left
            # untouched, in the same per-halo ratio fig21g-k use. Both
            # numerator and denominator are the raw (pre-Msun/yr) group sums,
            # so the unit conversion above does not need repeating here.
            with np.errstate(divide="ignore", invalid="ignore"):
                S = payload[f"snap{snap:03d}_mdot"] / payload[f"snap{snap:03d}_mdotbondi"]
            untouched = np.isfinite(S) & (S > 0.95)
            base = (lm >= lo_m) & (lm < hi_m)
            if np.count_nonzero(base) < 400:
                continue
            cnt = np.array([
                np.count_nonzero(base & live & (lam >= a_) & (lam < b_))
                for a_, b_ in zip(lam_edges[:-1], lam_edges[1:])], dtype=float)
            cnt_clean = np.array([
                np.count_nonzero(base & live & untouched & (lam >= a_) & (lam < b_))
                for a_, b_ in zip(lam_edges[:-1], lam_edges[1:])], dtype=float)
            med = F_ESC_ISM * np.array([
                np.median(fe[base & live & (lam >= a_) & (lam < b_)])
                if c >= MIN_PER_QUARTILE else np.nan
                for c, (a_, b_) in zip(cnt, zip(lam_edges[:-1], lam_edges[1:]))])
            # DTM (dust) counterpart, same gid selection and bins, drawn
            # dashed over the dust-free solid line -- how far dust closes
            # the accretion-state gap the top panels of Figure 17 raised.
            med_dtm = F_ESC_ISM * np.array([
                np.nanmedian(fe_dt[base & live & (lam >= a_) & (lam < b_)])
                if c >= MIN_PER_QUARTILE else np.nan
                for c, (a_, b_) in zip(cnt, zip(lam_edges[:-1], lam_edges[1:]))])
            # Same curve, S > 0.95 subset only -- the check for whether the
            # shaded region's median is being set by the throttled black
            # holes or would look the same without them. Outside the shaded
            # region this is drawn from essentially the same halos as med
            # (>99.7% untouched by lambda ~ 0.02), so the two curves should
            # coincide there and separate only inside the shading.
            med_clean = F_ESC_ISM * np.array([
                np.median(fe[base & live & untouched & (lam >= a_) & (lam < b_)])
                if c >= MIN_PER_QUARTILE else np.nan
                for c, (a_, b_) in zip(cnt_clean, zip(lam_edges[:-1], lam_edges[1:]))])
            if np.count_nonzero(np.isfinite(med)) < 2:
                continue
            color = cmap(norm(z))
            drawn_z.append(float(z))
            ax.plot(lam_c, med, color=color, lw=MASS_GRID_LW,
                    path_effects=line_outline(MASS_GRID_LW), zorder=3.0)
            # Both overlays follow the same rule as the count panel below:
            # while a curve differs from the solid all-halo line it is drawn
            # on top of it (zorder above 3.0), so the dash/dot pattern is
            # visible; once it numerically merges with the solid line the
            # overlay is dropped (set to NaN, which breaks the plotted line
            # rather than drawing a spurious segment across the gap) so the
            # solid line alone shows through undisturbed. MERGE_TOL is in
            # total-f_esc units, well under the y-axis's own tick spacing.
            # 2026-08-27: tried always-on-top regardless of merge -- reverted
            # per request, it buried the solid line almost everywhere.
            MERGE_TOL = 0.0015
            ok_dtm = np.isfinite(med_dtm)
            if np.count_nonzero(ok_dtm) >= 2:
                diverged_dtm = ok_dtm & (np.abs(med_dtm - med) > MERGE_TOL)
                if np.count_nonzero(diverged_dtm) >= 2:
                    y_dtm = np.where(diverged_dtm, med_dtm, np.nan)
                    # 2026-08-27: thinned from MASS_GRID_LW (matched the
                    # solid line) per request -- still drawn on top
                    # (zorder above the solid line's 3.0) so the dash
                    # pattern reads, just lighter-weight than before.
                    dtm_lw = MASS_GRID_LW * 0.65
                    ax.plot(lam_c, y_dtm, color=color, lw=dtm_lw,
                            ls=(0, (4.0, 2.2)),
                            path_effects=line_outline(dtm_lw), zorder=3.2)
            ok_clean = np.isfinite(med_clean)
            if np.count_nonzero(ok_clean) >= 2:
                # Dotted, not another dash pitch: DTM is already dashed, and
                # a second dashed family in the same colour read as the same
                # line style at a glance. Dotted is not spent elsewhere in
                # this figure's data curves (only the dash-dot vertical
                # reference lines use a dot-like element, and those are grey
                # and vertical, not mistakable for this).
                diverged_cl = ok_clean & (np.abs(med_clean - med) > MERGE_TOL)
                if np.count_nonzero(diverged_cl) >= 2:
                    y_cl = np.where(diverged_cl, med_clean, np.nan)
                    ax.plot(lam_c, y_cl, color=color,
                            lw=MASS_GRID_LW * 0.85, ls=(0, (1.0, 1.35)),
                            path_effects=line_outline(MASS_GRID_LW * 0.85, extra=1.0),
                            zorder=3.1)
            axc.plot(lam_c[cnt > 0], cnt[cnt > 0], color=color,
                     lw=MASS_GRID_COUNT_LW,
                     path_effects=line_outline(MASS_GRID_COUNT_LW, extra=1.15),
                     zorder=3.0)
            # Same dotted convention as the S>0.95 median above. While it is
            # below the solid all-halo count, it is drawn on top of it
            # (zorder above the solid line) so the dotted pattern is visible
            # rather than hidden underneath; once the two numerically merge,
            # the dotted trace is dropped so the solid line alone shows
            # through undisturbed instead of the dots perforating it with
            # nothing left to distinguish.
            draw_clean = (cnt_clean > 0) & (cnt_clean < cnt * 0.98)
            if np.count_nonzero(draw_clean) >= 2:
                # np.where + NaN, not boolean indexing: if draw_clean were
                # ever non-contiguous, indexing would draw a straight
                # connecting segment across the gap instead of breaking
                # there, same fix as the two overlays above.
                y_clean = np.where(draw_clean, cnt_clean, np.nan)
                axc.plot(lam_c, y_clean, color=color,
                         lw=MASS_GRID_COUNT_LW * 0.85, ls=(0, (1.0, 1.35)),
                         path_effects=line_outline(MASS_GRID_COUNT_LW * 0.85, extra=1.0),
                         zorder=3.2)

            # Halos with no black hole at all, same convention as the main
            # figure's left panel but drawn as a short dash on the left
            # spine instead of a marker, since six panels of squares at
            # different heights read as clutter.
            nobh = base & (mb <= 0)
            if np.count_nonzero(nobh) >= MIN_PER_QUARTILE:
                y0 = F_ESC_ISM * float(np.median(fe[nobh]))
                drawn_z.append(float(z))
                ax.plot([nobh_x0, nobh_x1], [y0, y0], color=color,
                        lw=MASS_GRID_LW, solid_capstyle="butt",
                        path_effects=line_outline(MASS_GRID_LW),
                        zorder=4.0)

        txt = label or f"$M_{{\\rm halo}} = 10^{{{lo_m:.2f}}}$--$10^{{{hi_m:.2f}}}\\,M_\\odot$"
        # No background box (2026-08-12, was a white bbox): a white text
        # outline instead, same convention as the kinetic/quasar labels,
        # since the low-mass band's faintest curve dips through this corner.
        ax.annotate(txt, (0.035, 0.035), xycoords="axes fraction", fontsize=9.0,
                    ha="left", va="bottom", zorder=6.0,
                    path_effects=[pe.withStroke(linewidth=4.2, foreground="white")])

        for a in (ax, axc):
            # Fitted midpoint range of the f_esc rise (BREAK_BAND), shown as
            # a band because it moves with redshift. Replaces the old
            # dash-dot "mode threshold" line -- see the SPLIT_LAMBDA note.
            # Only the model's own features are marked. The rise itself is
            # left unmarked: the reader can see where the curves turn.
            a.axvspan(x_dorm, THROTTLE_CLEAR, color="0.50", alpha=0.13, lw=0,
                      zorder=1.3)
            a.axvline(RT_RADIATION_LAMBDA, color="0.35", lw=0.9, ls="-.", zorder=1.5)
            a.set_xscale("log")
            a.set_axisbelow(True)
            a.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
            a.tick_params(which="both", direction="in", top=False, right=False,
                          color="black", labelcolor="black", labelsize=TICKLABEL_FS)
            a.tick_params(which="major", length=5.0, width=1.10)
            a.tick_params(which="minor", length=2.7, width=0.78)
            for spine in a.spines.values():
                spine.set_color("black")
                spine.set_linewidth(FRAME_LW)
        # Headroom above the data (curves top out ~0.178) for the colorbar
        # inset and legend (first panel) and the kinetic/quasar label
        # (intermediate panel). Trimmed from 1.32, then 1.19, then 1.08
        # (2026-08-12/16): each pass still left visible blank space above
        # the middle/right panels' own 0.178 peak, which sharey forces on
        # every panel regardless of what panel 1 needs. Counterintuitively,
        # pulling the top closer to that peak does not starve panel 1: its
        # own curves only reach ~0.152, so as ylim_top approaches 0.178 the
        # *fraction* of panel 1 left blank above its lower peak keeps
        # growing even as the middle/right panels' blank strip shrinks to
        # nothing -- the two are not in tension.
        ax.set_ylim(F_ESC_ISM * 0.34, F_ESC_ISM * 1.02)
        ax.set_xlim(x_dorm, lam_edges[-1])
        ax.tick_params(labelbottom=False)
        axc.set_yscale("log")
        axc.set_ylim(1.0, 3.0e6)
        # Fixed rather than LogLocator(base=100): the locator's automatic
        # thinning was dropping labels once the type got bigger, leaving
        # only two on the axis. This pins all four decades it can show.
        axc.yaxis.set_major_locator(mticker.FixedLocator([1.0, 1.0e2, 1.0e4, 1.0e6]))
        axc.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=20))
        # With a FixedLocator on the majors, matplotlib's default log minor
        # formatter starts labelling the minor decades too, and tick_params
        # (which defaults to which="major") does not suppress those on the
        # inner columns.
        axc.yaxis.set_minor_formatter(mticker.NullFormatter())
        # Below this line the bin holds too few halos for a median, so the
        # curve above it is blank there.
        axc.axhline(MIN_PER_QUARTILE, color="0.55", lw=0.7, ls=":")

        if i == MASS_GRID_MODE_LABEL_PANEL:
            # Label the fitted-break band in the intermediate panel only --
            # that is the group whose rise defines it, and repeating it in
            # all three reads as clutter. Sits high, in the headroom above
            # the data, with a white text outline so it stays legible.
            # Both model features are labelled here, set vertically just
            # inside their own boundary so the type never sits on the line or
            # the shaded edge it refers to.
            y_lab = F_ESC_ISM * 0.80
            for x_ref, x_mult, txt, fs in (
                    (RT_RADIATION_LAMBDA, 0.80, "AGN radiation on", 8.4),
                    (THROTTLE_CLEAR, 0.70,
                     r"$\dot M_{\rm BH} \leq \dot M_{\rm Bondi}$", 9.2)):
                ax.annotate(txt, (x_ref * x_mult, y_lab), fontsize=fs, color="0.35",
                            ha="center", va="center", rotation=90,
                            path_effects=[pe.withStroke(linewidth=3.0,
                                                        foreground="white")],
                            zorder=5.0)

        if i == 0:
            variant_handles = [
                plt.Line2D([], [], color="0.25", lw=1.6, ls="-", label="Dust free"),
                plt.Line2D([], [], color="0.25", lw=1.6, ls=(0, (4.0, 2.2)), label="With dust"),
                plt.Line2D([], [], color="0.25", lw=1.35, ls=(0, (1.0, 1.35)),
                          label=r"$\dot M_{\rm BH}/\dot M_{\rm Bondi}>0.95$"),
            ]
            # Anchored at the true top-left corner (was y=0.80, floating
            # with visible blank space above it): the panel's own curves
            # only reach ~0.152 while the shared y-axis extends to clear the
            # other panels' 0.178 peak, so panel 1 always carries more
            # headroom than its own data needs -- put the legend where that
            # headroom actually is instead of leaving it empty above a
            # lower-set legend.
            variant_legend = ax.legend(
                handles=variant_handles, loc="upper left",
                bbox_to_anchor=(0.015, 0.998), borderaxespad=0.0,
                fontsize=LEGEND_FS, handlelength=1.7, borderpad=0.30,
                labelspacing=0.28, frameon=False)

        if i % ncol == 0:
            ax.set_ylabel(r"$\mathrm{Median}\ \ f_{\rm esc}$", fontsize=AXLABEL_FS)
            axc.set_ylabel(r"$N_{\rm halo}$", fontsize=AXLABEL_FS * 10.0 / 12.0)
            # Shared x so the two labels line up on one vertical line instead
            # of matplotlib's per-axis auto-placement, which pushed "Median
            # f_esc" further out than "N_halo" to clear its own (wider)
            # tick labels.
            ax.yaxis.set_label_coords(-0.22, 0.5)
            axc.yaxis.set_label_coords(-0.22, 0.5)
        else:
            ax.tick_params(labelleft=False)
            axc.tick_params(labelleft=False)
        # Second clause covers a column that ends early, which happens
        # whenever len(MASS_GRID_BANDS) is not a multiple of ncol: without
        # it the last panel in that column keeps its tick labels suppressed
        # even though no panel sits below it to carry them.
        if i // ncol == nrow - 1 or i + ncol >= len(MASS_GRID_BANDS):
            # Text only under the middle panel (was every column): one
            # shared label instead of the same string repeated three times.
            if i == 1:
                axc.set_xlabel(r"$\lambda_{\rm Edd}$", fontsize=AXLABEL_FS)
        else:
            axc.tick_params(labelbottom=False)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    # The first panel's right-hand side is clear of the mass-band curves.
    cb = paper_inset_colorbar(
        fig, ax0, sm, anchor=(0.790, 0.100), orientation="vertical")
    # Keep the shared colour scale so a given z has the same colour as in
    # every other figure, but crop the bar to the range actually plotted
    # instead of showing mostly unused scale.
    # Cropped to the redshifts that actually drew a curve or a dash, not to
    # SNAPS, which runs to z = 15 while the high-z end is dropped by the
    # per-band count guards.
    zs = sorted(set(drawn_z)) or [float(payload[f"snap{s_:03d}_z"]) for s_ in SNAPS]
    zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
    cb.ax.set_ylim(zlo, zhi)  # vertical bar, so the long axis is y
    # Every integer redshift in range rather than the shared REDSHIFT_TICKS,
    # which steps by 2 and so left only 5/7/9 once the bar was cropped to
    # the plotted 4.75 <= z <= 8.90.
    z_ticks = list(range(int(np.ceil(zlo)), int(np.floor(zhi)) + 1))
    cb.set_ticks(z_ticks)
    cb.set_ticklabels([str(t) for t in z_ticks])

    out = OUT_DIR / "fig21c_bh_activity_fesc_massgrid.png"
    from lyc_plot_style import compact_figure_bbox
    export_bbox = compact_figure_bbox(fig)
    fig.savefig(out, bbox_inches=export_bbox, pad_inches=0)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches=export_bbox, pad_inches=0)
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    import shutil

    text_fig = ROOT / "text" / "fig" / "fig21c_bh_activity_fesc_massgrid.pdf"
    shutil.copy2(out.with_suffix(".pdf"), text_fig)
    shutil.copy2(out, text_fig.with_suffix(".png"))
    print(f"[sync] {text_fig}", flush=True)


def plot_violin_mass_grid(payload: dict[str, np.ndarray]) -> None:
    """The redshift-evolution violin (Figure~\\ref{fig:bh_massgrid}'s sibling)
    repeated in every halo-mass band, same layout as
    Figure~\\ref{fig:bh_massgrid}. Each panel is the full kinetic/quasar
    f_esc distribution at every usable redshift, not just the two medians
    plotted there.

    Restricted to Mdot/MdotBondi > 0.95, as fig21g-k and the mass-grid
    figure's dotted overlay are: with the full distribution shown rather
    than just a median, the shape of the slow-accretor half is worth
    keeping free of halos whose lambda position the pressure criterion set
    rather than Bondi inflow, even though the earlier check (comparing
    median f_esc with and against this same cut) found the shift small.
    """
    setup_style()
    cmap, norm = redshift_cmap_norm()
    rng = np.random.default_rng(0)

    # Single row: the three groups sit side by side, low to high across.
    ncol = 3
    nrow = int(np.ceil(len(MASS_GRID_BANDS) / ncol))
    # sharey=True would link the y Locator/Formatter across every panel, so
    # the explicit tick-label suppression below (needed to stop the top
    # row's y=0.0 label overprinting the bottom row's y=1.0 at the shared
    # border) silently loses to the shared formatter. Set ylim by hand
    # instead and keep the axes independent.
    # Use the middle panel's widest redshift range for every mass band,
    # so the same epoch has the same horizontal position in each panel.
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.05, 2.80 * nrow),
                             sharex=True, sharey=False,
                             gridspec_kw={"wspace": 0.0, "hspace": 0.0})
    # reshape, not atleast_2d: for a single-column grid subplots() returns a
    # 1-D array of length nrow, and atleast_2d would make that (1, nrow)
    # instead of the (nrow, 1) the indexing below assumes.
    axes = np.asarray(axes).reshape(nrow, ncol)

    # 2026-08-20 (Aaron): the medians become connected curves instead of one
    # short tick per cell, which read as a scatter of unrelated marks and
    # exaggerated cell-to-cell wiggle. Gray traces the slower half in
    # lambda_Edd and black the faster half, solid for dust free and dashed
    # for the run with dust, matching the violin fills.
    panel_drawn: list[list[float]] = []
    for i, (lo_m, hi_m, label) in enumerate(MASS_GRID_BANDS):
        ax = axes[i // ncol, i % ncol]
        med_curves: dict[tuple[str, str], dict[int, float]] = {
            (m, v): {} for m in ("kinetic", "quasar") for v in ("free", "dust")
        }
        drawn_x: list[float] = []
        for j, snap in enumerate(SNAPS):
            z = float(payload[f"snap{snap:03d}_z"])
            lm = payload[f"snap{snap:03d}_logm"].astype(np.float64)
            fe = payload[f"snap{snap:03d}_fesc"].astype(np.float64)
            fe_dt = payload[f"snap{snap:03d}_fesc_dtm"].astype(np.float64)
            md_raw = payload[f"snap{snap:03d}_mdot"].astype(np.float64)
            md = md_raw * MDOT_UNIT_MSUN_PER_YR
            mb = payload[f"snap{snap:03d}_mbh"].astype(np.float64)
            mdb_raw = payload[f"snap{snap:03d}_mdotbondi"].astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = md / (EDD_COEFF_MSUN_PER_YR * mb)
                S = md_raw / mdb_raw
            live = np.isfinite(lam) & (lam > 0)
            untouched = np.isfinite(S) & (S > 0.95)
            base = (lm >= lo_m) & (lm < hi_m) & live & untouched
            color = cmap(norm(z))

            # Split at this cell's own median lambda_Edd rather than at a
            # fixed value. Any fixed number in this range would have to be
            # justified, and none can be: the model places no threshold
            # between the radiation switch (0.002) and the Eddington limit,
            # and the old 0.03 was picked by eye to sit just under the
            # measured f_esc break -- i.e. derived from the very quantity
            # being compared. The median is defined on the lambda
            # distribution alone, uses every halo, and needs no defending.
            if np.count_nonzero(base) < 2 * MIN_PER_QUARTILE:
                continue
            # Guide lines mark only epochs with enough eligible halos.
            xj = float(violin_time_x(z))
            ax.axvline(xj, color="0.88", lw=0.5, zorder=1)
            drawn_x.append(xj)
            cut = float(np.median(lam[base]))
            for mode, side, alpha in (("kinetic", "left", 0.50), ("quasar", "right", 0.95)):
                sel = base & ((lam < cut) if mode == "kinetic" else (lam >= cut))
                vals = fe[sel]
                if vals.size > VIOLIN_MAX_N:
                    vals = rng.choice(vals, size=VIOLIN_MAX_N, replace=False)
                med = _half_violin(ax, xj, vals, side, color, alpha,
                                   scale=F_ESC_ISM,
                                   half_width=VIOLIN_HALF_WIDTH_GYR)
                if med is not None:
                    med_curves[(mode, "free")][xj] = med

                dt_vals = fe_dt[sel & np.isfinite(fe_dt)]
                if dt_vals.size >= MIN_PER_QUARTILE:
                    med_curves[(mode, "dust")][xj] = (
                        F_ESC_ISM * float(np.median(np.clip(dt_vals, 0.0, 1.0))))

        panel_drawn.append(drawn_x)
        for mode, ccol in (("kinetic", "0.55"), ("quasar", "0.1")):
            # With dust first so the dust-free curve lands on top. Below
            # ~10^11.5 the two track each other to under 0.008 in f_esc, so
            # whichever is drawn second hides the other almost everywhere,
            # and the fiducial dust-free run is the one that should show.
            for var, ls, lw, zo in (("dust", "--", 1.30, 4.0), ("free", "-", 1.55, 4.5)):
                d = med_curves[(mode, var)]
                if len(d) < 2:
                    continue
                xs = sorted(d)
                ax.plot(xs, [d[x] for x in xs], color=ccol, lw=lw, ls=ls,
                        zorder=zo, solid_capstyle="round",
                        path_effects=[pe.withStroke(linewidth=lw + 1.3, foreground="white")])

        txt = label or f"$M_{{\\rm halo}} = 10^{{{lo_m:.2f}}}$--$10^{{{hi_m:.2f}}}\\,{{\\rm M}}_\\odot$"
        # Bottom-left with a white text outline rather than top-left in a
        # white box, matching the mass-grid figure. The violins taper to
        # nothing down here, so this corner is the clearest one.
        ax.annotate(txt, (0.035, 0.035), xycoords="axes fraction", fontsize=8.2,
                    ha="left", va="bottom", zorder=6.0,
                    path_effects=[pe.withStroke(linewidth=4.2, foreground="white")])
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
        ax.tick_params(which="both", direction="in", top=False, right=False,
                       color="black", labelcolor="black", labelsize=TICKLABEL_FS)
        ax.tick_params(which="major", length=5.0, width=1.10)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LW)

    from matplotlib.ticker import FixedLocator
    reference_x = panel_drawn[ncol // 2]
    if not reference_x:
        reference_x = [x for drawn_x in panel_drawn for x in drawn_x]
    if not reference_x:
        reference_x = [float(violin_time_x(float(payload[f"snap{s_:03d}_z"])))
                       for s_ in SNAPS]
    pad = 2.0 * VIOLIN_HALF_WIDTH_GYR
    x_lo, x_hi = min(reference_x) - pad, max(reference_x) + pad
    for i in range(nrow * ncol):
        ax = axes[i // ncol, i % ncol]
        if i >= len(MASS_GRID_BANDS):
            ax.axis("off")
            continue
        ax.set_xlim(x_lo, x_hi)
        # Exactly the f_esc = 1 ceiling, no headroom: nothing can exceed it,
        # so the 5% margin the panel used to carry was always empty.
        ax.set_ylim(0.0, F_ESC_ISM)
        # Cosmic time along the top, as in fig6. secondary_xaxis returns a
        # child Axes that the parent draws by zorder, defaulting to 0, i.e.
        # under the violins, so its inward ticks need lifting explicitly.
        t_ax = ax.secondary_xaxis("top", functions=(lambda xx: -xx, lambda tt: -tt))
        t_ax.set_zorder(11)
        t_ax.patch.set_visible(False)
        gt = [g for g in VIOLIN_GYR_TICKS if x_lo <= -g <= x_hi]
        t_ax.set_xticks(gt)
        # wspace=0, so a label on a panel's left edge collides with its
        # neighbour's right-edge label. VIOLIN_GYR_TICKS ascends in Gyr and
        # the axis is negative cosmic time, so the LAST entry is the leftmost
        # tick, not the first. Blank that one on every panel but the first
        # and keep its mark.
        gl = [f"{g:g}" for g in gt]
        if gl and i % ncol != 0:
            gl[-1] = ""
        t_ax.set_xticklabels(gl)
        t_ax.tick_params(which="major", direction="in", color="black",
                         labelsize=TICKLABEL_FS, length=5.0, width=1.10)
        t_ax.spines["top"].set_visible(False)
        if i % ncol == ncol // 2:
            t_ax.set_xlabel(r"Time  [Gyr]", fontsize=AXLABEL_FS, labelpad=4.5)
        if i // ncol == nrow - 1 or i + ncol >= len(MASS_GRID_BANDS):
            # Integer redshift labels placed non-uniformly on the linear
            # cosmic-time axis, as in fig6, and restricted to the ticks that
            # fall inside the shared range. The old two-decimal labels
            # had to be rotated 55 degrees to fit; these do not.
            zt = [zz for zz in VIOLIN_Z_TICKS
                  if x_lo <= float(violin_time_x(float(zz))) <= x_hi]
            ax.xaxis.set_major_locator(
                FixedLocator([float(violin_time_x(float(zz))) for zz in zt]))
            ax.set_xticklabels([f"{int(zz)}" for zz in zt])
            # Text only under the middle panel, matching the mass-grid
            # figure: one shared label rather than three copies.
            if i % ncol == ncol // 2:
                ax.set_xlabel("Redshift", fontsize=AXLABEL_FS)
            # sharex=True suppresses tick labels on every panel that is not
            # the bottom of its column, and axis("off") on the empty grid
            # slot below does not undo that -- so a column ending early
            # (which happens whenever len(MASS_GRID_BANDS) is not a multiple
            # of ncol) would show the xlabel with no numbers above it.
            ax.tick_params(labelbottom=True)
        if i % ncol == 0:
            ax.set_ylabel(r"$f_{\rm esc}$", fontsize=AXLABEL_FS)
        # hspace=0 puts the top row's y=0.0 exactly on the bottom row's
        # y=F_ESC_ISM -- fix the ticks explicitly and drop the top row's
        # bottom label so the two don't overprint.
        yticks = [0.0, 0.05, 0.10, 0.15, F_ESC_ISM]
        ax.set_yticks(yticks)
        labels = [f"{t:.2f}" for t in yticks]
        # Every row except the last shares its y=0.0 with the row below's
        # y=F_ESC_ISM (hspace=0), so drop the lower label everywhere but the
        # bottom. This used to test `== 0`, which was only correct while the
        # grid had exactly two rows.
        if i // ncol < nrow - 1:
            labels[0] = ""
        ax.set_yticklabels(labels)
        if i % ncol != 0:
            # sharey=False keeps each panel's formatter independent (needed
            # for the border-label fix above), so the non-left columns'
            # labels have to be hidden by hand instead of relying on the
            # automatic sharey behaviour.
            ax.tick_params(labelleft=False)

    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="0.5", alpha=0.50, edgecolor="0.15",
              label=r"Slower half in $\lambda_{\rm Edd}$"),
        Patch(facecolor="0.5", alpha=0.95, edgecolor="0.15",
              label=r"Faster half in $\lambda_{\rm Edd}$"),
        plt.Line2D([], [], color="0.55", lw=1.45, ls="-", label="Slower median"),
        plt.Line2D([], [], color="0.1", lw=1.45, ls="-", label="Faster median"),
        plt.Line2D([], [], color="0.1", lw=1.45, ls="--", label="With dust"),
    ]
    # Moved out of the low-mass panel's lower left, which now carries the
    # band label, and into the high-mass panel: escape saturates there, so
    # its violins sit against the top spine and the whole lower half of that
    # panel is empty.
    # 2026-08-22: semi-transparent backing. setup_style() turns legend frames
    # off globally, and this box lands inside a data panel whose violins and
    # median curves run behind it, so the entries needed a wash to sit on.
    axes[0, ncol - 1].legend(handles=handles, loc="lower right", fontsize=7.4,
                             handlelength=1.3, borderpad=0.30, labelspacing=0.26,
                             frameon=True, facecolor="white", edgecolor="none",
                             framealpha=0.78)

    # bottom/left raised from 0.09/0.075 for the same reason as the mass
    # grid: saved without bbox_inches="tight", so at the enlarged type the
    # old bottom margin (~0.23in) clipped the Redshift label off the canvas.
    # Raised again once the tick labels were rotated (roughly twice as tall
    # as laid flat), then trimmed back from 0.30 to leave just the room the
    # rotated labels plus the axis label actually need.
    # top < 1 by half a tick label: with ylim ending exactly at F_ESC_ISM the
    # topmost tick label is centred on the top spine, so it needs room above
    # it or its upper half is clipped off the canvas.
    # top lowered from 0.965 to make room for the cosmic-time axis added
    # along the upper edge (ticks, numbers and its own label), and bottom
    # raised from 0.255 because the redshift labels are integers laid flat
    # now rather than two-decimal values rotated 55 degrees.
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.165, top=0.855)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig21f_bh_activity_fesc_violin_massgrid.png"
    from lyc_plot_style import compact_figure_bbox
    export_bbox = compact_figure_bbox(fig)
    fig.savefig(out, bbox_inches=export_bbox, pad_inches=0)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches=export_bbox, pad_inches=0)
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    import shutil

    text_fig = ROOT / "text" / "fig" / "fig21f_bh_activity_fesc_violin_massgrid.pdf"
    shutil.copy2(out.with_suffix(".pdf"), text_fig)
    shutil.copy2(out, text_fig.with_suffix(".png"))
    print(f"[sync] {text_fig}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="Dust vs dust-free version of the figure.")
    parser.add_argument("--mass-grid", action="store_true",
                        help="Diagnostic: repeat the left panel in every mass band.")
    parser.add_argument("--mode-diff", action="store_true",
                        help="Standalone version of the right panel, dust free vs DTM.")
    parser.add_argument("--violin", action="store_true",
                        help="Full f_esc distributions, kinetic vs quasar, reference band.")
    parser.add_argument("--violin-mass-grid", action="store_true",
                        help="The violin figure repeated in every mass band.")
    parser.add_argument("--force", action="store_true", help="Rebuild the cache.")
    args = parser.parse_args()
    if args.compare:
        plot_compare(build_compare_cache(force=args.force))
    elif args.mass_grid:
        plot_mass_grid(build_cache(force=args.force))
    elif args.mode_diff:
        plot_mode_diff(build_cache(force=args.force))
    elif args.violin:
        plot_violin(build_cache(force=args.force))
    elif args.violin_mass_grid:
        plot_violin_mass_grid(build_cache(force=args.force))
    else:
        plot(build_cache(force=args.force))


if __name__ == "__main__":
    main()
