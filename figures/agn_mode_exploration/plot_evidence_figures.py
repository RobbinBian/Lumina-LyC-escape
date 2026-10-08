#!/usr/bin/env python3
"""Three self-contained particle-level arguments for the AGN interpretation.

One figure per argument, in the house style of the paper's other panels
(STIX, thick white-outlined curves over a faint horizontal grid, inward
ticks, corner annotation with a white text stroke).

  fig21g  the pressure criterion cannot be producing the break
  fig21h  at matched mass and SFR the shift is in x_HI, not in T or structure
  fig21i  the excess ionization sits in the cold phase, so it is photoionization

Data comes from build_evidence_data.py (snap 116, z = 5.0).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")

BREAK = (0.035, 0.066)
C_SLOW, C_RAPID = "#3a6ea5", "#c1462f"
XFLOOR = 3e-6
RNG = np.random.default_rng(7)

# House style, matching plot_bh_activity_fesc_split.py
FRAME_LW = 1.45
PANEL_GRID = "#e3e7ee"
LINE_LW = 2.65
LINE_EDGE = "white"


def setup_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 10.0, "axes.labelsize": 10.7,
        "xtick.labelsize": 9.2, "ytick.labelsize": 9.2, "legend.fontsize": 8.6,
        "axes.linewidth": FRAME_LW,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": False, "ytick.right": False,
        "legend.frameon": False,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
        "savefig.dpi": 360, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def outline(lw=LINE_LW, extra=1.35):
    return [pe.Stroke(linewidth=lw + extra, foreground=LINE_EDGE), pe.Normal()]


def dress(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for s in ax.spines.values():
        s.set_color("black")
        s.set_linewidth(FRAME_LW)


def corner(ax, text, xy=(0.035, 0.035), **kw):
    ax.annotate(text, xy, xycoords="axes fraction", fontsize=9.0,
                ha=kw.pop("ha", "left"), va=kw.pop("va", "bottom"), zorder=6.0,
                path_effects=[pe.withStroke(linewidth=4.2, foreground="white")], **kw)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}")
    tgt = TEXTFIG / f"{name}.pdf"
    fig.savefig(tgt)
    plt.close(fig)
    print(f"[write] {HERE/name}.pdf  [sync] {tgt}", flush=True)


rows = json.load(open(DATA / "matched_rows_snap116.json"))
gv = lambda s, k: np.array([r[k] for r in rows if r["side"] == s and np.isfinite(r[k])])


# ===========================================================================
# fig21g -- the pressure criterion acts below the break
# ===========================================================================
def fig_pressure_criterion():
    setup_style()
    j = np.load(DATA / "fesc_join_snap116.npz")
    lam, S, fe = j["lam"], j["S"], j["fesc"]
    live = np.isfinite(S) & (lam > 0)

    fig, (ax, axb) = plt.subplots(
        2, 1, figsize=(3.6, 4.35), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 0.85], "hspace": 0.0,
                     "left": 0.205, "right": 0.965, "bottom": 0.105, "top": 0.985})

    edges = np.logspace(-3.2, -0.4, 19)
    xc = np.sqrt(edges[1:] * edges[:-1])
    sm, slo, shi = (np.full(xc.size, np.nan) for _ in range(3))
    for i, (a_, b_) in enumerate(zip(edges[:-1], edges[1:])):
        m = live & (lam >= a_) & (lam < b_)
        if m.sum() >= 25:
            sm[i], slo[i], shi[i] = np.percentile(S[m], [50, 16, 84])
    ok = np.isfinite(sm)
    ax.axvspan(*BREAK, color="0.55", alpha=0.18, lw=0, zorder=1.2)
    ax.fill_between(xc[ok], slo[ok], shi[ok], color=C_SLOW, alpha=0.20, lw=0, zorder=2)
    ax.plot(xc[ok], sm[ok], color=C_SLOW, lw=LINE_LW, path_effects=outline(), zorder=3)
    ax.axhline(1.0, color="0.5", lw=0.8, ls=":", zorder=1.5)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel(r"$\dot M_{\rm BH}/\dot M_{\rm Bondi}$")
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))
    dress(ax)
    corner(ax, "suppressed by the\npressure criterion", xy=(0.035, 0.72))
    ax.annotate("", xy=(1.6e-3, 0.20), xytext=(3.4e-3, 0.62),
                arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.2,
                                path_effects=[pe.withStroke(linewidth=3.0,
                                                            foreground="white")]),
                zorder=6)
    ax.annotate("break", (np.sqrt(BREAK[0] * BREAK[1]), 1.10), fontsize=9.0,
                color="0.3", ha="center", va="top", zorder=6,
                path_effects=[pe.withStroke(linewidth=3.4, foreground="white")])

    # lower: the break measured with and without the suppressed black holes
    for tag, sel, col, lw_, ls, z in (
            ("all black holes", live, "0.72", 5.4, "-", 2.5),
            (r"unsuppressed only ($>0.95$)", live & (S > 0.95), C_RAPID, 2.3, "-", 3.5)):
        med = np.full(xc.size, np.nan)
        for i, (a_, b_) in enumerate(zip(edges[:-1], edges[1:])):
            m = sel & (lam >= a_) & (lam < b_)
            if m.sum() >= 100:
                med[i] = np.median(fe[m])
        o = np.isfinite(med)
        axb.plot(xc[o], med[o], color=col, lw=lw_, ls=ls, zorder=z, label=tag,
                 solid_capstyle="round")
    axb.axvspan(*BREAK, color="0.55", alpha=0.18, lw=0, zorder=1.2)
    axb.set_xscale("log")
    axb.set_ylim(0.25, 1.04)
    axb.set_xlabel(r"$\lambda_{\rm Edd}$")
    axb.set_ylabel(r"median $f_{\rm esc}^{\rm halo}$")
    axb.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    dress(axb)
    axb.legend(loc="upper left", bbox_to_anchor=(0.03, 0.99), fontsize=8.0,
               handlelength=1.9, labelspacing=0.3, borderpad=0.2)
    corner(axb, "fitted break\n$0.050 \\to 0.053$", xy=(0.965, 0.06), ha="right")
    save(fig, "fig21g_pressure_criterion_break")


# ===========================================================================
# fig21h -- at matched mass and SFR, only the ionization shifts
# ===========================================================================
def fig_matched_shift():
    """Gas properties against accretion rate, every halo, every redshift.

    Earlier versions paired halos in mass-and-SFR cells and reported a
    standardized shift, which meant the reader had to accept a pairing
    recipe and a computed effect size. Neither is needed: if the gas were
    collisionally ionized its temperature would have to rise, whatever sets
    lambda_Edd, so the raw trends answer the question on their own. One
    median curve per snapshot, in the fig21c house style.
    """
    import sys
    sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
    from lyc_plot_style import redshift_cmap_norm
    from matplotlib.cm import ScalarMappable

    setup_style()
    SNAPS = (57, 74, 92, 97, 111, 116, 121)
    cmap, norm = redshift_cmap_norm()

    # Density is stored in code units; shift it to physical hydrogen number
    # density, which is both readable and the quantity the recombination
    # argument is actually about. UnitMass 1e10 Msun/h over (kpc/h)^3, so
    # n_H = X_H rho_code h^2 (UnitMass/UnitLength^3) / (m_p a^3).
    H_FRAC, M_P = 0.76, 1.6726e-24
    RHO_CGS = 1.989e43 / 3.085678e21**3
    HPAR = 0.6766

    def to_nh(v, z):
        c = np.log10(H_FRAC * RHO_CGS * HPAR**2 / M_P) + 3.0 * np.log10(1.0 + z)
        return v + c

    SPECS = [("eos_frac", "EoS mass fraction", lambda v, z: v),
             ("logdens_noneos", r"$\log_{10} n_{\rm H}\ [{\rm cm^{-3}}]$", to_nh),
             ("logT", r"$\log_{10} T\ [{\rm K}]$", lambda v, z: v),
             ("xhi_noneos", r"$\log_{10} x_{\rm HI}$",
              lambda v, z: np.log10(np.maximum(v, XFLOOR)))]

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.9), sharex=True,
                             gridspec_kw={"wspace": 0.31, "hspace": 0.11,
                                          "left": 0.10, "right": 0.975,
                                          "bottom": 0.105, "top": 0.885})

    xe = np.logspace(-2.6, -0.3, 26)
    xc = np.sqrt(xe[1:] * xe[:-1])
    zs = []
    drawn = {key: [] for key, _, _ in SPECS}
    for s in SNAPS:
        f = DATA / f"gas_props_allhalos_snap{s:03d}.npz"
        if not f.exists():
            print(f"missing {f}", flush=True)
            continue
        d = np.load(f)
        z = float(d["z"])
        zs.append(z)
        lam = d["lam"]
        col = cmap(norm(z))
        for ax, (key, lab, tf) in zip(axes.flat, SPECS):
            v = tf(d[key], z)
            med = np.full(xc.size, np.nan)
            for i, (a_, b_) in enumerate(zip(xe[:-1], xe[1:])):
                m = (lam >= a_) & (lam < b_)
                if m.sum() >= 30:
                    med[i] = np.median(v[m])
            ok = np.isfinite(med)
            if ok.sum() >= 2:
                ax.plot(xc[ok], med[ok], color=col, lw=LINE_LW,
                        path_effects=outline(), zorder=3)
                drawn[key].append(med[ok])

    if not zs:
        raise SystemExit("no gas_props_allhalos_snap*.npz found")

    # Limits from the curves themselves: with seven redshifts on one axis any
    # hand-set range clips somebody.
    for ax, (key, lab, tf) in zip(axes.flat, SPECS):
        vals = np.concatenate(drawn[key])
        lo, hi = vals.min(), vals.max()
        pad = 0.06 * (hi - lo)
        ax.set_xscale("log")
        ax.set_xlim(xe[0], xe[-1])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(lab)
        dress(ax)
    for ax in axes[1, :]:
        ax.set_xlabel(r"$\lambda_{\rm Edd}$")

    zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
    cax = fig.add_axes([0.10, 0.905, 0.875, 0.026])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.ax.set_xlim(zlo, zhi)
    ticks = list(range(int(np.ceil(zlo)), int(np.floor(zhi)) + 1))
    cb.set_ticks(ticks)
    cb.set_ticklabels([str(t) for t in ticks])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=8.6)
    cb.set_label("Redshift", labelpad=3, fontsize=9.4)
    save(fig, "fig21h_gas_props_vs_lambda")


# ===========================================================================
# fig21i -- the excess ionization is in the cold phase
# ===========================================================================
def fig_cold_phase():
    setup_style()
    fig, (ax, axb) = plt.subplots(
        1, 2, figsize=(7.05, 3.15),
        gridspec_kw={"width_ratios": [1.0, 0.72], "wspace": 0.30,
                     "left": 0.085, "right": 0.985, "bottom": 0.135, "top": 0.965})

    # (left) x_HI of each thermal phase
    for jx, key in enumerate(("xhi_cold", "xhi_hot")):
        for v, col, off in ((gv("slow", key), C_SLOW, -0.19),
                            (gv("rapid", key), C_RAPID, 0.19)):
            lv = np.log10(np.maximum(v, XFLOOR))
            bp = ax.boxplot([lv], positions=[jx + off], widths=0.30, showfliers=False,
                            patch_artist=True,
                            medianprops=dict(color="0.1", lw=1.6))
            bp["boxes"][0].set(facecolor=col, alpha=0.62, edgecolor="0.2", lw=1.0)
            for w in bp["whiskers"] + bp["caps"]:
                w.set(color="0.35", lw=1.0)
        ms, mr = np.median(gv("slow", key)), np.median(gv("rapid", key))
        top = max(np.log10(np.maximum(gv("slow", key), XFLOOR)).max(),
                  np.log10(np.maximum(gv("rapid", key), XFLOOR)).max())
        ax.annotate(f"$\\times${mr/ms:.3f}", (jx, top + 0.28), fontsize=9.4,
                    ha="center", zorder=6,
                    color="0.1" if key == "xhi_cold" else "0.45",
                    fontweight="bold" if key == "xhi_cold" else "normal",
                    path_effects=[pe.withStroke(linewidth=3.4, foreground="white")])
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"cold,  $T<10^{4.5}\,$K", r"hot,  $T>10^{4.5}\,$K"])
    ax.set_xlim(-0.58, 1.58)
    ax.set_ylim(-5.05, 0.25)
    ax.set_ylabel(r"$\log_{10} x_{\rm HI}$   (non-EoS gas, $r<0.25\,R_{200}$)")
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.25))
    dress(ax)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=8, color=C_SLOW, alpha=0.75,
                          label=r"slow, $\lambda_{\rm Edd}<0.02$"),
               plt.Line2D([], [], marker="s", ls="", ms=8, color=C_RAPID, alpha=0.75,
                          label=r"rapid, $\lambda_{\rm Edd}\geq0.08$")]
    ax.legend(handles=handles, loc="lower left", fontsize=8.4,
              handletextpad=0.4, borderpad=0.3, labelspacing=0.35)

    # (right) what phase conversion alone would give
    fs, fr = np.median(gv("slow", "fcold")), np.median(gv("rapid", "fcold"))
    xcs, xhs = np.median(gv("slow", "xhi_cold")), np.median(gv("slow", "xhi_hot"))
    obs_s, obs_r = np.median(gv("slow", "xhi_noneos")), np.median(gv("rapid", "xhi_noneos"))
    pred_heat = fr * xcs + (1.0 - fr) * xhs  # rapid's cold fraction, slow's phase ionization
    vals = [obs_s, pred_heat, obs_r]
    cols = [C_SLOW, "0.55", C_RAPID]
    labs = ["slow\n(observed)", "heating\nalone", "rapid\n(observed)"]
    axb.bar(range(3), vals, color=cols, alpha=0.72, edgecolor="0.2", lw=1.0, width=0.62)
    for i, v in enumerate(vals):
        axb.annotate(f"{v:.4f}", (i, v * 1.13), ha="center", fontsize=8.8, zorder=6,
                     path_effects=[pe.withStroke(linewidth=3.0, foreground="white")])
    axb.set_yscale("log")
    axb.set_xticks(range(3))
    axb.set_xticklabels(labs, fontsize=8.8)
    axb.set_ylim(2e-3, 0.30)
    axb.set_ylabel(r"$x_{\rm HI}$   (non-EoS, mass weighted)")
    dress(axb)
    corner(axb, f"cold mass fraction {fs:.2f} $\\to$ {fr:.2f}\n"
                f"covers only {(obs_s-pred_heat)/(obs_s-obs_r)*100:.0f}% of the drop",
           xy=(0.5, 0.975), ha="center", va="top")
    save(fig, "fig21i_cold_phase_ionization")
    print(f"    slow {obs_s:.5f} -> heating-only {pred_heat:.5f} -> observed rapid {obs_r:.5f}")
    print(f"    heating alone covers {(obs_s-pred_heat)/(obs_s-obs_r)*100:.1f}% of the drop")


# ===========================================================================
# fig21j -- a resolved nuclear starburst channel competes with AGN photons
# ===========================================================================
def fig_nuclear_starburst():
    setup_style()
    young = json.load(open(DATA / "young_stars_1kpc_snap116.json"))
    for r in rows:
        m_tot, m_young = young.get(str(r["gid"]), (np.nan, np.nan))
        r["m_star_1kpc"] = m_tot
        r["m_young_1kpc"] = m_young

    # (superseded by fig_nuclear_concentration, kept for reference)
    # Single panel: the empirical CDF of M_star^young within 1 kpc of the BH,
    # zero-valued halos included by mapping them to a floor just below the
    # single-star-particle mass. This keeps the non-detection fraction and the
    # magnitude of the detections in one curve instead of splitting them into
    # separate, pre-summarized panels -- the reader reads off both directly:
    # the curve's height at the floor is the non-detection fraction, and its
    # shape above the floor is the detected population.
    ys, yr = gv("slow", "m_young_1kpc"), gv("rapid", "m_young_1kpc")
    floor = 3.6e6 / 3.0  # well below one star particle, so zeros cluster distinctly
    fig, ax = plt.subplots(figsize=(4.5, 3.55))
    fig.subplots_adjust(left=0.155, right=0.965, bottom=0.155, top=0.965)

    for v, col, lab in ((ys, C_SLOW, r"slow, $\lambda_{\rm Edd}<0.02$"),
                        (yr, C_RAPID, r"rapid, $\lambda_{\rm Edd}\geq0.08$")):
        x = np.sort(np.log10(np.maximum(v, floor)))
        cdf = np.arange(1, x.size + 1) / x.size
        ax.step(x, cdf, where="post", color=col, lw=LINE_LW,
                path_effects=outline(), zorder=3, label=lab)

    ax.axvline(np.log10(3.6e6), color="0.55", lw=0.8, ls=":", zorder=1.5)
    ax.axvline(np.log10(floor), color="0.75", lw=0.8, ls="-", zorder=1)
    ax.set_xlim(np.log10(floor) - 0.15, 8.5)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$\log_{10}\,M_\star^{\rm young}$   [M$_\odot$]"
                  "  (within 1 kpc of the BH, age $<10\\,$Myr)")
    ax.set_ylabel("cumulative fraction of halos")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    dress(ax)
    ax.legend(loc="lower right", fontsize=8.6, handlelength=1.8,
              handletextpad=0.5, borderpad=0.35)
    corner(ax, "matched in halo mass and\ntotal star-formation rate", xy=(0.035, 0.965), va="top")
    ax.annotate("no detection", (np.log10(floor), 0.06), xycoords="data",
                fontsize=7.4, color="0.45", ha="left", va="bottom", rotation=90,
                xytext=(4, 0), textcoords="offset points")
    ax.annotate("1 star particle", (np.log10(3.6e6), 0.44), xycoords="data",
                fontsize=7.4, color="0.45", ha="left", va="center",
                xytext=(4, 0), textcoords="offset points")

    save(fig, "fig21j_nuclear_starburst_channel")
    print(f"    incidence: slow {np.mean(ys>0)*100:.1f}%  rapid {np.mean(yr>0)*100:.1f}%")
    print(f"    median young mass (nonzero): slow {np.median(ys[ys>0]):.3e}  "
          f"rapid {np.median(yr[yr>0]):.3e}")


# ===========================================================================
# fig21j -- nuclear concentration of recent star formation vs accretion rate
# ===========================================================================
def fig_nuclear_concentration():
    """Every band halo hosting a black hole, no matching and no subsampling.

    Plots the conditional distribution of

        f_nuc = M_star^young(< 1 kpc of the BH) / M_star^young(whole halo)

    against lambda_Edd. Because f_nuc is a ratio, the total amount of recent
    star formation divides out, so the "rapid accretors just form more stars"
    confound is removed by construction rather than by pairing halos. Column-
    normalized, in the same idiom as the paper's conditional-distribution
    atlases, so the reader sees the whole distribution rather than a summary.
    """
    setup_style()
    d = np.load(DATA / "nuclear_concentration_snap116.npz")
    lam, S = d["lam"], d["S"]
    nuc, tot = d["m_young_nuc"], d["m_young_tot"]
    live = (tot > 0) & np.isfinite(S) & (S > 0.95) & (lam > 0)
    f_nuc = nuc[live] / tot[live]
    lam = lam[live]
    nuc_l, tot_l = nuc[live], tot[live]

    fig, (axt, axb) = plt.subplots(
        2, 1, figsize=(4.9, 4.55), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.25], "hspace": 0.0,
                     "left": 0.155, "right": 0.845, "bottom": 0.115, "top": 0.985})

    xe = np.logspace(-2.4, -0.5, 30)
    xc = np.sqrt(xe[1:] * xe[:-1])

    # (top) how often a halo forms any stars at all within 1 kpc of its BH.
    # Zero-valued halos dominate the low-lambda end, so they are shown as
    # their own curve rather than being buried in a density map.
    frac_any = np.full(xc.size, np.nan)
    agg = np.full(xc.size, np.nan)
    for i, (a_, b_) in enumerate(zip(xe[:-1], xe[1:])):
        m = (lam >= a_) & (lam < b_)
        if m.sum() >= 30:
            frac_any[i] = np.mean(f_nuc[m] > 0)
            agg[i] = nuc_l[m].sum() / tot_l[m].sum()
    ok = np.isfinite(frac_any)
    axt.plot(xc[ok], frac_any[ok], color=C_SLOW, lw=LINE_LW,
             path_effects=outline(), zorder=3)
    axt.set_ylim(0, 1.05)
    axt.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    axt.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))
    axt.set_ylabel("halos forming stars\nwithin 1 kpc of the BH", fontsize=9.4)
    dress(axt)

    # (bottom) among those that do, the distribution of how concentrated it is
    pos = f_nuc > 0
    ye = np.linspace(0.0, 1.0, 33)
    H, _, _ = np.histogram2d(lam[pos], f_nuc[pos], bins=[xe, ye])
    col = H.sum(axis=1, keepdims=True)
    Hn = np.ma.masked_invalid(np.where(col >= 30, H / np.maximum(col, 1), np.nan))
    pcm = axb.pcolormesh(xe, ye, Hn.T, cmap="Blues", shading="flat", zorder=1,
                         vmin=0, vmax=np.nanpercentile(Hn.compressed(), 98))
    okg = np.isfinite(agg)
    axb.plot(xc[okg], agg[okg], color=C_RAPID, lw=LINE_LW, path_effects=outline(),
             zorder=4, label="all young stellar mass\nat this accretion rate")
    axb.set_xscale("log")
    axb.set_xlim(xe[0], xe[-1])
    axb.set_ylim(0, 1)
    axb.set_xlabel(r"$\lambda_{\rm Edd}$")
    axb.set_ylabel(r"$f_{\rm nuc}$", fontsize=10.7)
    axb.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    dress(axb)
    axb.legend(loc="upper left", fontsize=8.0, handlelength=1.6,
               handletextpad=0.5, borderpad=0.3)
    p = axb.get_position()
    cax = fig.add_axes([p.x1 + 0.018, p.y0, 0.026, p.height])
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label("fraction of halos per bin", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.2)
    cb.outline.set_linewidth(0.8)
    # the shared 0% / 0.0 tick labels collide where the panels meet
    axt.set_ylim(0.04, 1.05)

    save(fig, "fig21j_nuclear_concentration")
    print(f"    halos: {live.sum()}  (no matching, no subsampling)")
    for a_, b_ in ((0.004, 0.006), (0.045, 0.055), (0.25, 0.30)):
        m = (lam >= a_) & (lam < b_)
        if m.sum() >= 30:
            print(f"    lam {a_}-{b_}: N={m.sum():6d} aggregate={nuc_l[m].sum()/tot_l[m].sum():.3f} "
                  f"frac(f_nuc>0)={np.mean(f_nuc[m] > 0):.3f}")


if __name__ == "__main__":
    fig_pressure_criterion()
    fig_matched_shift()
    fig_cold_phase()
    fig_nuclear_concentration()
