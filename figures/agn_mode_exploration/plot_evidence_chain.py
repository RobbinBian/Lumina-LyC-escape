#!/usr/bin/env python3
"""The particle-level evidence chain behind the AGN interpretation (snap 116, z=5.0).

(a) The pressure criterion's suppression of the Bondi accretion rate is spent
    below lambda_Edd ~ 0.02, well short of the break, so it is not producing it.
(b) Matched in halo mass and star-formation rate, rapid accretors differ from
    slow ones in the neutral fraction of their central non-EoS gas and in
    almost nothing else -- not the star-forming mass fraction, not the density,
    and importantly not the temperature.
(c) Splitting that gas by temperature, the excess ionization sits in the cold
    phase, which is what photoionization does and collisional ionization
    cannot.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BREAK = (0.035, 0.066)
C_SLOW, C_RAPID = "#3a6ea5", "#c1462f"
XFLOOR = 3e-6
RNG = np.random.default_rng(7)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 9.0, "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.4,
    "axes.linewidth": 1.15, "xtick.direction": "in", "ytick.direction": "in",
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
})

rows = json.load(open(DATA / "matched_rows_snap116.json"))
gv = lambda s, k: np.array([r[k] for r in rows if r["side"] == s and np.isfinite(r[k])])

fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.95),
                         gridspec_kw={"wspace": 0.60, "left": 0.085,
                                      "right": 0.975, "bottom": 0.24, "top": 0.875})

# ------------------------------------------------------------------ panel (a)
j = np.load(DATA / "fesc_join_snap116.npz")
lam, S, fe = j["lam"], j["S"], j["fesc"]
live = np.isfinite(S) & (lam > 0)

ax = axes[0]
edges = np.logspace(-3.2, -0.4, 19)
xc = np.sqrt(edges[1:] * edges[:-1])
sm, slo, shi, fm = (np.full(xc.size, np.nan) for _ in range(4))
for i, (a_, b_) in enumerate(zip(edges[:-1], edges[1:])):
    m = live & (lam >= a_) & (lam < b_)
    if m.sum() < 25:
        continue
    sm[i], slo[i], shi[i] = np.percentile(S[m], [50, 16, 84])
    fm[i] = np.median(fe[m])
ax.axvspan(*BREAK, color="0.55", alpha=0.18, lw=0, zorder=1)
ok = np.isfinite(sm)
ax.fill_between(xc[ok], slo[ok], shi[ok], color=C_SLOW, alpha=0.20, lw=0)
ax.plot(xc[ok], sm[ok], "-", color=C_SLOW, lw=2.1,
        path_effects=[pe.Stroke(linewidth=3.4, foreground="white"), pe.Normal()])
ax.axhline(1.0, color="0.5", lw=0.7, ls=":")
ax.set_xscale("log")
ax.set_ylim(0, 1.26)
ax.set_xlabel(r"$\lambda_{\rm Edd}$")
ax.set_ylabel(r"$\dot M_{\rm BH}/\dot M_{\rm Bondi}$", color=C_SLOW)
ax.tick_params(axis="y", colors=C_SLOW)
for s in ("left",):
    ax.spines[s].set_color(C_SLOW)

ax2 = ax.twinx()
okf = np.isfinite(fm)
ax2.plot(xc[okf], fm[okf], "-", color=C_RAPID, lw=2.1,
         path_effects=[pe.Stroke(linewidth=3.4, foreground="white"), pe.Normal()])
ax2.set_ylabel(r"median $f_{\rm esc}$", color=C_RAPID)
ax2.tick_params(axis="y", colors=C_RAPID, direction="in")
ax2.spines["right"].set_color(C_RAPID)
ax2.set_ylim(0.25, 1.06)
ax.set_title("(a) suppression is spent\nbefore the break", fontsize=8.3, pad=3)
ax.annotate("suppressed", (1.15e-3, 0.055), fontsize=7.0, color=C_SLOW, ha="left")
ax.annotate("break", (np.sqrt(BREAK[0] * BREAK[1]), 1.15), fontsize=7.2, color="0.3",
            ha="center", path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])

# ------------------------------------------------------------------ panel (b)
# Standardized shift: (median_rapid - median_slow) / robust sigma of the pool,
# so quantities in different units are directly comparable.
SPECS = [("eos_frac", "EoS frac.", lambda v: v),
         ("logdens_noneos", r"$\log\rho$", lambda v: v),
         ("logT", r"$\log T$", lambda v: v),
         ("xhi_noneos", r"$\log x_{\rm HI}$", lambda v: np.log10(np.maximum(v, XFLOOR)))]

ax = axes[1]
ys = np.arange(len(SPECS))[::-1]
for y, (key, lab, tf) in zip(ys, SPECS):
    vs, vr = tf(gv("slow", key)), tf(gv("rapid", key))
    pool = np.concatenate([vs, vr])
    sig = 1.4826 * np.median(np.abs(pool - np.median(pool)))
    eff = (np.median(vr) - np.median(vs)) / sig
    boot = np.array([
        (np.median(RNG.choice(vr, vr.size)) - np.median(RNG.choice(vs, vs.size))) / sig
        for _ in range(2000)])
    lo, hi = np.percentile(boot, [16, 84])
    col = C_RAPID if abs(eff) > 1 else "0.45"
    ax.plot([lo, hi], [y, y], color=col, lw=2.6, solid_capstyle="round", alpha=0.55)
    ax.plot([eff], [y], "o", color=col, ms=7, mec="white", mew=1.1, zorder=3)
    ax.annotate(f"{eff:+.2f}", (eff, y + 0.30), fontsize=7.4, ha="center",
                color=col, fontweight="bold" if abs(eff) > 1 else "normal")
ax.axvline(0.0, color="0.35", lw=0.9)
ax.set_yticks(ys)
ax.set_yticklabels([s[1] for s in SPECS], fontsize=8.2)
ax.set_ylim(-0.55, len(SPECS) - 0.35)
ax.set_xlabel("shift in units of the population scatter")
ax.set_title("(b) matched: $x_{\\rm HI}$ shifts,\n$T$ does not", fontsize=8.3, pad=3)
ax.tick_params(axis="y", length=0)

# ------------------------------------------------------------------ panel (c)
ax = axes[2]
for jx, key in enumerate(("xhi_cold", "xhi_hot")):
    for v, col, off in ((gv("slow", key), C_SLOW, -0.18), (gv("rapid", key), C_RAPID, 0.18)):
        v = np.log10(np.maximum(v, XFLOOR))
        bp = ax.boxplot([v], positions=[jx + off], widths=0.28, showfliers=False,
                        patch_artist=True, medianprops=dict(color="0.1", lw=1.5))
        bp["boxes"][0].set(facecolor=col, alpha=0.60, edgecolor="0.2", lw=0.9)
        for w in bp["whiskers"] + bp["caps"]:
            w.set(color="0.35", lw=0.9)
    ms, mr = np.median(gv("slow", key)), np.median(gv("rapid", key))
    top = max(np.log10(np.maximum(gv("slow", key), XFLOOR)).max(),
              np.log10(np.maximum(gv("rapid", key), XFLOOR)).max())
    ax.annotate(f"$\\times${mr/ms:.3f}", (jx, top + 0.26), fontsize=7.8, ha="center",
                color="0.1" if key == "xhi_cold" else "0.45",
                fontweight="bold" if key == "xhi_cold" else "normal")
fc_s, fc_r = np.median(gv("slow", "fcold")), np.median(gv("rapid", "fcold"))
ax.set_xticks([0, 1])
ax.set_xticklabels([r"cold  $T<10^{4.5}$K", r"hot  $T>10^{4.5}$K"], fontsize=7.8)
ax.set_xlim(-0.55, 1.55)
ax.set_ylim(-5.05, 0.15)
ax.set_ylabel(r"$\log_{10} x_{\rm HI}$  (non-EoS gas)")
ax.set_title("(c) the shift is in\nthe cold phase", fontsize=8.3, pad=3)
ax.annotate(f"cold mass fraction only $\\times${fc_r/fc_s:.2f}\n({fc_s:.2f}$\\to${fc_r:.2f}), so not heating",
            (0.5, 0.025), xycoords="axes fraction", fontsize=6.9, ha="center", va="bottom",
            color="0.25", linespacing=1.3)
fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=7, color=C_SLOW, alpha=0.75,
                               label=r"slow  ($\lambda_{\rm Edd}<0.02$)"),
                    plt.Line2D([], [], marker="s", ls="", ms=7, color=C_RAPID, alpha=0.75,
                               label=r"rapid  ($\lambda_{\rm Edd}\geq0.08$)")],
           loc="lower center", ncol=2, fontsize=8.0, handletextpad=0.4,
           columnspacing=2.2, bbox_to_anchor=(0.5, 0.015))

for a in list(axes) + [ax2]:
    a.tick_params(which="both", direction="in", top=False)

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"evidence_chain_partABC.{ext}")
print("[write]", HERE / "evidence_chain_partABC.pdf")
for key, lab, tf in SPECS:
    vs, vr = tf(gv("slow", key)), tf(gv("rapid", key))
    pool = np.concatenate([vs, vr])
    sig = 1.4826 * np.median(np.abs(pool - np.median(pool)))
    print(f"  {key:>16}: standardized shift {(np.median(vr)-np.median(vs))/sig:+.2f}")
