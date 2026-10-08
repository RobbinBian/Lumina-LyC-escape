import sys
sys.path.insert(0, ".")
import numpy as np
from plot_polar_escape_mu_statistics import (
    DEFAULT_SNAPS, REPR_SNAPS_DIST, MSTAR_BIN_EDGES, MSTAR_BIN_LABELS,
    ANISO_LO, ANISO_HI, MIN_HALOS, KDE_MIN_N, Z_PROVISIONAL, read_raw_rpol,
)

all_raw = {}
for snap in DEFAULT_SNAPS:
    d = read_raw_rpol(snap)
    if d is not None and len(d["rpol"]) >= KDE_MIN_N:
        all_raw[snap] = d

print("\n=== TOP ROW: representative snapshots ===")
for snap in REPR_SNAPS_DIST:
    if snap not in all_raw:
        print(f"snap{snap:03d} MISSING"); continue
    d = all_raw[snap]
    print(f"\nsnap{snap:03d} z={d['redshift']:.3f}")
    for lo, hi, lab in zip(MSTAR_BIN_EDGES[:-1], MSTAR_BIN_EDGES[1:], MSTAR_BIN_LABELS):
        mask = (d["log_mstar"] >= lo) & (d["log_mstar"] < hi)
        n = int(np.count_nonzero(mask))
        if n < KDE_MIN_N:
            print(f"  {lab}: N={n} (below KDE_MIN_N={KDE_MIN_N}, not plotted)")
            continue
        rp = d["rpol"][mask]; w = d["weights"][mask]
        # weighted median and 16-84 of log10(rpol), and photon-weighted mean rpol
        lrp = np.log10(np.clip(rp, 1e-3, 1e3))
        order = np.argsort(lrp)
        lrp_s, w_s = lrp[order], w[order]
        cw = np.cumsum(w_s) / np.sum(w_s)
        q16, q50, q84 = np.interp([0.16, 0.5, 0.84], cw, lrp_s)
        print(f"  {lab}: N={n}  log10(Rpol) weighted p16/p50/p84 = "
              f"{q16:+.3f} {q50:+.3f} {q84:+.3f}  (Rpol: {10**q16:.3f} {10**q50:.3f} {10**q84:.3f})")

print("\n=== BOTTOM ROW: photon fraction with Rpol outside [%.2f, %.2f], all snaps z>=%.2f ===" % (ANISO_LO, ANISO_HI, Z_PROVISIONAL))
sorted_snaps = sorted((s for s in all_raw if all_raw[s]["redshift"] >= Z_PROVISIONAL - 1e-6),
                      key=lambda s: all_raw[s]["redshift"])
for lo, hi, lab in zip(MSTAR_BIN_EDGES[:-1], MSTAR_BIN_EDGES[1:], MSTAR_BIN_LABELS):
    print(f"\n{lab}")
    for snap in sorted_snaps:
        d = all_raw[snap]
        mask = (d["log_mstar"] >= lo) & (d["log_mstar"] < hi)
        n = int(np.count_nonzero(mask))
        if n < MIN_HALOS:
            continue
        rp = d["rpol"][mask]; w = d["weights"][mask]; tw = np.sum(w)
        fp = float(np.sum(w[rp > ANISO_HI]) / tw)
        fe = float(np.sum(w[rp < ANISO_LO]) / tw)
        print(f"  snap{snap:03d} z={d['redshift']:.3f} N={n:6d}  "
              f"f(Rpol>{ANISO_HI})={fp:.4f}  f(Rpol<{ANISO_LO})={fe:.4f}  sum={fp+fe:.4f}")
