"""Do fast accretors lose more or less of their LyC to dust than slow ones?

Oliver: quasar-mode heating should sputter the dust around the black hole.
COLT already zeroes dust above T_sputter = 1e6 K, so the question is whether
the net effect shows up as a smaller dust loss for the faster-accreting half.
"""
import sys; sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
import numpy as np
import plot_bh_activity_fesc_split as B

pay = B.build_cache(force=False)
print(f"{'band':<26}{'z':>6}{'slow loss':>11}{'fast loss':>11}{'fast-slow':>11}{'N_slow':>9}{'N_fast':>9}")
for lo_m, hi_m, label in B.MASS_GRID_BANDS:
    tag = label or f"logM {lo_m:.2f}-{hi_m:.2f}"
    for snap in B.SNAPS:
        z = float(pay[f"snap{snap:03d}_z"])
        lm = pay[f"snap{snap:03d}_logm"].astype(float)
        fe = pay[f"snap{snap:03d}_fesc"].astype(float)
        fd = pay[f"snap{snap:03d}_fesc_dtm"].astype(float)
        md = pay[f"snap{snap:03d}_mdot"].astype(float) * B.MDOT_UNIT_MSUN_PER_YR
        mb = pay[f"snap{snap:03d}_mbh"].astype(float)
        mdb = pay[f"snap{snap:03d}_mdotbondi"].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = md / (B.EDD_COEFF_MSUN_PER_YR * mb)
            S = pay[f"snap{snap:03d}_mdot"].astype(float) / mdb
        ok = (lm >= lo_m) & (lm < hi_m) & np.isfinite(lam) & (lam > 0) \
             & np.isfinite(S) & (S > 0.95) & np.isfinite(fe) & np.isfinite(fd) & (fe > 0)
        if np.count_nonzero(ok) < 2 * B.MIN_PER_QUARTILE: continue
        cut = float(np.median(lam[ok]))
        loss = 1.0 - fd / np.where(fe > 0, fe, np.nan)      # 被尘埃吃掉的份额
        out = []
        for sel in (ok & (lam < cut), ok & (lam >= cut)):
            v = loss[sel]; v = v[np.isfinite(v)]
            out.append((np.median(v) if v.size else np.nan, v.size))
        (ls, ns), (lf, nf) = out
        print(f"{tag:<26}{z:6.2f}{ls:11.4f}{lf:11.4f}{lf-ls:+11.4f}{ns:9d}{nf:9d}")
