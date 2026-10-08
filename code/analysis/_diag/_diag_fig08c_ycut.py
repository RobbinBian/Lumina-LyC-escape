"""How much of fig08c's upper (f_esc) panel lives below 3e-3 and 5e-3?"""
import sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
import numpy as np
import plot_property_density_atlas as A

prop = next(p for p in A.PROPERTIES if p.key == "mhalo")
stats = A.build_stats(prop)
snaps = [s for s in A.ATLAS_SNAPS if s in stats]
print("ATLAS_SNAPS 用到的:", snaps, "\n")
for cut in (3.0e-3, 5.0e-3):
    print(f"=== 截断在 {cut:g} ===")
    for s in snaps:
        e = A._property_combined_entry(prop, stats, s)
        fe = np.asarray(e["fesc_edges"], float)
        fc = np.asarray(e["fesc_centers"], float)
        for tag in ("dustfree", "dust"):
            k = f"hist_fesc_{tag}"
            if k not in e: continue
            h = np.asarray(e[k], float)           # (n_x, n_fesc)
            tot = h.sum()
            if tot <= 0: continue
            below = h[:, fc < cut].sum() / tot
            ridge = A.percentile_ridge(h, fc)     # (n_x, 3) = p16, p50, p84
            r = ridge[np.isfinite(ridge[:, 0]) & (ridge[:, 0] > 0), 0]
            clipped = int((r < cut).sum()); nb = int(r.size)
            print(f"  snap{s:03d} z={float(e['z']):5.2f} {tag:8s}  "
                  f"低于截断的计数占比 {100*below:6.3f}%   "
                  f"p16 落在截断以下的质量bin {clipped}/{nb}"
                  + (f"  (p16 最低 {r.min():.2e})" if nb else ""))
    print()
