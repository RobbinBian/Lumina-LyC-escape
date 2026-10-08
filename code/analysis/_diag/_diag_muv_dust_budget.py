"""How much does using the dust-free LyC budget inflate the bright end of fig20?

fig20 mixes dust-attenuated M_UV with a dust-free escaped budget. Rebuild the
same binned budget from the dtm (dust) catalogs and compare the cumulative
"fainter than M_UV" shares that fig20's contours sit at.
"""
import sys
from pathlib import Path
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
import numpy as np
import plot_muv_xiion_observational_axis as mx

DTM_CACHE = mx.CACHE_DIR / "muv_xiion_observational_axis_dtm_DIAG.npz"
mx.VARIANT = "dtm"
mx.cache_path = lambda: DTM_CACHE

snaps = [s for s in mx.discover_lyc_dtm_snaps() if s not in (126, 136)]
print("snaps:", snaps, flush=True)
dtm = mx.build_cache(snaps, chunk=1_000_000, force=True)
free = np.load(mx.CACHE_DIR / "muv_xiion_observational_axis_dustfree.npz")

def shares(d):
    e = np.asarray(d["muv_edges"], float)           # ascending: bright -> faint
    ld = np.asarray(d["log_dndot_esc"], float)      # (n_z, n_muv)
    w = np.where(np.isfinite(ld), 10.0**ld, 0.0)
    tot = w.sum(axis=1, keepdims=True)
    frac_fainter = np.cumsum(w, axis=1) / np.where(tot > 0, tot, np.nan)
    return e, frac_fainter, np.asarray(d["redshift"], float)

ef, ff, zf = shares(free)
ed, fd, zd = shares(dtm)
print(f"\n{'z':>6}  " + "  ".join(f"M={m:+.0f}" for m in (-21,-20,-19,-18,-17)))
print("        (dust-free share fainter than M  ->  dust share  [Delta])")
for i, z in enumerate(zf):
    j = int(np.argmin(np.abs(zd - z)))
    if abs(zd[j] - z) > 0.02: continue
    row = []
    for m in (-21.,-20.,-19.,-18.,-17.):
        a = np.interp(m, ef[:-1], ff[i]); b = np.interp(m, ed[:-1], fd[j])
        row.append(f"{a:.3f}->{b:.3f}[{b-a:+.3f}]")
    print(f"{z:6.2f}  " + "  ".join(row))
