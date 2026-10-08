import sys; sys.path.insert(0,"/home/yuanbian/project/LyC/code/analysis")
import numpy as np, plot_property_density_atlas as A
for prop in A.PROPERTIES:
    stats=A.build_stats(prop)
    print(f"\n### {prop.key} ({prop.out_stem})")
    for s in [x for x in A.ATLAS_SNAPS if x in stats]:
        e=A._property_combined_entry(prop,stats,s)
        fc=np.asarray(e["fesc_centers"],float)
        hk=[k for k in e if isinstance(k,str) and k.startswith("hist_fesc")]
        for k in hk:
            h=np.asarray(e[k],float); tot=h.sum()
            if tot<=0: continue
            b3=h[:,fc<3e-3].sum()/tot; b5=h[:,fc<5e-3].sum()/tot
            r=A.percentile_ridge(h,fc); r=r[np.isfinite(r[:,0])&(r[:,0]>0),0]
            print(f"  snap{s:03d} z={float(e['z']):5.2f} {k:20s} <3e-3:{100*b3:7.4f}%  <5e-3:{100*b5:7.4f}%  p16min={r.min():.2e}" if r.size else "")
