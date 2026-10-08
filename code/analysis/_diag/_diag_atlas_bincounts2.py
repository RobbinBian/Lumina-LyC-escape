import sys; sys.path.insert(0,"/home/yuanbian/project/LyC/code/analysis")
import numpy as np, plot_property_density_atlas as A
prop=next(p for p in A.PROPERTIES if p.key=="mhalo")
stats=A.build_stats(prop); s=A.ATLAS_SNAPS[-1]
st=stats[s]
for k in st:
    v=np.asarray(st[k])
    if v.ndim==2: print(f"  {k}: shape={v.shape}  sum={v.sum():.4g}  min={v.min():.3g} max={v.max():.3g}")
print("  n_x_edges =", len(prop.edges), " n_FESC_EDGES =", len(A.base.FESC_EDGES))
h0=np.asarray(st["hist_fesc_dustfree"],float)
print("\n分组后总数是否守恒:")
for cx,cy in ((2,2),(2,1),(1,1)):
    xg=A.base.fixed_width_bin_groups(h0.shape[0],cx); yg=A.base.fixed_width_bin_groups(h0.shape[1],cy)
    h=np.add.reduceat(np.add.reduceat(h0,[a for a,_ in xg],axis=0),[a for a,_ in yg],axis=1)
    nz=h[h>0]
    print(f"  (x{cx},y{cy}) shape={h.shape} sum={h.sum():.6g}  nonzero={nz.size}  median={np.median(nz):.1f}  mean={nz.mean():.1f}")
