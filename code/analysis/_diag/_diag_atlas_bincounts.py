import sys; sys.path.insert(0,"/home/yuanbian/project/LyC/code/analysis")
import numpy as np, plot_property_density_atlas as A
prop=next(p for p in A.PROPERTIES if p.key=="mhalo")
stats=A.build_stats(prop)
print(f"{'snap':>6}{'z':>7}  " + "  ".join(f"(x{cx},y{cy})" for cx,cy in ((2,2),(2,1),(1,1))))
print("        每格中位计数 / 已填格数 / 计数<10 的格占比")
for s in [x for x in A.ATLAS_SNAPS if x in stats]:
    st=stats[s]; z=float(st["z"])
    h0=np.asarray(st["hist_fesc_dustfree"],float)   # 原生 (n_x, n_fesc)
    out=[]
    for cx,cy in ((2,2),(2,1),(1,1)):
        xg=A.base.fixed_width_bin_groups(h0.shape[0],cx); yg=A.base.fixed_width_bin_groups(h0.shape[1],cy)
        h=np.add.reduceat(np.add.reduceat(h0,[a for a,_ in xg],axis=0),[a for a,_ in yg],axis=1)
        nz=h[h>0]
        out.append(f"{np.median(nz):8.0f}/{nz.size:5d}/{100*(nz<10).mean():4.1f}%")
    print(f"{s:>6}{z:7.2f}  " + "  ".join(out))
