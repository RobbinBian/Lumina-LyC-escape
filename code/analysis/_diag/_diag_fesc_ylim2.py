import sys; sys.path.insert(0,"/home/yuanbian/project/LyC/code/analysis")
import matplotlib; matplotlib.use("Agg")
import numpy as np, plot_property_density_atlas as A
seen=[]
orig=A._draw_fesc_panel
def spy(ax, entry, **kw):
    seen.append(ax); return orig(ax, entry, **kw)
A._draw_fesc_panel=spy
prop=next(p for p in A.PROPERTIES if p.key=="mhalo")
A.plot_property_atlas(prop)
print("\nFESC_FREQ_FLOOR =", A.FESC_FREQ_FLOOR)
for i,ax in enumerate(seen):
    yt=[t for t in ax.get_yticks()]
    print(f"  fesc ax[{i}] ylim={ax.get_ylim()}  yticks={['%.4g'%t for t in yt]}")
