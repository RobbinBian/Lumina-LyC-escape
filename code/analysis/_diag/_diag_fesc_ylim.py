import sys; sys.path.insert(0,"/home/yuanbian/project/LyC/code/analysis")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
import plot_property_density_atlas as A
print("FESC_FREQ_FLOOR =", A.FESC_FREQ_FLOOR)
prop=next(p for p in A.PROPERTIES if p.key=="mhalo")
stats=A.build_stats(prop); s=[x for x in A.ATLAS_SNAPS if x in stats][0]
e=A._property_combined_entry(prop,stats,s)
fe=np.asarray(e["fesc_edges"],float)
print("fesc_edges[0] =", fe[0], " fesc_edges[-1] =", fe[-1], " F_ESC_CLOUD =", A.base.F_ESC_CLOUD)
A.base.setup_style()
fig,ax=plt.subplots()
A._draw_fesc_panel(ax,e,icol=0,ncols=4)
print("=> _draw_fesc_panel 之后 ylim =", ax.get_ylim())
