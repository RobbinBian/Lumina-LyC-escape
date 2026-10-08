import sys; sys.path.insert(0,"/home/yuanbian/project/LyC/code/analysis")
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import plot_property_density_atlas as A
OUT=Path("/home/yuanbian/project/LyC/figures/_scratch_bins")
prop=next(p for p in A.PROPERTIES if p.key=="mhalo")
for cx,cy in ((2,2),(2,1),(1,1)):
    A.ATLAS_X_COARSEN=cx; A.ATLAS_FESC_COARSEN=cy; A.ATLAS_NDOT_COARSEN=cy
    prop2=A.PropertySpec(**{**prop.__dict__, "out_stem": f"binvar_x{cx}_y{cy}"})
    A.OUT_DIR=OUT
    A.plot_property_atlas(prop2)
    print(f"[done] x{cx} y{cy}", flush=True)
