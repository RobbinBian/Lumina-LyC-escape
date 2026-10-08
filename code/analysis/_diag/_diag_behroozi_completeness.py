"""Behroozi-HMF completeness: N(all FoF > M) / N_HMF(> M), per snapshot."""
import sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
import numpy as np
import plot_fig5_fig6_catalog_style as f56

pay = f56.build_behroozi_completeness_cache()
edges = pay["mass_edges"]; c = 0.5 * (edges[:-1] + edges[1:])
print("\nlogM  " + "  ".join(f"z={float(pay[f'snap{s:03d}_z']):5.2f}" for s in pay["snaps"]))
for lm in (8.0, 8.5, 9.0, 9.48, 10.0, 10.5, 11.0):
    row = [np.interp(lm, c, pay[f"snap{s:03d}_cum_comp"]) for s in pay["snaps"]]
    print(f"{lm:5.2f} " + "  ".join(f"{v:7.3f}" for v in row))
