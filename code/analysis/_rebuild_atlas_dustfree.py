import sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
import plot_property_density_atlas as pda
import plot_mstar_ndot_redshift_sequence as pmn

print("=== mstar atlas (fig08b): adding dustfree fesc stats ===", flush=True)
pmn.plot_density_atlas(force=False)

print("=== mhalo/sfr atlases (fig08c/fig08d): full dust+dustfree rebuild ===", flush=True)
for prop in pda.PROPERTIES:
    pda.plot_property_atlas(prop)

print("=== all atlases done ===", flush=True)
