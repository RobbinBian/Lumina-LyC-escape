#!/bin/bash
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:$LD_LIBRARY_PATH
PY=$HOME/.conda/envs/astro/bin/python
cd $HOME/project/LyC/code/analysis
$PY plot_bh_activity_fesc_split.py --mass-grid && echo "mass-grid OK" || echo "mass-grid FAILED"
$PY plot_property_density_atlas.py && echo "atlas OK" || echo "atlas FAILED"
echo "=== ALL DONE ==="
