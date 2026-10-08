#!/bin/bash
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:$LD_LIBRARY_PATH
PY=$HOME/.conda/envs/astro/bin/python
cd $HOME/project/LyC/code/analysis
for a in "--mass-grid" "--violin-mass-grid"; do
  echo "=== [$a] $(date +%H:%M:%S) ==="; $PY plot_bh_activity_fesc_split.py $a && echo "OK" || echo "FAILED"
done
echo "=== [atlas] $(date +%H:%M:%S) ==="; $PY plot_property_density_atlas.py && echo "OK" || echo "FAILED"
echo "=== ALL DONE ==="
