#!/bin/bash
set -u
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
PY=$HOME/.conda/envs/astro/bin/python
S=$HOME/project/LyC/code/analysis/plot_property_escape_sweep_grid.py
SRC=$HOME/project/LyC/figures/modern_astrophysics_series/fig06c_property_escape_sweep_grid_mhalo_only_no126_136.png
D=$HOME/project/LyC/figures/_scratch_lab; mkdir -p $D
cd $HOME/project/LyC/code/analysis
cp $S $S.bak
run() {
  $PY - "$1" <<'PY'
import sys, re, pathlib
p=pathlib.Path("plot_property_escape_sweep_grid.py"); s=p.read_text()
s=re.sub(r'axes\[2, 0\]\.set_ylabel\(r"[^"]*"\)', lambda m: 'axes[2, 0].set_ylabel(r"%s")' % sys.argv[1], s)
p.write_text(s)
PY
  $PY plot_property_escape_sweep_grid.py --only mhalo >/dev/null 2>&1
  if cp "$SRC" "$D/lab_$2.png"; then echo "  ok $2"; else echo "  COPY FAILED $2"; fi
}
run '$\dot N_{\rm esc}\ \mathrm{CDF}$'            ndot_cdf
run '$\mathrm{Escaped\ share}$'                    escaped_share
run '$\mathrm{Escaped\ Share}\ \ (>M_{\rm halo})$' current
cp $S.bak $S && rm $S.bak
ls -l $D/ | tail -4
echo "=== ALL DONE ==="
