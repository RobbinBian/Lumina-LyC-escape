#!/bin/bash
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
PY=$HOME/.conda/envs/astro/bin/python
S=$HOME/project/LyC/code/analysis/plot_band_resolved_escape.py
SRC=$HOME/project/LyC/figures/modern_astrophysics_series/fig07p_band_resolved_escape.png
D=$HOME/project/LyC/figures/_scratch_f07p
cd $HOME/project/LyC/code/analysis
cp $S $S.bak
run() {  # $1 MIN_MASSIVE  $2 MIN_N_MASSIVE  $3 tag
  $PY - "$1" "$2" <<'PY'
import sys, re, pathlib
p = pathlib.Path("plot_band_resolved_escape.py"); s = p.read_text()
s = re.sub(r'^MIN_MASSIVE = \d+', lambda m: f'MIN_MASSIVE = {sys.argv[1]}', s, flags=re.M)
s = re.sub(r'^MIN_N_MASSIVE = \d+', lambda m: f'MIN_N_MASSIVE = {sys.argv[2]}', s, flags=re.M)
p.write_text(s)
PY
  $PY plot_band_resolved_escape.py >/dev/null 2>&1
  cp "$SRC" "$D/f07p_$3.png" && echo "  ok $3"
}
run 100 50 base10      # 现状：10 个快照
run 50  50 plus057     # 加 snap057 (68 个晕)
run 1   1  plus048_057 # 再加 snap048 (3 个晕)
cp $S.bak $S && rm $S.bak
md5sum $D/*.png
echo "=== ALL DONE ==="
