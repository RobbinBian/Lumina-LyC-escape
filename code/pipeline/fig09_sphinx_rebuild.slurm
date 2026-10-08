#!/bin/bash
#SBATCH --job-name=fig09sphinx
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig09sphinx_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig09sphinx_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=64G
#SBATCH --time=8:00:00
# Force-rebuild the shared sphinx_style_threshold_stats cache with the
# expanded SNAPS list (added 111/116/126/136) and the SID-sort indexing fix
# in add_exact_subhalo_property_histograms. Strips snap121's cached keys
# first so it gets a genuine fresh re-read instead of load_stats()'s
# legacy-cache fallback silently reusing stale pre-rewrite values.
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/analysis"
echo "[fig09sphinx] start $(date) on $(hostname)"
"$PY" - <<'EOF'
import numpy as np
import plot_sphinx_style_diagnostics as sphinx

with np.load(sphinx.CACHE) as d:
    seed = {k: d[k] for k in d.files}
before = len(seed)
seed = {k: v for k, v in seed.items() if not k.startswith("snap121_")}
print(f"[strip] removed {before - len(seed)} snap121 keys", flush=True)

stats = sphinx.build_cache(seed=seed)
print("[done] snaps in cache:", sorted(int(s) for s in stats["snaps"]))
EOF
echo "[fig09sphinx] cache rebuild done $(date), rendering fig09"
"$PY" - <<'EOF'
import plot_budget_reselection_summary as m
m.plot_budget_reselection_summary(force=False)
EOF
echo "[fig09sphinx] done $(date)"
