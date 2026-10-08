#!/bin/bash
#SBATCH --job-name=verify_muv
#SBATCH --output=/orcd/home/002/yuanbian/project/LyC/figures/halo_selection_verification_20260909/muv_source_hosts_all_%j.log
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
cd /orcd/home/002/yuanbian/project/LyC
/orcd/home/002/yuanbian/.conda/envs/astro/bin/python -u - <<'PY'
from concurrent.futures import ProcessPoolExecutor
import sys,time,json
from pathlib import Path
sys.path.insert(0,'code/analysis')
from audit_muv_source_hosts import audit
snaps=[116,111,102,97,92,86,80,74,66,57,48,36,24]
t=time.time()
with ProcessPoolExecutor(max_workers=4) as pool:
 list(pool.map(audit,snaps))
out=Path('figures/halo_selection_verification_20260909')
rows=[json.loads((out/f'muv_source_hosts_{snap:03d}.json').read_text()) for snap in sorted(snaps+[121,106])]
summary={'snapshots':rows,'all15_exact_nstar_match':all(r['nstar_mismatch_groups']==0 for r in rows),'source_groups_audited':sum(r['group_count'] for r in rows),'source_stars_audited':sum(r['source_real_stars'] for r in rows),'other13_wall_seconds':time.time()-t,'summed_per_snapshot_wall_seconds':sum(r['elapsed_seconds'] for r in rows),'workers_for_other13':4}
(out/'muv_source_hosts_all15.json').write_text(json.dumps(summary,indent=2)+'\n')
print('ALL15 DONE', {k:v for k,v in summary.items() if k!='snapshots'},flush=True)
PY
