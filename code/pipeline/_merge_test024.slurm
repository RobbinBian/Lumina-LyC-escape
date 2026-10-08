#!/bin/bash
#SBATCH --job-name=mg024
#SBATCH --output=/home/yuanbian/project/LyC/logs/merge024_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/merge024_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=32G --time=02:00:00
set -euo pipefail
cd /home/yuanbian/project/LyC/code/pipeline
P=$HOME/.conda/envs/astro/bin/python
NEW=/orcd/pool/008/yuanbian/LyC/catalogs_newgc

echo "########## STEP 1: normal merge (no existing file -> guard should be silent)"
$P -u pipeline_halo.py --snap 24 --merge --dtm both \
   --tables-dir /home/yuanbian/project/LyC/tables_newgc --catalogs-dir $NEW
echo "result:"; ls -la $NEW/ion_024_*.hdf5

echo
echo "########## STEP 2: hide 30 of 40 partials, merge again -> guard MUST refuse"
mkdir -p /tmp/held024
mv $(ls $NEW/partial_snap024_dtm/*.hdf5 | head -30) /tmp/held024/
set +e
$P -u pipeline_halo.py --snap 24 --merge --dtm auto \
   --tables-dir /home/yuanbian/project/LyC/tables_newgc --catalogs-dir $NEW
RC=$?
set -e
echo "exit code = $RC (non-zero means the guard fired)"
mv /tmp/held024/*.hdf5 $NEW/partial_snap024_dtm/
echo "partials restored: $(ls $NEW/partial_snap024_dtm/*.hdf5 | wc -l)"
echo "catalog after refusal (must be unchanged):"; ls -la $NEW/ion_024_dtm.hdf5
$P -c "
import h5py, hdf5plugin
with h5py.File('$NEW/ion_024_dtm.hdf5','r') as f: print('rows =', f['gid'].shape[0])
"
