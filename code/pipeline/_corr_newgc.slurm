#!/bin/bash
#SBATCH --job-name=corrnewgc
#SBATCH --output=/home/yuanbian/project/LyC/logs/corr_newgc_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/corr_newgc_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
# node1431-1460 cannot write to the pool; a merge stalled there for 35 min
# after 330 MB with no CPU use.
#SBATCH --exclude=node[1431-1460]
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=128G --time=12:00:00
set -euo pipefail
cd /home/yuanbian/project/LyC/code/pipeline
NEW=/orcd/pool/008/yuanbian/LyC/catalogs_newgc
P=$HOME/.conda/envs/astro/bin/python

# 024 first as the pilot: smallest, and this is the first time the correction
# runs against the new group catalog. set -e stops the rest if it fails.
for S in 24 36 48; do
  echo "################ outside-star correction: snap $S"
  $P -u correct_outside_stars.py --snap $S --dtm both --catalogs-dir $NEW
  echo "---- datasets now present in ion_$(printf '%03d' $S)_dtm.hdf5:"
  $P -c "
import h5py, hdf5plugin
with h5py.File('$NEW/ion_$(printf '%03d' $S)_dtm.hdf5','r') as f:
    ks=sorted(f.keys()); print(len(ks),'datasets'); print([k for k in ks if 'corr' in k or 'outside' in k])
"
done
