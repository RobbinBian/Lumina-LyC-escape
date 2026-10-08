#!/bin/bash
#SBATCH --job-name=corrnewgc57
#SBATCH --output=/home/yuanbian/project/LyC/logs/corr_newgc_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/corr_newgc_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1460]
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=128G --time=12:00:00
set -euo pipefail
cd /home/yuanbian/project/LyC/code/pipeline
NEW=/orcd/pool/008/yuanbian/LyC/catalogs_newgc
P=$HOME/.conda/envs/astro/bin/python
echo "################ outside-star correction: snap 57"
$P -u correct_outside_stars.py --snap 57 --dtm both --catalogs-dir $NEW
echo "---- datasets now present in ion_057_dtm.hdf5:"
$P -c "
import h5py, hdf5plugin
with h5py.File('$NEW/ion_057_dtm.hdf5','r') as f:
    ks=sorted(f.keys()); print(len(ks),'datasets'); print([k for k in ks if 'corr' in k or 'outside' in k])
"
