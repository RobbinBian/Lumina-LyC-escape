#!/bin/bash
#SBATCH --job-name=mgnewgc
#SBATCH --output=/home/yuanbian/project/LyC/logs/merge365748_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/merge365748_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=96G --time=08:00:00
set -euo pipefail
cd /home/yuanbian/project/LyC/code/pipeline
for S in 36 48 57; do
  echo "########## merging snap $S"
  $HOME/.conda/envs/astro/bin/python -u pipeline_halo.py --snap $S --merge --dtm both \
      --tables-dir /home/yuanbian/project/LyC/tables_newgc \
      --catalogs-dir /orcd/pool/008/yuanbian/LyC/catalogs_newgc
done
echo "########## results"
ls -la /orcd/pool/008/yuanbian/LyC/catalogs_newgc/ion_*.hdf5
