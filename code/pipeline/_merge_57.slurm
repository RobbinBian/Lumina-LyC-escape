#!/bin/bash
#SBATCH --job-name=mgnewgc57
#SBATCH --output=/home/yuanbian/project/LyC/logs/merge57_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/merge57_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
# These nodes cannot write to the pool: a task lands, burns no CPU and never
# writes. That is what stalled the first attempt at this merge on node1432
# after 330 MB. pipeline_halo.slurm carries the same exclusion.
#SBATCH --exclude=node[1431-1460]
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=96G --time=10:00:00
set -euo pipefail
cd /home/yuanbian/project/LyC/code/pipeline
$HOME/.conda/envs/astro/bin/python -u pipeline_halo.py --snap 57 --merge --dtm both \
    --tables-dir /home/yuanbian/project/LyC/tables_newgc \
    --catalogs-dir /orcd/pool/008/yuanbian/LyC/catalogs_newgc
ls -la /orcd/pool/008/yuanbian/LyC/catalogs_newgc/ion_057_*.hdf5
