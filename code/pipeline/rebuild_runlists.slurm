#!/bin/bash
#SBATCH --job-name=rlnewgc
#SBATCH --output=/home/yuanbian/project/LyC/logs/rebuild_runlists_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/rebuild_runlists_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
$HOME/.conda/envs/astro/bin/python -u /home/yuanbian/project/LyC/code/pipeline/rebuild_runlists_newgc.py \
    --snaps 024,036,048,057,074,080,086,092,097,102,106,111,116,121,126,136 --no-tsv
