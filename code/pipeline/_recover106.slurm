#!/bin/bash
#SBATCH --job-name=rec106
#SBATCH --output=/home/yuanbian/project/LyC/logs/recover106_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/recover106_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=48G --time=04:00:00
set -euo pipefail
$HOME/.conda/envs/astro/bin/python -u /home/yuanbian/project/LyC/code/pipeline/recover_snap106_missing.py
