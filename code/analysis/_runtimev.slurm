#!/bin/bash
#SBATCH --job-name=runtimev
#SBATCH --output=/home/yuanbian/project/LyC/logs/runtimev_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/runtimev_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
set -euo pipefail
$HOME/.conda/envs/astro/bin/python -u /home/yuanbian/project/LyC/code/analysis/_diag_runtime_vintage.py
