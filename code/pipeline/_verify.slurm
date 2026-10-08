#!/bin/bash
#SBATCH --job-name=vfy
#SBATCH --output=/home/yuanbian/project/LyC/logs/verify_080_116_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/verify_080_116_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1460]
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=96G --time=06:00:00
set -euo pipefail
$HOME/.conda/envs/astro/bin/python -u /home/yuanbian/project/LyC/code/pipeline/_verify_080_116.py
