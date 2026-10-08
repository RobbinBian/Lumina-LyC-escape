#!/bin/bash
#SBATCH --job-name=daemon_dbg
#SBATCH --output=/home/yuanbian/project/LyC/logs/daemon_debug_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/daemon_debug_%j.err
#SBATCH --partition=ou_mki,mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00

source ~/.bashrc 2>/dev/null
conda activate astro

cd /home/yuanbian/project/LyC/code/pipeline
python -u test_daemon_crash.py
