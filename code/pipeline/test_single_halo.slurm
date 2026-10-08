#!/bin/bash
#SBATCH --job-name=test_g6663
#SBATCH --output=/home/yuanbian/project/LyC/logs/test_g6663_%j.out
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8

. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

export HDF5_USE_FILE_LOCKING=FALSE

PYTHON="$HOME/.conda/envs/astro/bin/python3"
PIPELINE="$HOME/project/LyC/code/pipeline/pipeline_halo.py"

$PYTHON $PIPELINE --snap 121 --gid 6663 --dtm auto --verbose
