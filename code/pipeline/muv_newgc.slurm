#!/bin/bash
#SBATCH --job-name=muvnew
#SBATCH --output=/home/yuanbian/project/LyC/logs/muvnew_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/muvnew_%A_%a.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=120G
#SBATCH --time=8:00:00
#SBATCH --array=0-13
# Regenerate muv_*.hdf5 under catalogs_newgc so every input the figures use
# lives in one place. The inputs (PartType4, GroupLenType, fof_subhalo_tab,
# BPASS) are upstream and unchanged, so the content should match the existing
# files in catalogs/, but the provenance stops being an exception.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
SNAPS=(24 36 48 57 74 80 86 92 97 102 106 111 116 121)
S=${SNAPS[$SLURM_ARRAY_TASK_ID]}
cd "$HOME/project/LyC/code/analysis"
echo "=== muv snap${S} start $(date +%H:%M:%S) ==="
"$HOME/.conda/envs/astro/bin/python" compute_group_uv_luminosity.py --snap "$S"
echo "=== muv snap${S} rc=$? $(date +%H:%M:%S) ==="
