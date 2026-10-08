#!/bin/bash
#SBATCH --job-name=fig00_late
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig00_late_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig00_late_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# Submit with --dependency=afterok:<snap102-slab-job>; snap106 is already cached.
set -euo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$HOME/project/LyC/code/analysis"
PY="$HOME/.conda/envs/astro/bin/python"
IFS=: read -r -a snaps <<< "${SNAPS:-86:97:102:106:111:121}"
"$PY" -u plot_showcase_slab_multiz.py --snaps "${snaps[@]}" \
    --bottom-row uion --uion-smooth-cmpc 5 \
    --out-stem fig00_showcase_slab_multiz_resid

cd "$HOME/project/LyC/text"
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/lyc-fig00-late-build.XXXXXX")
env PATH="/orcd/software/community/001/pkg/tex-live/20251104/bin/x86_64-linux:$PATH" \
    latexmk -silent -pdf -interaction=nonstopmode -halt-on-error \
    -outdir="$BUILD_DIR" main.tex
cp "$BUILD_DIR/main.pdf" main.pdf
