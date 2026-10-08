#!/bin/bash
#SBATCH --job-name=s66_mu_profile
#SBATCH --output=/home/yuanbian/project/LyC/logs/s66_mu_profile_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/s66_mu_profile_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
# Force a cache rebuild: the existing cache (2026-08-20) predates the
# snap066 addition and the 2026-08-24/25 dustfree catalog rewrites for
# 080/086/097/102/106/116/121, so it is reading stale data.
rm -f "$HOME/project/LyC/figures/_intermediate_cache/modern_astrophysics_series/mu_profile_shape_multiredshift_v3_dustfree.npz"
$HOME/.conda/envs/astro/bin/python3 plot_mu_profile_shape_multiredshift.py
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/mu_profile_shape_multiredshift.pdf /home/yuanbian/project/LyC/text/fig/
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/mu_profile_shape_multiredshift.png /home/yuanbian/project/LyC/text/fig/
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/mu_profile_shape_multiredshift_escaped_share.pdf /home/yuanbian/project/LyC/text/fig/ 2>/dev/null || true
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/mu_profile_shape_multiredshift_escaped_share.png /home/yuanbian/project/LyC/text/fig/ 2>/dev/null || true
