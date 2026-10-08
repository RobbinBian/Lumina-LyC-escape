#!/bin/bash
#SBATCH --job-name=dfB
#SBATCH --output=/home/yuanbian/project/LyC/logs/dfB_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/dfB_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=180G
#SBATCH --time=16:00:00
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/analysis"
echo "[dfB] start $(date) on $(hostname)"
for job in \
  "plot_mstar_mhalo_relation.py" \
  "plot_mstar_halo_number_density.py" \
  "plot_muv_xiion_observational_axis.py --snaps 24 36 48 57 74 80 92 97 111 116 121" \
  "plot_band_resolved_escape.py" \
  "plot_sightline_bias.py" \
  "plot_polar_escape_mu_statistics.py" \
  "plot_mu_profile_shape_multiredshift.py" \
  "plot_representative_lyc_escape_spectra.py" ; do
  echo "=================== $job"
  # shellcheck disable=SC2086
  start=$SECONDS
  "$PY" $job || echo "[FAILED] $job"
  echo "[took] $((SECONDS-start))s"
done
echo "[dfB] syncing regenerated pdfs into text/fig"
for f in /home/yuanbian/project/LyC/figures/modern_astrophysics_series/*.pdf; do
  b=$(basename "$f")
  [ -f "/home/yuanbian/project/LyC/text/fig/$b" ] && cp -p "$f" "/home/yuanbian/project/LyC/text/fig/$b" && echo "[sync] $b"
done
echo "[dfB] done $(date)"
