#!/bin/bash
set -euo pipefail

PROJECT="/home/yuanbian/project/LyC"
PYTHON="${PYTHON:-/home/software/anaconda3/2023.07/bin/python}"
WAIT_PID="${1:-}"

export PYTHONUNBUFFERED=1
export HDF5_USE_FILE_LOCKING=FALSE

cd "$PROJECT"

echo "[INFO] source-term concentration nohup continuation"
echo "[INFO] host=$(hostname)"
echo "[INFO] python=$PYTHON"
echo "[INFO] wait_pid=${WAIT_PID:-none}"
date

if [[ -n "$WAIT_PID" ]]; then
  while true; do
    if ! ps -p "$WAIT_PID" -o cmd= 2>/dev/null | grep -q "plot_source_term_concentration.py"; then
      break
    fi
    echo "[INFO] waiting for active foreground process PID=$WAIT_PID"
    sleep 120
  done
fi

ALL_SNAPS=(24 36 48 57 74 80 92 97 102 106 111 116 121 126 131)
MISSING=()
for snap in "${ALL_SNAPS[@]}"; do
  cache="figures/_intermediate_cache/modern_astrophysics_series/source_term_concentration_snap$(printf '%03d' "$snap").npz"
  if [[ ! -s "$cache" ]]; then
    MISSING+=("$snap")
  fi
done

if (( ${#MISSING[@]} > 0 )); then
  echo "[INFO] missing caches: ${MISSING[*]}"
  "$PYTHON" code/analysis/plot_source_term_concentration.py \
    --snaps "${MISSING[@]}" \
    --xaxes mass \
    --skip-partial-age \
    --chunk-halos 1000000 \
    --max-star-rows 5000000
else
  echo "[INFO] no missing caches"
fi

echo "[INFO] rebuilding final all-catalog mass figure"
"$PYTHON" code/analysis/plot_source_term_concentration.py \
  --snaps "${ALL_SNAPS[@]}" \
  --xaxes mass \
  --skip-partial-age

date
echo "[INFO] finished"
