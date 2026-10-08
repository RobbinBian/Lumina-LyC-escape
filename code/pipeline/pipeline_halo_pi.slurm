#!/bin/bash
#SBATCH --job-name=pipeline_pi
#SBATCH --output=/home/yuanbian/project/LyC/logs/pipeline_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/pipeline_%A_%a.err
#SBATCH --partition=pi_mvogelsb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --mem-per-cpu=1500
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-59
#SBATCH --export=ALL

# =============================================================================
# pi_mvogelsb variant of pipeline_halo.slurm
#
# Differences from the main script:
#   - Runs on pi_mvogelsb partition (Vogelsberger group nodes)
#   - No --exclude (those nodes ARE pi_mvogelsb)
#   - --requeue: yields to higher-priority group jobs
#   - 60 tasks = 15 nodes × 4 tasks/node (full partition)
#   - Auto-resubmit chains back to THIS script (stays on pi_mvogelsb)
#   - NUM_TASKS_TOTAL defaults to 60 (single batch = one round)
#
# Usage:
#   sbatch --export=ALL,SNAP=74,DTM=both pipeline_halo_pi.slurm
#   sbatch --export=ALL,SNAP=57,DTM=both --array=0-19 pipeline_halo_pi.slurm
# =============================================================================

set -euo pipefail

trap 'echo "[TIMEOUT] Received SIGTERM, will proceed to resubmit"' TERM

SNAP=${SNAP:?"Error: SNAP not set. Use: sbatch --export=ALL,SNAP=74,DTM=both pipeline_halo_pi.slurm"}
DTM=${DTM:-both}
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules
. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

# Environment
export HDF5_USE_FILE_LOCKING=FALSE
export OMPI_MPIRUN="/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx/bin/mpirun"

# Explicit COLT_EXE: without this it silently falls back to config.py's
# default. Must also be threaded through the resubmit chain below so later
# rounds don't lose it.
COLT_EXE=${COLT_EXE:-"$HOME/colt/colt_nompi"}
COLT_EXE_ARG="--colt-exe ${COLT_EXE}"

# Task assignment: single batch (no offset chaining needed for 60 tasks)
TASK_ID_OFFSET=${TASK_ID_OFFSET:-0}
NUM_TASKS_TOTAL=${NUM_TASKS_TOTAL:-60}
TASK_ID=$(( SLURM_ARRAY_TASK_ID + TASK_ID_OFFSET ))
NUM_TASKS="${NUM_TASKS_OVERRIDE:-${NUM_TASKS_TOTAL}}"
BATCH_SIZE="${SLURM_ARRAY_TASK_COUNT}"

N_PARALLEL=${N_PARALLEL:-16}

EXISTING_ONLY=${EXISTING_ONLY:-0}
EXISTING_FLAG=""
[[ "$EXISTING_ONLY" -eq 1 ]] && EXISTING_FLAG="--existing-only"

SKIP_PHASE2=${SKIP_PHASE2:-1}  # Default skip Phase 2 on pi (simpler)
PHASE2_BATCH_SIZE="${BATCH_SIZE}"
[[ "$SKIP_PHASE2" -eq 1 ]] && PHASE2_BATCH_SIZE=0

KEEP_ICS=${KEEP_ICS:-0}
KEEP_ICS_FLAG=""
[[ "$KEEP_ICS" -eq 1 ]] && KEEP_ICS_FLAG="--keep-ics"

USE_DAEMON=${USE_DAEMON:-0}
DAEMON_FLAG=""
[[ "$USE_DAEMON" -eq 1 ]] && DAEMON_FLAG="--use-daemon"

echo "[INFO] Effective task: ${TASK_ID} / ${NUM_TASKS} (array=${SLURM_ARRAY_TASK_ID}, offset=${TASK_ID_OFFSET})"
echo "[INFO] Snapshot: ${SNAP}"
echo "[INFO] CPUs: ${SLURM_CPUS_PER_TASK}, parallel: ${N_PARALLEL}"
echo "[INFO] DTM: ${DTM}"
echo "[INFO] Partition: pi_mvogelsb"
echo "[INFO] Hostname: $(hostname)"

cd "${PIPELINE_DIR}"

PYTHON="$HOME/.conda/envs/astro/bin/python3"

# Resource monitor
MONITOR_LOG="/tmp/resource_monitor_pi_${TASK_ID}.log"
(while true; do
    printf "%s RSS_KB=%s LOAD=%s\n" "$(date +%s)" \
        "$(ps -o rss= -p $$ 2>/dev/null || echo 0)" \
        "$(cut -d' ' -f1-3 /proc/loadavg)"
    sleep 60
done > "${MONITOR_LOG}") &
MONITOR_PID=$!

"${PYTHON}" pipeline_halo.py \
    --snap "${SNAP}" \
    --dtm "${DTM}" \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --batch-size "${PHASE2_BATCH_SIZE}" \
    --n-parallel "${N_PARALLEL}" \
    ${COLT_EXE_ARG} \
    ${EXISTING_FLAG} \
    ${KEEP_ICS_FLAG} \
    ${DAEMON_FLAG} \
    --verbose &
PY_PID=$!
wait $PY_PID || true

kill $MONITOR_PID 2>/dev/null
cp "${MONITOR_LOG}" "$HOME/project/LyC/logs/" 2>/dev/null

# ---- Auto-resubmit: new round if halos remain ----
ROUND=${ROUND:-1}
MAX_ROUNDS=${MAX_ROUNDS:-50}

if [[ "${SLURM_ARRAY_TASK_ID}" -eq 0 && "${ROUND}" -lt "${MAX_ROUNDS}" ]]; then
    echo "[RESUBMIT] Round ${ROUND} complete. Checking progress..."

    sbatch --dependency="afterany:${SLURM_ARRAY_JOB_ID}" \
        --job-name="resub_pi_s${SNAP}" \
        --partition=pi_mvogelsb \
        --constraint=rocky8 \
        --requeue \
        --nodes=1 --ntasks=1 --cpus-per-task=1 \
        --mem-per-cpu=8000 \
        --time=01:00:00 \
        --output="$HOME/project/LyC/logs/resubmit_pi_${SNAP}_%j.out" \
        --error="$HOME/project/LyC/logs/resubmit_pi_${SNAP}_%j.err" \
        --wrap="
            # --- Check done-log progress ---
            if [[ \"${DTM}\" == \"both\" ]]; then
                DONE_DIR=\"$HOME/project/LyC/tables/done_logs_pipeline_both\"
            elif [[ \"${DTM}\" == \"0\" || \"${DTM}\" == \"0.0\" ]]; then
                DONE_DIR=\"$HOME/project/LyC/tables/done_logs_pipeline_dustfree\"
            else
                DONE_DIR=\"$HOME/project/LyC/tables/done_logs_pipeline_dtm\"
            fi
            eval \$(cat \${DONE_DIR}/done_snap${SNAP}_*.tsv 2>/dev/null | awk -F'\t' 'NR>1 {status[\$1]=\$2} END {for (g in status) {if (status[g]==\"ok\") ok++; else if (status[g]==\"skip\") skip++}; printf \"TOTAL_OK=%d TOTAL_SKIP=%d\", ok+0, skip+0}')
            TOTAL_DONE=\$(( TOTAL_OK + TOTAL_SKIP ))

            RUNLIST=\"$HOME/project/LyC/tables/runlist_snap$(printf '%03d' ${SNAP}).tsv\"
            TOTAL_HALOS=\$(awk -F'\t' 'NR>1 && \$3+0 >= 1 {n++} END {print n+0}' \"\${RUNLIST}\")
            echo \"[CHECK] ok=\${TOTAL_OK} skip=\${TOTAL_SKIP} done=\${TOTAL_DONE} total=\${TOTAL_HALOS}\"

            if [[ \${TOTAL_DONE} -ge \${TOTAL_HALOS} ]]; then
                echo \"[DONE] All halos for snap${SNAP} processed! No resubmit needed.\"
            else
                REMAIN=\$(( TOTAL_HALOS - TOTAL_DONE ))
                echo \"[RESUBMIT] \${REMAIN} halos remaining. Starting round \$(( ${ROUND} + 1 )).\"
                cd $HOME/project/LyC/code/pipeline
                sbatch --export=ALL,SNAP=${SNAP},DTM=${DTM},NUM_TASKS_TOTAL=${NUM_TASKS_TOTAL},ROUND=\$(( ${ROUND} + 1 )),MAX_ROUNDS=${MAX_ROUNDS},SKIP_PHASE2=${SKIP_PHASE2},COLT_EXE=${COLT_EXE} pipeline_halo_pi.slurm
            fi
        "
fi

echo "[DONE] Task ${TASK_ID} (array=${SLURM_ARRAY_TASK_ID}, offset=${TASK_ID_OFFSET}) completed (round ${ROUND})"
