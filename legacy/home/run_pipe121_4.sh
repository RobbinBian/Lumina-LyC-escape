#!/bin/bash
#SBATCH --job-name=pipeline
#SBATCH --output=/home/yuanbian/project/LyC/logs/pipeline_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/pipeline_%A_%a.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --mem-per-cpu=4000
#SBATCH --time=24:00:00
#SBATCH --array=0-445
#SBATCH --export=ALL

# =============================================================================
# Streaming per-halo pipeline: build IC -> compute L -> COLT -> extract -> cleanup
#
# Each task processes multiple halos with --n-parallel concurrent COLT processes.
# Halos are assigned round-robin across tasks.
# Done logs enable safe restart if preempted.
#
# Usage:
#   sbatch --export=ALL,SNAP=121 pipeline_halo.slurm
#   # Consume existing ICs only (when disk is full):
#   sbatch --export=ALL,SNAP=121,EXISTING_ONLY=1 pipeline_halo.slurm
#   # Override task count for re-submitting individual tasks:
#   sbatch --export=ALL,SNAP=121,NUM_TASKS_OVERRIDE=497 --array=10,42 pipeline_halo.slurm
#
# After all tasks complete, merge partial catalogs:
#   python pipeline_halo.py --snap 121 --merge
# =============================================================================

set -euo pipefail

SNAP=${SNAP:?"Error: SNAP not set. Use: sbatch --export=ALL,SNAP=121 pipeline_halo.slurm"}
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules
. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

# Environment
export HDF5_USE_FILE_LOCKING=FALSE

# Round-robin task assignment
# NUM_TASKS_OVERRIDE: use when re-submitting individual tasks to keep assignment stable
TASK_ID="${SLURM_ARRAY_TASK_ID}"
NUM_TASKS="${NUM_TASKS_OVERRIDE:-${SLURM_ARRAY_TASK_COUNT}}"

# Parallel COLT processes per task (splits CPUs: 16 / 4 = 4 OMP threads each)
N_PARALLEL=${N_PARALLEL:-4}
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / N_PARALLEL ))

# Existing-only mode: only process halos with existing IC files
EXISTING_ONLY=${EXISTING_ONLY:-0}
EXISTING_FLAG=""
[[ "$EXISTING_ONLY" -eq 1 ]] && EXISTING_FLAG="--existing-only"

echo "[INFO] Job array task: ${TASK_ID} / ${NUM_TASKS}"
echo "[INFO] Snapshot: ${SNAP}"
echo "[INFO] CPUs: ${SLURM_CPUS_PER_TASK}, parallel: ${N_PARALLEL}"
echo "[INFO] Existing-only: ${EXISTING_ONLY}"
echo "[INFO] Hostname: $(hostname)"

cd "${PIPELINE_DIR}"

python pipeline_halo.py \
    --snap "${SNAP}" \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --n-parallel "${N_PARALLEL}" \
    ${EXISTING_FLAG} \
    --verbose

# ---- Auto-resubmit: only task 0 submits the next round ----
# After all tasks finish, task 0 checks if there's remaining work and resubmits.
# MAX_ROUNDS prevents infinite loops. Done logs ensure no duplicate work.
ROUND=${ROUND:-1}
MAX_ROUNDS=${MAX_ROUNDS:-20}

if [[ "${TASK_ID}" -eq 0 && "${ROUND}" -lt "${MAX_ROUNDS}" ]]; then
    echo "[RESUBMIT] Round ${ROUND}/${MAX_ROUNDS} complete for task 0."
    echo "[RESUBMIT] Submitting next round after all tasks finish..."

    # Chain job: waits for ALL tasks in this array to finish, then resubmits
    sbatch --dependency="afterany:${SLURM_ARRAY_JOB_ID}" \
        --job-name="resub_s${SNAP}" \
        --partition="${SLURM_JOB_PARTITION}" \
        --constraint=rocky8 \
        --nodes=1 --ntasks=1 --cpus-per-task=1 \
        --mem-per-cpu=4000 \
        --time=00:10:00 \
        --output="$HOME/project/LyC/logs/resubmit_${SNAP}_%j.out" \
        --error="$HOME/project/LyC/logs/resubmit_${SNAP}_%j.err" \
        --wrap="
            # Check if all halos are done (ok count matches expected)
            TOTAL_OK=\$(cat $HOME/project/LyC/tables/done_logs_pipeline/done_snap${SNAP}_*.tsv 2>/dev/null | awk -F'\t' 'NR>1 && !seen[\$1]++ && \$2==\"ok\"{n++}END{print n+0}')
            TOTAL_SKIP=\$(cat $HOME/project/LyC/tables/done_logs_pipeline/done_snap${SNAP}_*.tsv 2>/dev/null | awk -F'\t' 'NR>1 && !seen[\$1]++ && \$2==\"skip\"{n++}END{print n+0}')
            TOTAL_DONE=\$(( TOTAL_OK + TOTAL_SKIP ))
            echo \"[CHECK] ok=\${TOTAL_OK} skip=\${TOTAL_SKIP} total_done=\${TOTAL_DONE}\"

            # Read total halos from runlist
            RUNLIST=\"$HOME/project/LyC/tables/runlist_snap$(printf '%03d' ${SNAP}).tsv\"
            TOTAL_HALOS=\$(( \$(wc -l < \"\${RUNLIST}\") - 1 ))
            echo \"[CHECK] total_halos=\${TOTAL_HALOS}\"

            if [[ \${TOTAL_DONE} -ge \${TOTAL_HALOS} ]]; then
                echo \"[DONE] All halos processed! No resubmit needed.\"
            else
                echo \"[RESUBMIT] \$(( TOTAL_HALOS - TOTAL_DONE )) halos remaining. Submitting round \$(( ${ROUND} + 1 )).\"
                cd $HOME/project/LyC/code/pipeline
                sbatch --export=ALL,SNAP=${SNAP},ROUND=\$(( ${ROUND} + 1 )),MAX_ROUNDS=${MAX_ROUNDS} pipeline_halo.slurm
            fi
        "
fi

echo "[DONE] Task ${SLURM_ARRAY_TASK_ID} completed (round ${ROUND})"