#!/bin/bash
# fill_queue.sh — Submit pipeline batches to fill available SLURM slots
#
# Usage:
#   ./fill_queue.sh                    # Submit snap097 tasks 250-445
#   ./fill_queue.sh 111                # Submit snap111 tasks
#   ./fill_queue.sh 97 446            # Submit snap097 with offset=446
#
# Run periodically (e.g., every 10 min) to fill slots as ghost jobs clear.

set -euo pipefail
cd "$(dirname "$0")"

SNAP=${1:-97}
OFFSET=${2:-0}
NUM_TASKS_TOTAL=${3:-4460}
BATCH_SIZE=5  # Small batches to maximize slot usage

# Find next unsubmitted array range
# Track what's already submitted in a state file
STATE_FILE="/tmp/fill_queue_snap${SNAP}_offset${OFFSET}.state"
NEXT_START=$(cat "$STATE_FILE" 2>/dev/null || echo 0)

submitted=0
for start in $(seq "$NEXT_START" "$BATCH_SIZE" 445); do
  end=$((start + BATCH_SIZE - 1))
  [ $end -gt 445 ] && end=445

  result=$(sbatch --export=ALL,SNAP=${SNAP},DTM=both,TASK_ID_OFFSET=${OFFSET},NUM_TASKS_TOTAL=${NUM_TASKS_TOTAL} \
    --array=${start}-${end} pipeline_halo.slurm 2>&1)

  if echo "$result" | grep -q "Submitted"; then
    submitted=$((submitted + end - start + 1))
    echo "$((end + 1))" > "$STATE_FILE"
  else
    echo "[FULL] Stopped at array=${start} after submitting ${submitted} tasks"
    break
  fi
done

if [ $submitted -gt 0 ]; then
  echo "[OK] Submitted ${submitted} tasks for snap${SNAP} offset=${OFFSET} (array ${NEXT_START}-$((NEXT_START + submitted - 1)))"
fi

# Summary
echo "[QUEUE] $(squeue -u yuanbian --format="%T" --noheader 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
