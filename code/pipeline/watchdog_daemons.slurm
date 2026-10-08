#!/bin/bash
#SBATCH --job-name=lycwatchdog
#SBATCH --output=/home/yuanbian/project/LyC/logs/lycwatchdog_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/lycwatchdog_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=32G
#SBATCH --time=7-00:00:00
# Long-lived poll-and-resubmit daemons for the isolated backfill campaign
# (watchdog_topup.py tops up under-target task counts; orchestrate_backfill_
# finish.py chains append->mstars->corr once a snapshot's gid population is
# fully done). Run as a SLURM job instead of nohup on the login node: this
# interactive session restarts periodically and kills nohup'd processes,
# but not submitted SLURM jobs (2026-07-24 lesson).
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[watchdog_daemons] start $(date) on $(hostname)"
"$PY" watchdog_topup.py >> "$HOME/project/LyC/logs/watchdog_topup.log" 2>&1 &
WD_PID=$!
"$PY" orchestrate_backfill_finish.py > "$HOME/project/LyC/logs/orchestrate.log" 2>&1 &
ORCH_PID=$!
echo "[watchdog_daemons] watchdog_topup pid=$WD_PID  orchestrate pid=$ORCH_PID"
# wait -n returns the dead child's nonzero status; under `set -e` that aborted
# the whole job and took the SURVIVING daemon down with it (this exact failure
# killed the 15:10 daemons silently on 2026-07-24). Never let one daemon's
# death propagate.
wait -n || true
echo "[watchdog_daemons] one of the daemons exited at $(date) -- see logs"
wait || true
