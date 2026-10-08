#!/bin/bash
#SBATCH --job-name=wdog
#SBATCH --output=/home/yuanbian/project/LyC/logs/watchdog_daemon_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/watchdog_daemon_%j.err
#SBATCH --partition=ou_mki,mit_normal
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1404,1427,1447]
#SBATCH --mem-per-cpu=2000
#SBATCH --time=11:30:00
set +H
PIPE_DIR="$HOME/project/LyC/code/pipeline"
cd "$PIPE_DIR"

# Resubmit self FIRST (chain survives even if this instance dies/preempted)
sbatch --begin=now+11hours watchdog_daemon.slurm >/dev/null 2>&1

# Run watchdog every 15 min until ~11h, then this instance ends (successor already queued)
END=$(( $(date +%s) + 11*3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
    bash "$PIPE_DIR/watchdog.sh"
    sleep 900
done
