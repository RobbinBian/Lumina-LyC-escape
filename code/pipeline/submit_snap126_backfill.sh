#!/bin/bash
# Submit snap126 backfill tasks when queue has room.
# Run repeatedly until "Total submitted: 50/50 needed tasks."
cd "$(dirname "$0")"
~/.conda/envs/astro/bin/python3 backfill_snap.py 126 --submit --max-tasks 80
