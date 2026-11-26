#!/usr/bin/env bash
# Resume (13) after the GPU-1 >95% stop of 2026-11-26 03:37 (UWM batch too large; fixed). Waits for run13b to drain.
cd "$(dirname "$0")/.."
until grep -q "run13b_DONE" results/logs/run13b_client.log 2>/dev/null; do sleep 30; done
rm -f results/STOP_NEW_EPISODES
NO_BRANCH=1 SCRIPT=main/run_vislog.py bash main/run_jobs_parallel.sh main/jobs_run13.txt run13c 4 > results/logs/run13c_launch.log 2>&1
