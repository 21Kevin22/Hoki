#!/usr/bin/env bash
# Resume (13) after the host-memory stop of 2025-11-25 16:09 (caused by the (14) CPU replays). Finished episodes are
# skipped by run_closed_loop's resume rule. Waits for the UWM prediction run (GPU 0) to end first.
cd "$(dirname "$0")/.."
while ps -eo cmd | grep -q "[u]wm_predict14.py"; do sleep 30; done
rm -f results/STOP_NEW_EPISODES
( while ! grep -q "run13b_DONE" results/logs/run13b_client.log 2>/dev/null; do
    read -r used total temp <<< "$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | tr -d ',')"
    host=$(free | awk '/Mem:/{printf "%d", ($2-$7)*100/$2}'); g=$(( used * 100 / total ))
    echo "$(date -Is) [run13b] gpu0_mem=${g}% temp=${temp}C host=${host}%" >> results/logs/gpu_guard.log
    if [ "$g" -gt 90 ] || [ "$temp" -gt 87 ] || [ "$host" -gt 90 ]; then echo gpu_guard > results/STOP_NEW_EPISODES; echo "$(date -Is) STOP" >> results/logs/gpu_guard.log; fi
    sleep 30; done ) &
NO_BRANCH=1 SCRIPT=main/run_vislog.py bash main/run_jobs_parallel.sh main/jobs_run13.txt run13b 4 > results/logs/run13b_launch.log 2>&1
wait
