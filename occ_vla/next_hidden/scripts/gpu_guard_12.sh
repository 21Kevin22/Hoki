#!/usr/bin/env bash
# Load log for GPUs 1-2 and host (plan C). Logs only; the world-model jobs are single offline processes.
cd "$(dirname "$0")/.."
while ! grep -q CHAIN_COSMOS_DONE results/logs/score_cosmos15_test.log 2>/dev/null; do
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | \
    awk -v ts="$(date -Is)" -F', ' '$1>0{printf "%s gpu%s mem=%d%% util=%s%% temp=%sC\n", ts,$1,$2*100/$3,$4,$5}' >> results/logs/gpu_guard_12.log
  sleep 60; done
