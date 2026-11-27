#!/usr/bin/env bash
# Generic single-instance runner on dlsta: start_runner.sh <gpu> <jobfile> <name> <server: stock|guided|oft> [extra env...]
# Episode locks let several runners share one job list. One runner per GPU (flock per GPU).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
g=$1; J=$2; N=$3; S=$4; shift 4
exec 9> results/logs/gpu$g.lock; flock -n 9 || { echo "GPU $g already has a runner"; exit 1; }
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
env "$@" GPU=$g PORT=$((8000+g)) NO_BRANCH=1 SERVER=$S bash main/run_jobs_parallel_gpu.sh $J $N 4 > results/logs/${N}_launch.log 2>&1
echo DONE > results/logs/$N.done
