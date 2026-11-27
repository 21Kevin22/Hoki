#!/usr/bin/env bash
# Runs ON dlsta (PREREG (21) CQBG-L): usage start_main21l.sh <gpu> <jobfile>. Episode locks let a second runner share the list.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
g=$1; J=$2
exec 9> results/logs/start_main21l_g$g.lock; flock -n 9 || { echo "already running on $g"; exit 1; }
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
GPU=$g PORT=$((8000+g)) NO_BRANCH=1 SERVER=guided bash main/run_jobs_parallel_gpu.sh $J main21lg$g 4 > results/logs/main21lg${g}_launch.log 2>&1
echo DONE > results/logs/main21l_g$g.done
