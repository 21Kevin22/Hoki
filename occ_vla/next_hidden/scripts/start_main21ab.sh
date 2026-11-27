#!/usr/bin/env bash
# Runs ON dlsta (PREREG (21)): CQBR0 (guided server, lam 0) on GPU 0-1, CQB re-run (stock server) on GPU 2-3. Single instance.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
exec 9> results/logs/start_main21ab.lock; flock -n 9 || { echo "already running"; exit 1; }
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
pids=()
for g in 0 1; do GPU=$g PORT=$((8000+g)) NO_BRANCH=1 SERVER=guided bash main/run_jobs_parallel_gpu.sh main/jobs_main21_g$g.txt main21g$g 4 > results/logs/main21g${g}_launch.log 2>&1 & pids+=($!); sleep 20; done
for g in 2 3; do GPU=$g PORT=$((8000+g)) NO_BRANCH=1 bash main/run_jobs_parallel_gpu.sh main/jobs_main21_g$g.txt main21g$g 4 > results/logs/main21g${g}_launch.log 2>&1 & pids+=($!); sleep 20; done
for p in "${pids[@]}"; do wait $p; done
echo MAIN21AB_DONE > results/logs/main21ab.done
