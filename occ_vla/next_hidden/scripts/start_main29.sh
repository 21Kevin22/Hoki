#!/usr/bin/env bash
# Runs ON dlsta (PREREG (29)): near + original scenes, guided server on GPU 0-4, 4 workers each.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
exec 9> results/logs/start_main29.lock; flock -n 9 || { echo "another start_main29 is running"; exit 1; }
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
pids=()
for g in 0 1 2 3 4; do
  GPU=$g PORT=$((8000+g)) NO_BRANCH=1 SERVER=guided bash main/run_jobs_parallel_gpu.sh main/jobs_main29_g$g.txt main29g$g 4 > results/logs/main29g${g}_launch.log 2>&1 &
  pids+=($!); sleep 20
done
for p in "${pids[@]}"; do wait $p; done
echo MAIN29_DONE > results/logs/main29.done
