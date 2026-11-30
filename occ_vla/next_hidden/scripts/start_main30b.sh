#!/usr/bin/env bash
# Runs ON dlsta (PREREG (30b)): CQBG-D on near + original scenes, guided server on GPUs 0,2,3,4 (GPU 1 = UWM for (27)).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
exec 9> results/logs/start_main30b.lock; flock -n 9 || { echo "another start_main30b is running"; exit 1; }
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
pids=()
for g in 0 2 3 4; do
  GPU=$g PORT=$((8000+g)) NO_BRANCH=1 SERVER=guided bash main/run_jobs_parallel_gpu.sh main/jobs_main30b_g$g.txt main30b_g$g 4 > results/logs/main30b_g${g}_launch.log 2>&1 &
  pids+=($!); sleep 20
done
for p in "${pids[@]}"; do wait $p; done
echo MAIN30B_DONE > results/logs/main30b.done
