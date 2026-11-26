#!/usr/bin/env bash
# Runs ON dlsta (PREREG (18)): CQBS on the (11) scenes, 5 runners, one pi0.5 server per GPU, 4 workers each.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
for g in 0 1 2 3 4; do
  GPU=$g PORT=$((8000+g)) NO_BRANCH=1 bash main/run_jobs_parallel_gpu.sh main/jobs_main18_g$g.txt main18g$g 4 > results/logs/main18g${g}_launch.log 2>&1 &
  sleep 20
done
wait
echo MAIN18_DONE > results/logs/main18.done
