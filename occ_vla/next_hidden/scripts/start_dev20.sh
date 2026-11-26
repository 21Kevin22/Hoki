#!/usr/bin/env bash
# Runs ON dlsta (PREREG (20) lambda selection): 45 dev episodes, guided server, one runner per GPU, 3 workers each.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
for g in 0 1 2 3 4; do
  GPU=$g PORT=$((8000+g)) NO_BRANCH=1 SERVER=guided bash main/run_jobs_parallel_gpu.sh main/jobs_dev20_g$g.txt dev20g$g 3 > results/logs/dev20g${g}_launch.log 2>&1 &
  sleep 20
done
wait
echo DEV20_DONE > results/logs/dev20.done
