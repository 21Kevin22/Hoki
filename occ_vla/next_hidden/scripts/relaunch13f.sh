#!/usr/bin/env bash
# Runs ON dlsta (2026-11-26): wait until the run13e runner has drained (STOP_NEW_EPISODES lets the 4 running episodes
# finish), then run the remaining H3b LOOK32FB episodes on GPU 4 and GPU 0 together (episode locks in run_closed_loop.py).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
while ps -eo args | grep -q "[j]obs_run13e.txt"; do sleep 30; done
rm -f results/STOP_NEW_EPISODES
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
GPU=4 PORT=8000 NO_BRANCH=1 SCRIPT=main/run_vislog.py bash main/run_jobs_parallel_gpu.sh main/jobs_run13f_gpu4.txt run13f4 4 > results/logs/run13f4_launch.log 2>&1 &
sleep 20
GPU=0 PORT=8001 NO_BRANCH=1 SCRIPT=main/run_vislog.py bash main/run_jobs_parallel_gpu.sh main/jobs_run13f_gpu0.txt run13f0 4 > results/logs/run13f0_launch.log 2>&1 &
wait
