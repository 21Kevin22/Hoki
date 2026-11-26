#!/usr/bin/env bash
# dlsta: stop the (13) runner (server + workers) and start it again with rendering pinned to GPU 4.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
for p in $(ps -eo pid,args | awk '$3=="main/run_jobs_parallel_gpu.sh"{print $1}'); do kill $p; done
sleep 3
for p in $(ps -eo pid,args | awk '/run_vislog.py --cond/ && $2 ~ /python/ {print $1} /serve_policy.py --env LIBERO/ && $2 ~ /python/ {print $1}'); do kill $p; done
sleep 5
rm -f results/STOP_NEW_EPISODES
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
GPU=4 NO_BRANCH=1 SCRIPT=main/run_vislog.py setsid nohup bash main/run_jobs_parallel_gpu.sh main/jobs_run13.txt run13d 4 > results/logs/run13d_launch.log 2>&1 < /dev/null &
