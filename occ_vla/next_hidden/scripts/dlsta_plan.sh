#!/usr/bin/env bash
# Runs ON dlsta (Kevin 2026-11-26: free all Hinton GPUs, move everything to dlsta, one job per GPU, free dlsta after).
# GPU 0-3: Cosmos shards 1-4 (already running). GPU 4: (13) remainder now.
# When GPU 0 frees: Cosmos shard 0. When GPU 1 frees: (15) UWM modes + scoring. When all Cosmos is done: Cosmos scoring on GPU 2.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
R=$PWD; C=/home/ubuntu/slocal1/third_party/cosmos-policy; U=/home/ubuntu/slocal1/third_party/unified-world-model
mkdir -p results/logs
shard_running() { ps -eo args | grep "[c]osmos_predict14" | grep -q "SHARD=$1" ; }
cos_pid_on() { for p in $(pgrep -f "[c]osmos_predict14"); do tr '\0' '\n' < /proc/$p/environ | grep -q "^CUDA_VISIBLE_DEVICES=$1$" && echo $p; done; }
# (13) on GPU 4
( source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
  GPU=4 NO_BRANCH=1 SCRIPT=main/run_vislog.py bash main/run_jobs_parallel_gpu.sh main/jobs_run13.txt run13d 4 > results/logs/run13d_launch.log 2>&1 ) &
# Cosmos shard 0 on GPU 0 once shard 1 (GPU 0) has finished
( while [ -n "$(cos_pid_on 0)" ]; do sleep 60; done
  cd $C && SHARD=0/5 CUDA_VISIBLE_DEVICES=0 .venv/bin/python $R/main/uwm14/cosmos_predict14.py > $R/results/logs/cosmos_predict_shard0.log 2>&1
  echo done > $R/results/logs/cosmos_shard0.done ) &
# (15) on GPU 1 once shard 2 (GPU 1) has finished
( while [ -n "$(cos_pid_on 1)" ]; do sleep 60; done
  (cd $U && CUDA_VISIBLE_DEVICES=1 .venv_uwm/bin/python $R/main/uwm14/uwm_modes15.py) > results/logs/uwm_modes15.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $U/.venv_uwm/bin/python main/uwm14/score15.py dev > results/logs/score15_dev.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $U/.venv_uwm/bin/python main/uwm14/score15.py test > results/logs/score15_test.log 2>&1
  echo CHAIN15_DONE >> results/logs/score15_test.log ) &
# Cosmos scoring on GPU 2 after all Cosmos predictions and the (15) selection
( until [ -f results/logs/cosmos_shard0.done ] && [ -z "$(pgrep -f '[c]osmos_predict14')" ]; do sleep 60; done
  until grep -q CHAIN15_DONE results/logs/score15_test.log 2>/dev/null; do sleep 60; done
  CUDA_VISIBLE_DEVICES=2 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py dev > results/logs/score_cosmos15_dev.log 2>&1
  CUDA_VISIBLE_DEVICES=2 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py test > results/logs/score_cosmos15_test.log 2>&1
  echo CHAIN_COSMOS_DONE >> results/logs/score_cosmos15_test.log ) &
wait
echo ALL_DONE > results/logs/dlsta_all.done
