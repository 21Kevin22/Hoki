#!/usr/bin/env bash
# PREREG (57) add. 2 (FT57): runs ON dlsta. Waits for the (58) chain (next_hidden_v58/results/logs/chain58.exit) and GPU 0 / host memory / disk to be < 95%,
# then trains on GPU 0 only. Kills training if results/STOP_TRAIN57E2E appears. Writes results/logs/train57e2e_<exp>.done ONLY if the
# final checkpoint exists. Usage: bash train57e2e_run.sh <exp> [extra train57e2e.py args, e.g. --steps 30 --save-interval 30]
EXP=$1; shift
NH=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden; LOGD=$NH/results/logs; cd /home/ubuntu/slocal1/third_party/openpi
exec 9> $NH/results/train57e2e.lock; flock -n 9 || { echo "another train57e2e run holds the lock"; exit 1; }
rm -f $NH/results/STOP_TRAIN57E2E $LOGD/train57e2e_$EXP.done
STEPS=4500; for i in $(seq 1 $#); do [ "${!i}" = --steps ] && { j=$((i+1)); STEPS=${!j}; }; done
C58=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v58/results/logs/chain58.exit
until [ -f $C58 ]; do sleep 300; done
echo "chain58.exit=$(cat $C58) at $(date)" > $LOGD/train57e2e_$EXP.alloc
# audit A3: the (58) holes rerun (next_hidden_v58/run58h_dlsta.sh) waits for the same chain58.exit and also wants GPU 0; go after it
R58H=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v58/results/logs/run58h.exit
until [ -f $R58H ]; do sleep 300; done
echo "run58h.exit=$(cat $R58H) at $(date)" >> $LOGD/train57e2e_$EXP.alloc
until g=$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
      m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent $NH | tail -1 | tr -dc 0-9); n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l); u=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9)
      [ $n -eq 0 ] && [ $u -lt 1000 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ]; do echo "wait n=$n u=$u g=$g m=$m d=$d $(date)" >> $LOGD/train57e2e_$EXP.alloc; sleep 300; done
if ls -d $NH/checkpoints57e2e/pi05_libero_cheese57e2e_lora/$EXP/[0-9]* >/dev/null 2>&1; then RF=--resume; else RF=--overwrite; fi
echo "start $(date) resume_flag=$RF steps=$STEPS args=$*" >> $LOGD/train57e2e_$EXP.alloc
export XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export HF_LEROBOT_HOME=/home/ubuntu/slocal1/lerobot HF_DATASETS_CACHE=/home/ubuntu/slocal1/hf_datasets_cache; mkdir -p $HF_DATASETS_CACHE
bash $NH/scripts/monitor_train57e2e.sh $LOGD/monitor_train57e2e_$EXP.log 0 & MON=$!
.venv/bin/python $NH/main/train57e2e.py --exp-name $EXP $RF "$@" > $LOGD/train57e2e_$EXP.log 2>&1 & TR=$!
echo "pid=$TR" >> $LOGD/train57e2e_$EXP.alloc
while kill -0 $TR 2>/dev/null; do
  if [ -s $NH/results/STOP_TRAIN57E2E ]; then echo "STOP flag: $(cat $NH/results/STOP_TRAIN57E2E)" >> $LOGD/train57e2e_$EXP.log; kill $TR; fi
  sleep 30
done
kill $MON 2>/dev/null
CK=$NH/checkpoints57e2e/pi05_libero_cheese57e2e_lora/$EXP/$((STEPS-1))
for i in $(seq 1 60); do [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ] && break; sleep 10; done
if [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ]; then echo "DONE step=$((STEPS-1))" > $LOGD/train57e2e_$EXP.done; else echo "NOT DONE (no $CK/params)" >> $LOGD/train57e2e_$EXP.log; fi
