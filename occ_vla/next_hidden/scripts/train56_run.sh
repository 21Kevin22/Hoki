#!/usr/bin/env bash
# PREREG (56): runs ON dlsta. Waits for main16 to finish (results/logs/main16.exit) and GPU 0 / host memory / disk to be < 95%,
# then trains on GPU 0 only. Kills training if results/STOP_TRAIN56 appears. Writes results/logs/train56_<exp>.done ONLY if the
# final checkpoint exists. Usage: bash train56_run.sh <exp> [extra train56.py args, e.g. --steps 30 --save-interval 30]
EXP=$1; shift
NH=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden; LOGD=$NH/results/logs; cd /home/ubuntu/slocal1/third_party/openpi
exec 9> $NH/results/train56.lock; flock -n 9 || { echo "another train56 run holds the lock"; exit 1; }
rm -f $NH/results/STOP_TRAIN56 $LOGD/train56_$EXP.done
STEPS=4500; for i in $(seq 1 $#); do [ "${!i}" = --steps ] && { j=$((i+1)); STEPS=${!j}; }; done
until [ -f $LOGD/main16.exit ]; do sleep 300; done
echo "main16.exit=$(cat $LOGD/main16.exit) at $(date)" > $LOGD/train56_$EXP.alloc
until g=$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
      m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent $NH | tail -1 | tr -dc 0-9); n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
      [ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ]; do echo "wait n=$n g=$g m=$m d=$d $(date)" >> $LOGD/train56_$EXP.alloc; sleep 300; done
if ls -d $NH/checkpoints56/pi05_libero_cheese56_lora/$EXP/[0-9]* >/dev/null 2>&1; then RF=--resume; else RF=--overwrite; fi
echo "start $(date) resume_flag=$RF steps=$STEPS args=$*" >> $LOGD/train56_$EXP.alloc
export XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export HF_LEROBOT_HOME=/home/ubuntu/slocal1/lerobot HF_DATASETS_CACHE=/home/ubuntu/slocal1/hf_datasets_cache; mkdir -p $HF_DATASETS_CACHE
bash $NH/scripts/monitor_train56.sh $LOGD/monitor_train56_$EXP.log 0 & MON=$!
.venv/bin/python $NH/main/train56.py --exp-name $EXP $RF "$@" > $LOGD/train56_$EXP.log 2>&1 & TR=$!
echo "pid=$TR" >> $LOGD/train56_$EXP.alloc
while kill -0 $TR 2>/dev/null; do
  if [ -s $NH/results/STOP_TRAIN56 ]; then echo "STOP flag: $(cat $NH/results/STOP_TRAIN56)" >> $LOGD/train56_$EXP.log; kill $TR; fi
  sleep 30
done
kill $MON 2>/dev/null
CK=$NH/checkpoints56/pi05_libero_cheese56_lora/$EXP/$((STEPS-1))
for i in $(seq 1 60); do [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ] && break; sleep 10; done
if [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ]; then echo "DONE step=$((STEPS-1))" > $LOGD/train56_$EXP.done; else echo "NOT DONE (no $CK/params)" >> $LOGD/train56_$EXP.log; fi
