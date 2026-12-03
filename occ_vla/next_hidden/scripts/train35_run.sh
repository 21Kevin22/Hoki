#!/usr/bin/env bash
# (35) runs ON the training host (adam / dlsta), started by scripts/launch35.sh after preflight35 passed.
# Starts the watchdog, then training; kills training if results/STOP_TRAIN35 appears; writes <exp>.done ONLY if the
# final checkpoint step directory exists (no trusting exit codes or old markers).
# Usage: train35_run.sh <exp> <gpus> <batch> <steps> <save_interval>
EXP=$1; GPUS=$2; BATCH=$3; STEPS=$4; SAVE=$5
NH=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden; cd /home/ubuntu/slocal1/third_party/openpi
# one (35) training per host at a time: a second launch exits here (a duplicate start made two runs fight over GPUs 0,1 in smoke2g)
exec 9> $NH/results/train35.lock; flock -n 9 || { echo "another train35 run holds the lock"; exit 1; }
LOGD=$NH/results/logs; mkdir -p $LOGD; : > $LOGD/train35_$EXP.alloc; rm -f $NH/results/STOP_TRAIN35 $LOGD/train35_$EXP.done
bash $NH/scripts/monitor_train.sh $LOGD/monitor_train35_$EXP.log $GPUS & MON=$!
# resume from the last checkpoint if this exp already has one (never wipe saved steps)
if ls -d $NH/checkpoints35/pi05_libero_microwave35_lora/$EXP/[0-9]* >/dev/null 2>&1; then RESUME_FLAG=--resume; else RESUME_FLAG=--overwrite; fi
echo "resume_flag=$RESUME_FLAG warmup=${WARMUP:-none}" >> $LOGD/train35_$EXP.alloc
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
# allocator: ALLOC=bfc (default) with a memory cap MEMFRAC (no up-front reservation: PREALLOCATE stays false), or ALLOC=platform
ALLOC=${ALLOC:-bfc}; MEMFRAC=${MEMFRAC:-0.92}; echo "alloc=$ALLOC memfrac=$MEMFRAC" >> $LOGD/train35_$EXP.alloc
if [ "$ALLOC" = platform ]; then export XLA_PYTHON_CLIENT_ALLOCATOR=platform; elif [ "$ALLOC" = async ]; then export TF_GPU_ALLOCATOR=cuda_malloc_async XLA_PYTHON_CLIENT_MEM_FRACTION=$MEMFRAC; else export XLA_PYTHON_CLIENT_MEM_FRACTION=$MEMFRAC; fi
PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=$GPUS \
  .venv/bin/python $NH/main/train35.py --exp-name $EXP --steps $STEPS --batch $BATCH --save-interval $SAVE --fsdp $NG --repo ${REPO:-occvla/libero_microwave35} ${WARMUP:+--warmup $WARMUP} ${SEED:+--seed $SEED} $RESUME_FLAG \
  > $LOGD/train35_$EXP.log 2>&1 & TR=$!
while kill -0 $TR 2>/dev/null; do
  if [ -s $NH/results/STOP_TRAIN35 ]; then echo "STOP flag: $(cat $NH/results/STOP_TRAIN35)" >> $LOGD/train35_$EXP.log; kill $TR; fi
  sleep 30
done
kill $MON 2>/dev/null
LAST=$((STEPS-1)); CK=$NH/checkpoints35/pi05_libero_microwave35_lora/$EXP/$LAST
for i in $(seq 1 60); do [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ] && break; sleep 10; done   # orbax saves asynchronously
if [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ]; then echo "DONE step=$LAST" > $LOGD/train35_$EXP.done; else echo "NOT DONE (no $CK/params)" >> $LOGD/train35_$EXP.log; fi
