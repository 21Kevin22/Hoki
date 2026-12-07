#!/usr/bin/env bash
# PREREG (42) add. 12 rev 1 notes 8/10: main44 on adam GPUs 0,1 (FSDP 2, platform allocator), like train35_run.sh (unchanged).
# Runs ON adam from ~/slocal1/Hoki/occ_vla/next_hidden44 (adam's own repo copy is old and is not touched).
# Kills training if results/STOP_TRAIN44 appears; writes logs/train44_<exp>.done ONLY if the final checkpoint exists.
# Usage: bash train44_run.sh <exp> [extra train44.py args, e.g. --steps 30 --save-interval 30 for a smoke]
EXP=$1; shift
NH=$HOME/slocal1/Hoki/occ_vla/next_hidden44; cd $HOME/slocal1/third_party/openpi
exec 9> $NH/train44.lock; flock -n 9 || { echo "another train44 run holds the lock"; exit 1; }
mkdir -p $NH/logs $NH/results; rm -f $NH/results/STOP_TRAIN44 $NH/logs/train44_$EXP.done
STEPS=2000; for i in $(seq 1 $#); do [ "${!i}" = --steps ] && { j=$((i+1)); STEPS=${!j}; }; done
if ls -d $NH/checkpoints44/pi05_libero_microwave44_lora/$EXP/[0-9]* >/dev/null 2>&1; then RF=--resume; else RF=--overwrite; fi
export XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false HF_LEROBOT_HOME=$HOME/slocal1/lerobot PYTHONUNBUFFERED=1
# audit 2026-12-07: the HF datasets Arrow cache (~259 GB for microwave44_mix) must not go to adam's root disk (121 GB free).
export HF_DATASETS_CACHE=$HOME/slocal1/hf_datasets_cache; mkdir -p $HF_DATASETS_CACHE
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python $NH/main/train44.py --exp-name $EXP --fsdp 2 \
  --init-params $NH/init/main42_7699/params --ckpt-dir $NH/checkpoints44 $RF "$@" > $NH/logs/train44_$EXP.log 2>&1 & TR=$!
echo "pid=$TR resume_flag=$RF steps=$STEPS" > $NH/logs/train44_$EXP.pid
while kill -0 $TR 2>/dev/null; do
  if [ -s $NH/results/STOP_TRAIN44 ]; then echo "STOP flag: $(cat $NH/results/STOP_TRAIN44)" >> $NH/logs/train44_$EXP.log; kill $TR; fi
  sleep 30
done
CK=$NH/checkpoints44/pi05_libero_microwave44_lora/$EXP/$((STEPS-1))
for i in $(seq 1 60); do [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ] && break; sleep 10; done
if [ -f "$CK/_CHECKPOINT_METADATA" ] && [ -d "$CK/params" ]; then echo "DONE step=$((STEPS-1))" > $NH/logs/train44_$EXP.done; else echo "NOT DONE (no $CK/params)" >> $NH/logs/train44_$EXP.log; fi
