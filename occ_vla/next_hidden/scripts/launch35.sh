#!/usr/bin/env bash
# (35) launcher on Hinton: hard gate first (scripts/preflight35.py), then start train35_run.sh on the host.
# Usage: launch35.sh <host> <exp> <gpus> <batch> <steps> <save_interval> [--smoke]
set -eo pipefail
HOST=$1; EXP=$2; GPUS=$3; BATCH=$4; STEPS=$5; SAVE=$6; SMOKE=$7
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
python scripts/preflight35.py --repo ${REPO:-occvla/libero_microwave35} --host $HOST --gpus $GPUS --batch $BATCH --steps $STEPS $SMOKE | tee results/logs/preflight35_$EXP.log
rsync -a main/train35.py scripts/monitor_train.sh scripts/train35_run.sh $HOST:/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/staging35/
ssh $HOST "export ALLOC=${ALLOC:-platform} MEMFRAC=${MEMFRAC:-0.92} REPO=${REPO:-occvla/libero_microwave35} WARMUP=${WARMUP:-}; cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden && cp staging35/train35.py main/ && cp staging35/monitor_train.sh staging35/train35_run.sh scripts/ && ALLOC=${ALLOC:-platform} MEMFRAC=${MEMFRAC:-0.92} REPO=${REPO:-occvla/libero_microwave35} WARMUP=${WARMUP:-} setsid nohup bash scripts/train35_run.sh $EXP $GPUS $BATCH $STEPS $SAVE > results/logs/train35_run_$EXP.log 2>&1 < /dev/null & echo launched $EXP on $HOST gpus=$GPUS"
