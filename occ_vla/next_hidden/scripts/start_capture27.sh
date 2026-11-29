#!/usr/bin/env bash
# PREREG (27): 8 CPU-only shards on Hinton (no GPU).
cd "$(dirname "$0")/.."
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
for k in 0 1 2 3 4 5 6 7; do SHARD=$k/8 setsid nohup python main/capture27.py > results/logs/capture27_$k.log 2>&1 & done
