#!/usr/bin/env bash
# PREREG (16): 4 CPU-only shards (host-memory friendly; no GPU).
cd "$(dirname "$0")/.."
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH
for k in 0 1 2 3; do SHARD=$k/4 setsid nohup python main/map2sim16.py > results/logs/map2sim16_$k.log 2>&1 & done
