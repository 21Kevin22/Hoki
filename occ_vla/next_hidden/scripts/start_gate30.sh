#!/usr/bin/env bash
# Runs ON dlsta (PREREG (30) gate 0): guided server with attention capture on GPU $1, three gate30.py clients (T1, T2, T5).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
G=${1:-0}; P=$((8100+G)); L=results/logs
exec 9> $L/gpu$G.lock; flock -n 9 || { echo "GPU $G already has a runner"; exit 1; }
( cd /home/ubuntu/slocal1/third_party/openpi && CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false OCC_ATTN=1 \
  exec .venv/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/guided_server.py --port $P ) > $L/gate30_server.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until grep -q "server listening" $L/gate30_server.log; do kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_EGL_DEVICE_ID=$G CUDA_VISIBLE_DEVICES=$G PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH OMP_NUM_THREADS=6
pids=()
for t in T1 T2 T5; do python main/gate30.py --task $t --idx 0-9 --port $P > $L/gate30_$t.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
echo GATE30_DONE > $L/gate30.done
