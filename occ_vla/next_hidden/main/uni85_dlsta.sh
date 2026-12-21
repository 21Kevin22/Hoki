#!/usr/bin/env bash
# PREREG (85) stage 1 on dlsta (copy next_hidden_v81): start OUR servers, run main/uni85.py jobs, stop our servers on exit.
#   TAG=<tag> QGPU=<g> OGPU=<g> TGPU=<g> CKPT=<abs ckpt dir> bash main/uni85_dlsta.sh <out> <npz> <COND:idx> [<COND:idx> ...]
# Servers (ours only): Qwen 3B (qwen77_server, .venv_qwen37) port 6178 + detector M (det85_server, .venv_yolo) port 6085, both on QGPU;
# frozen pi0.5 (serve_policy pi05_libero) port 8181 on OGPU; take policy (serve57e2e, CKPT) port 8183 on TGPU.
# GUIDED=1 (needed for UNIS): the two policy servers are the guided ones (main/guided_server.py for the frozen pi0.5,
#   main/guided_server_b.py for CKPT); with GUIDED=0 (default) they are the stock ones as above.
# Each GPU used must have >= 10 GiB free and the ports must be free. Sim jobs: EGL on QGPU. Exit file results/logs/uni85_$TAG.exit
set -uo pipefail
OUT=${1:?out}; NPZ=${2:?npz}; shift 2
D=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v81; cd $D; LOG=$D/results/logs; TAG=${TAG:?TAG}; E=$LOG/uni85_$TAG.exit
rm -f $E
free_mib() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits; }
for g in $QGPU $OGPU $TGPU; do [ "$(free_mib $g)" -ge 10240 ] || { echo "gpu $g busy: $(free_mib $g)" > $E; exit 1; }; done
for p in 6178 6085 8181 8183; do (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null && { echo "port $p in use" > $E; exit 1; }; done
pids_srv=()
( CUDA_VISIBLE_DEVICES=$QGPU exec /home/ubuntu/slocal1/third_party/.venv_qwen37/bin/python main/qwen77_server.py --port 6178 ) \
    > $LOG/uni85_${TAG}_qwen.log 2>&1 & pids_srv+=($!)
( CUDA_VISIBLE_DEVICES=$QGPU exec /home/ubuntu/slocal1/third_party/.venv_yolo/bin/python main/det85_server.py \
    --weights main/yolo85/M/weights/best.pt --port 6085 --tmp $LOG/uni85_${TAG}_det_tmp ) > $LOG/uni85_${TAG}_det.log 2>&1 & pids_srv+=($!)
if [ "${GUIDED:-0}" = 1 ]; then SO="$D/main/guided_server.py --port 8181"; ST="$D/main/guided_server_b.py --ckpt ${CKPT:?CKPT} --port 8183"
else SO="scripts/serve_policy.py --env LIBERO --port 8181"; ST="$D/main/serve57e2e.py --ckpt ${CKPT:?CKPT} --port 8183"; fi
( cd /home/ubuntu/slocal1/third_party/openpi && CUDA_VISIBLE_DEVICES=$OGPU XLA_PYTHON_CLIENT_PREALLOCATE=false \
    exec .venv/bin/python $SO ) > $LOG/uni85_${TAG}_open.log 2>&1 & pids_srv+=($!)
( cd /home/ubuntu/slocal1/third_party/openpi && CUDA_VISIBLE_DEVICES=$TGPU XLA_PYTHON_CLIENT_PREALLOCATE=false \
    exec .venv/bin/python $ST ) > $LOG/uni85_${TAG}_take.log 2>&1 & pids_srv+=($!)
trap 'kill ${pids_srv[@]} 2>/dev/null; wait 2>/dev/null' EXIT
ready() { grep -q "qwen77 ready" $LOG/uni85_${TAG}_qwen.log && grep -q "det85 ready" $LOG/uni85_${TAG}_det.log &&
          grep -q -E "server listening|Creating server|guided server on" $LOG/uni85_${TAG}_open.log && grep -q -E "server listening|Creating server" $LOG/uni85_${TAG}_take.log; }
until ready; do
  for p in ${pids_srv[@]}; do kill -0 $p 2>/dev/null || { echo "server died" > $E; exit 1; }; done; sleep 5; done
export PORT_OPEN=8181 PORT_TAKE=8183 QWEN_PORT=6178 DET_PORT=6085
sim() {   # as sim76_adam.sh, on dlsta
  local L=$1; shift
  ( source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
    export CUDA_VISIBLE_DEVICES=$QGPU MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$QGPU \
           PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} OMP_NUM_THREADS=4
    "$@" > $LOG/$L.log 2>&1; echo $? > $LOG/$L.exit )
}
jobs_=()
for J in "$@"; do
  C=${J%%:*}; I=${J#*:}
  sim uni85_${TAG}_${C}_$I python main/uni85.py --cond $C --idx $I --npz $NPZ --out $OUT ${EXTRA:-} & jobs_+=($!)
done
rc=0; for p in ${jobs_[@]}; do wait $p || rc=1; done
for J in "$@"; do C=${J%%:*}; I=${J#*:}; x=$(cat $LOG/uni85_${TAG}_${C}_$I.exit 2>/dev/null || echo missing); [ "$x" = 0 ] || rc=1; done
echo $rc > $E
