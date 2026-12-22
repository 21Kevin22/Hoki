#!/usr/bin/env bash
# PREREG (85) suppl. 4 §3.2 (H2) on dlsta (copy next_hidden_v81): SafeLIBERO main85 320 states, C0LOG and R73, with plan (1)
# logged at the first frame (PLAN1_PORT, main/plan1_log85.py). One launcher = one GPU: OUR guided server (as (73)/(79)) +
# OUR detector M + N sim workers over main/jobs85h2.txt. Several launchers (other GPUs) may share the job list: run_safelibero.py
# skips finished episodes and locks running ones. Own states only.
#   GPU=<g> K=<0..4> N=<workers> bash main/run85h2_dlsta.sh       ports 8300+10K (policy), 6100+K (detector)
set -uo pipefail
V=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v81; cd $V; LOG=$V/results/logs; mkdir -p $LOG
GPU=${GPU:?GPU}; K=${K:?K}; N=${N:-4}; PORT=$((8300+10*K)); DPORT=$((6100+K)); TAG=h2_$K; E=$LOG/run85$TAG.exit; rm -f $E
fm=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
echo "$TAG gpu=$GPU free=$fm disk=$d $(date)" >> $LOG/run85h2.alloc
[ $fm -ge 16000 ] && [ $d -lt 90 ] || { echo "busy free=$fm d=$d" > $E; exit 1; }
for p in $PORT $DPORT; do (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null && { echo "port $p in use" > $E; exit 1; }; done
[ -f /home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe/stowsafe/camera_geom.py ] || { echo "kit v5 not patched" > $E; exit 1; }
( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
  exec .venv/bin/python $V/main/guided_server.py --port $PORT ) > $LOG/run85${TAG}_server.log 2>&1 & SRV=$!
( CUDA_VISIBLE_DEVICES=$GPU exec /home/ubuntu/slocal1/third_party/.venv_yolo/bin/python main/det85_server.py \
    --weights main/yolo85/M/weights/best.pt --port $DPORT --tmp $LOG/run85${TAG}_det_tmp ) > $LOG/run85${TAG}_det.log 2>&1 & DET=$!
trap 'kill $SRV $DET 2>/dev/null; wait 2>/dev/null; rm -rf $LOG/run85${TAG}_det_tmp' EXIT
until grep -q "server listening" $LOG/run85${TAG}_server.log && grep -q "det85 ready" $LOG/run85${TAG}_det.log; do
  kill -0 $SRV 2>/dev/null && kill -0 $DET 2>/dev/null || { echo "server died" > $E; exit 1; }; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1
python main/warmup72.py $PORT >> $LOG/run85${TAG}_warmup.log 2>&1 || { echo "warmup failed" > $E; exit 1; }
export SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU NUM_STEPS_WAIT=20 SL_STATES=main/sl_states/main85
export PLAN1_PORT=$DPORT PLAN1_ROLES=results/k85/roles/M/fresh PORT TAG LOG
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
one() { read -r COND TASK SPLIT IDX T PARAMS <<< "$1"
        python main/run_safelibero.py --cond $COND --task $TASK --split $SPLIT --idx $IDX --tag $T --port $PORT --params "$PARAMS" \
          2>> $LOG/run85${TAG}_${COND}_${TASK#safelibero_}_$SPLIT.err | grep '^{'; }
export -f one
grep -v -E '^\s*(#|$)' main/jobs85h2.txt | xargs -d '\n' -P $N -I{} bash -c 'one "$@"' _ {} >> $LOG/run85${TAG}_client.log
echo 0 > $E
