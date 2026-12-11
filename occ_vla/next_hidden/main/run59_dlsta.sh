#!/usr/bin/env bash
# PREREG (59) on dlsta, GPU 0 only. Runs in the separate copy next_hidden_v59 (prereg: commit first, copy, never edit while
# running, clean up after). Not started by itself: Kevin decides the order / timing.
#   bash run59_dlsta.sh render dev|confirm   step-20 renders (default + --seg pass) -> main/step20_59/<set>/, then check 2 (renders)
#   bash run59_dlsta.sh check2               R59_CHECK_ONLY=1 CQBGR runs (stop at step 20, no policy server) on 96 dev + 100
#                                            confirm states, then check 2 (run values == saved values, box counts, off)
#   bash run59_dlsta.sh gate                 §5 10 % gate on confirm16b (needs main/roles59/confirm16b)
#   bash run59_dlsta.sh c0log | d3           D2 C0LOG / D3 runs (guided server, 5 workers; d3 needs main/jobs59_d3.txt)
# Every mode: one starter at a time (flock), GPU 0 memory < 95 %, host memory < 95 %, disk < 95 %; modes that use the GPU need
# no other process on GPU 0; server modes need port 8059 free; c0log / d3 / check2 need the (59) patch in the stowsafe kit v5
# (camera_geom.py) -- apply it only after chain58 has finished (chain58 imports kit v5).
# Note: run_jobs_parallel_gpu.sh starts the guided server from the MAIN copy's main/guided_server.py (absolute path), as (58).
set -uo pipefail
V=~/slocal1/Hoki/occ_vla/next_hidden_v59
[ -d $V/main ] || { echo "no $V (commit, then copy the next_hidden folder to it)"; exit 1; }
cd $V; LOG=results/logs; mkdir -p $LOG
exec 9> $LOG/run59.lock; flock -n 9 || { echo "another run59 starter holds $LOG/run59.lock"; exit 1; }
WHAT=${1:?render|check2|gate|c0log|d3}; SET=${2:-dev}
g=$(nvidia-smi -i 0 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
echo "$WHAT $SET gpu_procs=$n gpu=$g mem=$m disk=$d $(date)" >> $LOG/run59.alloc
[ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] || { echo "resources over 95%" | tee $LOG/run59_$WHAT.exit; exit 1; }
need_gpu() { [ $n -eq 0 ] || { echo "GPU 0 busy (n=$n)" | tee $LOG/run59_$WHAT.exit; exit 1; }; }
need_kit() { [ -f /home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe/stowsafe/camera_geom.py ] || { echo "kit v5 not patched" | tee $LOG/run59_$WHAT.exit; exit 1; }; }
export SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 NUM_STEPS_WAIT=20
case $WHAT in
render)
  need_gpu
  D=$([ $SET = dev ] && echo dev16_rule7 || echo confirm16b); export ST=main/sl_states/$D OUT=main/step20_59/$D SET
  source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
  one() { read -r TASK SPLIT IDX <<< "$1"
          for S in "" "--seg"; do python main/render59_step20.py --task $TASK --split $SPLIT --idx $IDX --states $ST --out $OUT $S \
              2>> results/logs/render59_${SET}.err | grep '^{'; done; }
  export -f one
  grep -v -E '^\s*(#|$)' main/jobs59_render_$SET.txt | xargs -d '\n' -P 4 -I{} bash -c 'one "$@"' _ {} | tee $LOG/render59_$SET.log
  python main/check59.py md5 --step20 $OUT > $LOG/render59_${SET}_md5.json; echo $? > $LOG/run59_render_$SET.exit ;;
check2)
  need_gpu; need_kit
  source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
  export R59_CHECK_ONLY=1
  one() { read -r COND TASK SPLIT IDX TAG PARAMS <<< "$1"
          ST=main/sl_states/$([ $TAG = check59_dev ] && echo dev16_rule7 || echo confirm16b)
          SL_STATES=$ST python main/run_safelibero.py --cond $COND --task $TASK --split $SPLIT --idx $IDX --tag $TAG --params "$PARAMS" \
              2>> results/logs/check59.err | grep '^{'; }
  export -f one
  grep -v -E '^\s*(#|$)' main/jobs59_check2.txt | xargs -d '\n' -P 4 -I{} bash -c 'one "$@"' _ {} | tee $LOG/check59.log
  r=0
  for D in dev16_rule7 confirm16b; do python main/check59.py md5 --step20 main/step20_59/$D --runs main/runs > $LOG/check59_$D.json || r=1; done
  echo $r > $LOG/run59_check2.exit ;;
gate)
  source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1; need_kit
  python main/check59.py gate --step20 main/step20_59/confirm16b --roles main/roles59/confirm16b > $LOG/gate59.json; echo $? > $LOG/run59_gate.exit ;;
c0log|d3)
  need_gpu; need_kit
  ss -ltn | grep -q ':8059 ' && { echo "port 8059 in use" | tee $LOG/run59_$WHAT.exit; exit 1; }
  J=main/jobs59_$WHAT.txt; [ -f $J ] || { echo "no $J" | tee $LOG/run59_$WHAT.exit; exit 1; }
  export SCRIPT=main/run_safelibero.py SERVER=guided GPU=0 PORT=8059
  SL_STATES=main/sl_states/dev16_rule7 bash main/run_jobs_parallel_gpu.sh $J run59_$WHAT 5
  echo $? > $LOG/run59_$WHAT.exit ;;
esac
