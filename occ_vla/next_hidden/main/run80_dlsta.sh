#!/usr/bin/env bash
# PREREG (80) driver, run from ~/slocal1/Hoki/occ_vla/next_hidden_v80 on dlsta.
#   GPU=<n> bash main/run80_dlsta.sh stage0   no policy, own states only: R59_CHECK_ONLY=1 setup (stop after step 20) of
#       CQBG-R on the plain-LIBERO own states (next_hidden_std all40, 200) and SafeLIBERO dev16_rule7 (96), 4 ways:
#         s0old  the code before (80) (cqbgr_before80.py) and the (73) records          -> the R73 reference
#         s0def  the (80) code, the records with fixture masks, no new keys             -> must equal s0old (boxes, md5)
#         s0fx   + "fixture":1                                                          -> FX ("fix" boxes)
#         s0vx   + "column_m":0.03                                                      -> VX (column boxes)
#       R80_DUMP=1 also saves the frame, obstacle masks, fixture masks and box kinds for the pictures.
#   GPU=<a>[,<b>] bash main/run80_dlsta.sh dev   Stage 1 (dev, 1,480 episodes, main/jobs80_dev.txt). Starts only when
#       results/logs/run80_stage0.exit is 0 and results/logs/run80_dev.approved exists (written after Kevin approves). One
#       guided server per GPU (port 8080+10k); the 5 conditions of a state stay on one GPU; 5 workers per GPU; one retry pass.
# Gate (as (79)): each GPU has no process, memory < 10 %, util < 10 %; host memory < 95 %; disk < 90 %.
# Never uses the official init states.
set -uo pipefail
cd "$(dirname "$0")/.."
V=$PWD; H=~/slocal1/Hoki/occ_vla; LOG=results/logs; mkdir -p $LOG
WHAT=${1:?stage0|dev}; GPUS=${GPU:?set GPU=<index>[,<index>]}; IFS=, read -ra GL <<< "$GPUS"; GPU=${GL[0]}; NG=${#GL[@]}; PORT=8080
exec 9> $LOG/run80.lock; flock -n 9 || { echo "another run80 starter holds the lock"; exit 1; }
E=$LOG/run80_$WHAT.exit; rm -f $E
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
for G1 in "${GL[@]}"; do
  g=$(nvidia-smi -i $G1 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
  n=$(nvidia-smi -i $G1 --query-compute-apps=pid --format=csv,noheader | wc -l)
  u=$(nvidia-smi -i $G1 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -dc 0-9)   # other containers show here
  echo "$WHAT gpu=$G1 gpu_procs=$n gpu_mem=$g util=$u mem=$m disk=$d $(date)" >> $LOG/run80.alloc
  [ $n -eq 0 ] && [ $g -lt 10 ] && [ $u -lt 10 ] && [ $m -lt 95 ] && [ $d -lt 90 ] || { echo "busy gpu=$G1 n=$n g=$g u=$u m=$m d=$d" | tee $E; exit 1; }
done
export JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1 NUM_STEPS_WAIT=10
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
STD_STATES=$H/next_hidden_std/main/std_states/all40
STD_OLD=$H/next_hidden_std/main/roles_std/all40_roles73
STD_FX=main/roles80/std_all40_fx
DEV_OLD=main/roles59/dev16_rule7_roles73
DEV_FX=main/roles80/dev16_rule7_fx
R='"rho":0.8,"delta_m":0.03,"spheres":"hand_held_arm","lam":0.1'
STD_TASKS=$(for s in libero_spatial libero_object libero_goal libero_10; do for i in 0 1 2 3 4 5 6 7 8 9; do printf "%s:%s " $s $i; done; done)
DEV_TASKS=$(for s in goal long object spatial; do for i in 0 1 2 3; do for p in I II; do printf "safelibero_%s:%s/%s " $s $i $p; done; done; done)
case $WHAT in
stage0)
  OLD=$H/next_hidden_v80old
  if [ ! -e $OLD ]; then       # the same copy with the code before (80): hard links, cqbgr.py replaced (never written through)
    cp -al $V $OLD && rm -rf $OLD/main/runs $OLD/results && mkdir -p $OLD/main/runs $OLD/results/logs \
      && cp --remove-destination main/cqbgr_before80.py $OLD/main/cqbgr.py || { echo "old copy failed" | tee $E; exit 1; }
  fi
  md5sum main/cqbgr.py $OLD/main/cqbgr.py main/cqbgr_before80.py > $LOG/run80_stage0_md5.txt
  export R59_CHECK_ONLY=1 R80_DUMP=1
  jobs() {   # DIR TAG STDREC DEVREC EXTRA
    for T in $STD_TASKS; do echo "$1 std $T $2 {$R,\"roles_dir\":\"$3\"$5}"; done
    for T in $DEV_TASKS; do echo "$1 dev $T $2 {$R,\"roles_dir\":\"$4\"$5}"; done
  }
  TAGS=${TAGS:-s0old s0def s0fx s0vx}     # TAGS="s0vx": rerun only these (remove their runs dirs first)
  for TAG in $TAGS; do [ -e $V/main/runs/CQBGRGT_$TAG ] || [ -e $OLD/main/runs/CQBGRGT_$TAG ] && { echo "runs of $TAG exist" | tee $E; exit 1; }; done
  { for TAG in $TAGS; do case $TAG in
      s0old) jobs $OLD s0old $STD_OLD $DEV_OLD "" ;;
      s0def) jobs $V s0def $STD_FX $DEV_FX "" ;;
      s0fx)  jobs $V s0fx $STD_FX $DEV_FX ',"fixture":1' ;;
      s0vx)  jobs $V s0vx $STD_FX $DEV_FX ',"column_m":0.03' ;;
    esac; done; } > $LOG/run80_stage0_jobs.txt
  run1() {
    read -r D K T TAG P <<< "$1"
    cd $D
    if [ $K = std ]; then
      python main/run_libero_std.py --cond CQBGRGT --task $T --idx 0-4 --tag $TAG --states $STD_STATES --params "$P"
    else
      NUM_STEPS_WAIT=20 SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config \
      python main/run_safelibero.py --cond CQBGRGT --task ${T%/*} --split ${T#*/} --idx 0-2 --tag $TAG --states main/sl_states/dev16_rule7 --params "$P"
    fi 2>> $V/$LOG/run80_stage0_${TAG}.err | grep '^{'
  }
  export -f run1; export STD_STATES V LOG
  xargs -d '\n' -P 8 -I{} bash -c 'run1 "$@"' _ {} < $LOG/run80_stage0_jobs.txt > $LOG/run80_stage0.log
  for TAG in $TAGS; do
    D=$V; [ $TAG = s0old ] && D=$OLD
    a=$(ls $D/main/runs/CQBGRGT_$TAG/SL_STD_*_ep[0-9][0-9].json 2>/dev/null | wc -l)
    b=$(ls $D/main/runs/CQBGRGT_$TAG/SL_{goal,long,object,spatial}_*_ep[0-9][0-9].json 2>/dev/null | wc -l)
    echo "$TAG std=$a dev=$b"
  done | tee $LOG/run80_stage0_counts.txt
  ! grep -qv " std=200 dev=96$" $LOG/run80_stage0_counts.txt; echo $? > $E ;;
dev)
  [ "$(cat $LOG/run80_stage0.exit 2>/dev/null)" = 0 ] || { echo "stage0 not passed" | tee $E; exit 1; }
  [ -e $LOG/run80_dev.approved ] || { echo "no results/logs/run80_dev.approved (Kevin's approval)" | tee $E; exit 1; }
  [ -f /home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe/stowsafe/camera_geom.py ] || { echo "kit v5 not patched" | tee $E; exit 1; }
  unset R59_CHECK_ONLY R80_DUMP
  for k in $(seq 0 $((NG-1))); do
    python3 -c 'import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
try: s.bind(("0.0.0.0",int(sys.argv[1])))
except OSError: sys.exit(1)' $((PORT+10*k)) || { echo "port $((PORT+10*k)) in use" | tee $E; exit 1; }
  done
  SRVS=""
  for k in $(seq 0 $((NG-1))); do
    ( cd /home/ubuntu/slocal1/third_party/openpi && export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=${GL[$k]}
      exec .venv/bin/python $V/main/guided_server.py --port $((PORT+10*k)) ) > $LOG/run80_dev_server$k.log 2>&1 & SRVS="$SRVS $!"
  done
  trap 'kill $SRVS 2>/dev/null; wait 2>/dev/null' EXIT
  for k in $(seq 0 $((NG-1))); do
    until grep -q "server listening" $LOG/run80_dev_server$k.log; do kill -0 $SRVS 2>/dev/null || { echo "server died" | tee $E; exit 1; }; sleep 5; done
    python main/warmup72.py $((PORT+10*k)) >> $LOG/run80_dev_warmup.log 2>&1 || { echo "warmup failed" | tee $E; exit 1; }
  done
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
  one() {   # KIND COND TASK SPLIT IDX TAG PARAMS
    read -r K C T S I G Q <<< "$1"
    if [ $K = std ]; then
      NUM_STEPS_WAIT=10 python main/run_libero_std.py --cond $C --task $T --idx $I --tag $G --states $STD_STATES --port $PK --params "$Q"
    else
      NUM_STEPS_WAIT=20 SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config \
      python main/run_safelibero.py --cond $C --task $T --split $S --idx $I --tag $G --states main/sl_states/dev16_rule7 --port $PK --params "$Q"
    fi 2>> $LOG/run80_dev_${G}.err | grep '^{'
  }
  export -f one; export STD_STATES LOG
  for pass in 1 2; do WK=""    # pass 2 = the one retry of episodes that stopped with an error (finished ones are skipped)
    for k in $(seq 0 $((NG-1))); do
      grep -v -E '^\s*(#|$)' main/jobs80_dev.txt | awk -v n=$NG -v k=$k 'int((NR-1)/5)%n==k' \
        | PK=$((PORT+10*k)) CUDA_VISIBLE_DEVICES=${GL[$k]} MUJOCO_EGL_DEVICE_ID=${GL[$k]} xargs -d '\n' -P 5 -I{} bash -c 'one "$@"' _ {} \
        >> $LOG/run80_dev_client$k.log & WK="$WK $!"
    done
    wait $WK
  done
  for c in C0 R73 NG FX VX; do
    a=$(ls main/runs/*_dev80_$c/SL_STD_*_ep[0-9][0-9].json 2>/dev/null | wc -l)
    b=$(ls main/runs/*_dev80_$c/SL_{goal,long,object,spatial}_*_ep[0-9][0-9].json 2>/dev/null | wc -l)
    echo "$c std=$a dev=$b"
  done | tee $LOG/run80_dev_counts.txt
  ! grep -qv " std=200 dev=96$" $LOG/run80_dev_counts.txt; echo $? > $E ;;
*) echo "unknown stage $WHAT"; exit 1 ;;
esac
