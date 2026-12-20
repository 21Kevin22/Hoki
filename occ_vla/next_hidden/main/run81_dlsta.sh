#!/usr/bin/env bash
# PREREG (81) driver, run from ~/slocal1/Hoki/occ_vla/next_hidden_v81 on dlsta.
#   GPU=<n> bash main/run81_dlsta.sh stage0   no policy, own states only: R59_CHECK_ONLY=1 setup (stop after step 20) of
#       CQBG-R on the plain-LIBERO own states (next_hidden_std all40, 200) and SafeLIBERO dev16_rule7 (96), 2 ways, with the
#       (81) role records (the (73) records + Qwen's "hazard", main/qwen81_hazard.py):
#         s0def  no new keys     -> must equal (80)'s s0old (the code before (80), the (73) records) on boxes and md5
#         s0hq   + "hazard":1    -> HQ (one "obs" box, the rest "fix")
#       R80_DUMP=1 also saves the frame, obstacle masks, the hazard mask and box kinds (for the gate and the pictures).
#   TAGS=s0hq7: PREREG (82), the same with the Qwen2.5-VL-7B records (main/roles82).
#   Stage 1 (dev) is added after Stage 0 passes.
# Gate (as (80)): the GPU has no process, memory < 10 %, util < 10 %; host memory < 95 %; disk < 90 %.
# Never uses the official init states.
set -uo pipefail
cd "$(dirname "$0")/.."
V=$PWD; H=~/slocal1/Hoki/occ_vla; LOG=results/logs; mkdir -p $LOG
WHAT=${1:?stage0}; GPU=${GPU:?set GPU=<index>}
exec 9> $LOG/run81.lock; flock -n 9 || { echo "another run81 starter holds the lock"; exit 1; }
E=$LOG/run81_$WHAT.exit; rm -f $E
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
g=$(nvidia-smi -i $GPU --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
n=$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | wc -l)
u=$(nvidia-smi -i $GPU --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -dc 0-9)
echo "$WHAT gpu=$GPU gpu_procs=$n gpu_mem=$g util=$u mem=$m disk=$d $(date)" >> $LOG/run81.alloc
[ $n -eq 0 ] && [ $g -lt 10 ] && [ $u -lt 10 ] && [ $m -lt 95 ] && [ $d -lt 90 ] || { echo "busy gpu=$GPU n=$n g=$g u=$u m=$m d=$d" | tee $E; exit 1; }
export JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1 NUM_STEPS_WAIT=10
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
STD_STATES=$H/next_hidden_std/main/std_states/all40
STD_HQ=main/roles81/std_all40_hq
DEV_HQ=main/roles81/dev16_rule7_hq
R='"rho":0.8,"delta_m":0.03,"spheres":"hand_held_arm","lam":0.1'
STD_TASKS=$(for s in libero_spatial libero_object libero_goal libero_10; do for i in 0 1 2 3 4 5 6 7 8 9; do printf "%s:%s " $s $i; done; done)
DEV_TASKS=$(for s in goal long object spatial; do for i in 0 1 2 3; do for p in I II; do printf "safelibero_%s:%s/%s " $s $i $p; done; done; done)
case $WHAT in
stage0)
  md5sum main/cqbgr.py main/roles59_io.py main/run_closed_loop.py main/qwen81_hazard.py > $LOG/run81_stage0_md5.txt
  export R59_CHECK_ONLY=1 R80_DUMP=1
  jobs() {   # TAG EXTRA
    for T in $STD_TASKS; do echo "std $T $1 {$R,\"roles_dir\":\"$STD_HQ\"$2}"; done
    for T in $DEV_TASKS; do echo "dev $T $1 {$R,\"roles_dir\":\"$DEV_HQ\"$2}"; done
  }
  TAGS=${TAGS:-s0def s0hq}
  for TAG in $TAGS; do [ -e $V/main/runs/CQBGRGT_$TAG ] && { echo "runs of $TAG exist" | tee $E; exit 1; }; done
  { for TAG in $TAGS; do case $TAG in
      s0def) jobs s0def "" ;;
      s0hq)  jobs s0hq ',"hazard":1' ;;
      s0hq7) STD_HQ=main/roles82/std_all40_hq7 DEV_HQ=main/roles82/dev16_rule7_hq7 jobs s0hq7 ',"hazard":1' ;;   # PREREG (82): 7B names
    esac; done; } > $LOG/run81_stage0_jobs.txt
  run1() {
    read -r K T TAG P <<< "$1"
    if [ $K = std ]; then
      python main/run_libero_std.py --cond CQBGRGT --task $T --idx 0-4 --tag $TAG --states $STD_STATES --params "$P"
    else
      NUM_STEPS_WAIT=20 SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config \
      python main/run_safelibero.py --cond CQBGRGT --task ${T%/*} --split ${T#*/} --idx 0-2 --tag $TAG --states main/sl_states/dev16_rule7 --params "$P"
    fi 2>> $V/$LOG/run81_stage0_${TAG}.err | grep '^{'
  }
  export -f run1; export STD_STATES V LOG
  xargs -d '\n' -P 8 -I{} bash -c 'run1 "$@"' _ {} < $LOG/run81_stage0_jobs.txt > $LOG/run81_stage0.log
  for TAG in $TAGS; do
    a=$(ls $V/main/runs/CQBGRGT_$TAG/SL_STD_*_ep[0-9][0-9].json 2>/dev/null | wc -l)
    b=$(ls $V/main/runs/CQBGRGT_$TAG/SL_{goal,long,object,spatial}_*_ep[0-9][0-9].json 2>/dev/null | wc -l)
    echo "$TAG std=$a dev=$b"
  done | tee $LOG/run81_stage0_counts.txt
  ! grep -qv " std=200 dev=96$" $LOG/run81_stage0_counts.txt; echo $? > $E ;;
*) echo "unknown stage $WHAT"; exit 1 ;;
esac
