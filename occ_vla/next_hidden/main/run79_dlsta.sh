#!/usr/bin/env bash
# PREREG (79) on dlsta (copy next_hidden_v79): requirement 2 -- plain LIBERO, official init states, C0 vs CQBG-R (R73).
#   GPU=<n> bash main/run79_dlsta.sh render   default + --seg renders after the openpi wait (10) of all 2,000 states (no policy)
#   GPU=<n> bash main/run79_dlsta.sh roles    (73) detector (copy next_hidden_v73, .venv_yolo) -> CQBG-R records; stops if the
#                                             phrase table differs from (73) on a shared instruction or a record is missing
#   GPU=<n> bash main/run79_dlsta.sh check    R59_CHECK_ONLY=1 CQBG-R on all 2,000 (stop after the setup) + md5 check against
#                                             the renders, comparing ONLY this check's runs (the (76) lesson)
#   GPU=<n> bash main/run79_dlsta.sh smoke    2 conditions x 2 episodes on OWN states (trial records), 2 workers
#   GPU=<n> bash main/run79_dlsta.sh run      main/jobs79.txt (400 lines, 4,000 episodes), 5 workers, then one retry pass
# GPU has no default (decided at launch, written to results/logs/run79.alloc). GPU may be a list "3,4": every listed GPU must
# pass the gate; render/roles/check/smoke use the first; run starts one server per GPU (port 8079+10k) and gives job line i
# pair i (lines 2i-1, 2i: C0 and CQBG-R of the same block) to GPU i mod (number of GPUs), 5 workers per GPU.
# Self-test only: TEST_STATES=<dir of make_std_states.py states> TEST_TASKS="suite:i ..." TEST_HI=<n> TEST_TAG=<name> switch
# every stage to OWN states and separate output dirs; the official states are then never read.
set -uo pipefail
V=~/slocal1/Hoki/occ_vla/next_hidden_v79; V73=~/slocal1/Hoki/occ_vla/next_hidden_v73; cd $V; LOG=results/logs; mkdir -p $LOG
WHAT=${1:?render|roles|check|smoke|run}; GPUS=${GPU:?set GPU=<index>[,<index>...]}; PORT=8079
IFS=, read -ra GL <<< "$GPUS"; GPU=${GL[0]}; NG=${#GL[@]}
TT=${TEST_TAG:-}; exec 9> $LOG/run79${TT}.lock; flock -n 9 || { echo "another run79 starter holds the lock"; exit 1; }
if [ -n "${TEST_STATES:-}" ]; then
  SRC="--states $TEST_STATES"; TASKS=$TEST_TASKS; HI=$TEST_HI; X=_test$TT
else
  SRC="--official"; HI=49; X=""
  TASKS=$(for s in libero_spatial libero_object libero_goal libero_10; do for i in 0 1 2 3 4 5 6 7 8 9; do printf "%s:%s " $s $i; done; done)
fi
NWANT=$(( $(printf '%s\n' $TASKS | wc -l) * (HI + 1) ))
F=main/std_frames/official$X; RO=$V/main/roles_std/official_det$X; RD=main/roles_std/official_roles73$X; CK=main/runs/CQBGRGT_check79$X
E=$LOG/run79${X}_$WHAT.exit
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
for G1 in "${GL[@]}"; do
  g=$(nvidia-smi -i $G1 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
  n=$(nvidia-smi -i $G1 --query-compute-apps=pid --format=csv,noheader | wc -l)
  u=$(nvidia-smi -i $G1 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -dc 0-9)   # other containers' jobs show here, not in n
  echo "$WHAT$X gpu=$G1 gpu_procs=$n gpu_mem=$g util=$u mem=$m disk=$d $(date)" >> $LOG/run79.alloc
  [ $n -eq 0 ] && [ $g -lt 10 ] && [ $u -lt 10 ] && [ $m -lt 95 ] && [ $d -lt 90 ] || { echo "busy gpu=$G1 n=$n g=$g u=$u m=$m d=$d" | tee $E; exit 1; }
done
export JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1 NUM_STEPS_WAIT=10
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
P='{"rho":0.8,"delta_m":0.03,"spheres":"hand_held_arm","lam":0.1,"roles_dir":"'$RD'"}'   # = main/jobs79.txt / jobs76.txt (R73)
export SRC HI F LOG X P
case $WHAT in
render)
  [ -e $F ] && { echo "$F exists" | tee $E; exit 1; }
  for T in $TASKS; do for S in "" "--seg"; do echo "$T $S"; done; done | xargs -P 4 -I{} bash -c 'set -- {}; python main/render_std.py --task $1 --idx 0-$HI $SRC --out $F $2 2>> $LOG/render79$X.err | grep "^{"' > $LOG/render79$X.log
  r=$(ls $F/SL_STD_*_ep[0-9][0-9].npz | wc -l); s=$(ls $F/SL_STD_*_seg.npz | wc -l)
  echo "npz=$r seg=$s want=$NWANT"; [ $r -eq $NWANT ] && [ $s -eq $NWANT ]; echo $? > $E ;;
roles)
  [ -e $RD ] && { echo "$RD exists" | tee $E; exit 1; }
  Y=/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python
  ( cd $V73 && [ ! -e $RO ] && mkdir -p $RO/no_auto && cp -p main/roles73/class_labels.json $RO/ \
    && $Y main/roles71.py map --frames $V/$F --data main/yolo73/data/data73.json --out $RO > $V/$LOG/roles79${X}_map.log \
    && $Y -c 'import json,sys
a,b=(json.load(open(p)) for p in sys.argv[1:])
same=all(a[k]==b[k] for k in ("classes","conf","syn")) and all(a["map"][i]==b["map"][i] for i in set(a["map"])&set(b["map"]))
print("phrase table vs (73): shared instructions", len(set(a["map"])&set(b["map"])), "same", same); sys.exit(0 if same else 1)' \
          main/roles73/phrase2class.json $RO/phrase2class.json \
    && $Y main/roles71.py infer --frames $V/$F --weights main/yolo73/train/weights/best.pt --out $RO > $V/$LOG/roles79${X}_infer.log \
    && $Y main/roles71.py roles --frames $V/$F --out $RO --auto $RO/no_auto > $V/$LOG/roles79${X}_roles.log ) \
  || { echo "roles stage failed (phrase table differs from (73) or a stage crashed)" | tee $E; exit 1; }
  python main/build_roles_std.py $RO/rec $RD $F > $LOG/roles79${X}_build.log; echo $? > $E; cat $LOG/roles79${X}_build.log ;;
check)
  [ -e $CK ] && { echo "$CK exists" | tee $E; exit 1; }
  export R59_CHECK_ONLY=1
  printf '%s\n' $TASKS | xargs -P 4 -I{} bash -c 'python main/run_libero_std.py --cond CQBGRGT --task {} --idx 0-$HI --tag check79$X $SRC --params "$P" 2>> $LOG/check79$X.err | grep "^{"' > $LOG/check79$X.log
  T=$(mktemp -d -p results); ln -s $V/$CK $T/
  python main/check59.py md5 --step20 $F --runs $T > $LOG/check79${X}_md5.json; r=$?; rm -rf $T
  k=$(ls $CK/SL_STD_*.json | wc -l)
  echo "md5=$r n=$k want=$NWANT" | tee $E ;;
smoke)
  # own states and records of the trial (next_hidden_std); never the official states
  TR=~/slocal1/Hoki/occ_vla/next_hidden_std/main; SP='{"rho":0.8,"delta_m":0.03,"spheres":"hand_held_arm","lam":0.1,"roles_dir":"'$TR'/roles_std/trial_roles73"}'
  ( cd /home/ubuntu/slocal1/third_party/openpi && export XLA_PYTHON_CLIENT_PREALLOCATE=false
    exec .venv/bin/python $V/main/guided_server.py --port $PORT ) > $LOG/run79${X}_smoke_server.log 2>&1 & SRV=$!
  trap 'kill $SRV 2>/dev/null; wait 2>/dev/null' EXIT
  until grep -q "server listening" $LOG/run79${X}_smoke_server.log; do kill -0 $SRV 2>/dev/null || { echo "server died" | tee $E; exit 1; }; sleep 5; done
  python main/warmup72.py $PORT >> $LOG/run79${X}_smoke_warmup.log 2>&1 || { echo "warmup failed" | tee $E; exit 1; }
  printf '%s\n' "C0 {}" "CQBGRGT $SP" | xargs -d '\n' -P 2 -I{} bash -c 'read -r C Q <<< "$1"; python main/run_libero_std.py --cond $C --task libero_object:0 --idx 0-1 --tag smoke79$X --states '$TR'/std_states/trial --port '$PORT' --params "$Q" 2>> '$LOG'/smoke79$X.err | grep "^{"' _ {} | tee $LOG/smoke79$X.log
  k=$(ls main/runs/C0_smoke79$X/*.json main/runs/CQBGRGT_smoke79$X/*.json 2>/dev/null | wc -l); echo "episodes=$k want=4"; [ $k -eq 4 ]; echo $? > $E ;;
run)
  if [ -z "$X" ]; then
    # PREREG (79) 補足 1 (Kevin 2026-12-19): the check also passes when its only mismatches are default-vs---seg renders
    # ("seg render differs": the stove coil of libero_10 task 8 is not drawn lit with --seg; the run-vs-render comparison
    # matched on all 2,000), and only with results/logs/run79_check.accepted present.
    c=$(cat $LOG/run79_check.exit 2>/dev/null)
    [ "$c" = "md5=0 n=2000 want=2000" ] || { [ "$c" = "md5=1 n=2000 want=2000" ] && [ -e $LOG/run79_check.accepted ] && python3 -c '
import json,sys; d=json.load(open(sys.argv[1]))
sys.exit(0 if d["n_states"]==2000 and d["n_run_views"]==2000 and d["bad"] and all(r=="seg render differs" and k.startswith("SL_STD_10_8_ep") for k,r in d["bad"]) else 1)' \
      <(sed -n '/^{/,$p' $LOG/check79_md5.json); } || { echo "check not passed" | tee $E; exit 1; }
    JOBS=main/jobs79.txt
  else
    JOBS=$LOG/jobs79$X.txt
    for T in $TASKS; do echo "C0 $T 0-$HI run79$X {}"; echo "CQBGRGT $T 0-$HI run79$X $P"; done > $JOBS
  fi
  SRVS=""
  for k in $(seq 0 $((NG-1))); do
    ( cd /home/ubuntu/slocal1/third_party/openpi && export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=${GL[$k]}
      exec .venv/bin/python $V/main/guided_server.py --port $((PORT+10*k)) ) > $LOG/run79${X}_server$k.log 2>&1 & SRVS="$SRVS $!"
  done
  trap 'kill $SRVS 2>/dev/null; wait 2>/dev/null' EXIT
  for k in $(seq 0 $((NG-1))); do
    until grep -q "server listening" $LOG/run79${X}_server$k.log; do kill -0 $SRVS 2>/dev/null || { echo "server died" | tee $E; exit 1; }; sleep 5; done
    python main/warmup72.py $((PORT+10*k)) >> $LOG/run79${X}_warmup.log 2>&1 || { echo "warmup failed" | tee $E; exit 1; }
  done
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
  for pass in 1 2; do WK=""    # pass 2 = the one retry of episodes that stopped with an error (finished episodes are skipped)
    for k in $(seq 0 $((NG-1))); do
      Gk=${GL[$k]}; Pk=$((PORT+10*k))
      grep -v -E '^\s*(#|$)' $JOBS | awk -v n=$NG -v k=$k 'int((NR-1)/2)%n==k' \
        | CUDA_VISIBLE_DEVICES=$Gk MUJOCO_EGL_DEVICE_ID=$Gk xargs -d '\n' -P 5 -I{} bash -c 'read -r C T I G Q <<< "$1"; python main/run_libero_std.py --cond $C --task $T --idx $I --tag $G $SRC --port '$Pk' --params "$Q" 2>> '$LOG'/run79${X}_${C}.err | grep "^{"' _ {} >> $LOG/run79${X}_client$k.log & WK="$WK $!"
    done
    wait $WK
  done
  a=$(ls main/runs/C0_run79$X/*.json 2>/dev/null | wc -l); b=$(ls main/runs/CQBGRGT_run79$X/*.json 2>/dev/null | wc -l)
  echo "C0=$a CQBGRGT=$b want=$NWANT each" | tee $E ;;
esac
