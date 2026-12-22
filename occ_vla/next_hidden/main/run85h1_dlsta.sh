#!/usr/bin/env bash
# PREREG (85) suppl. 4 §3.1 (H1, H4) on dlsta (copy next_hidden_v81): the ONE official run. Plain LIBERO, the benchmark's own
# init states (40 tasks x 50 = 2,000), condition C0 only ((79) code path: main/run_libero_std.py --official, guided server,
# wait 10, openpi max steps), with plan (1) logged in the same run on the first frame after the wait (PLAN1_PORT,
# main/plan1_log85.py, detector M, suppl. 1 rule). (1) only renders and asks the detector; it does not change C0's actions
# (suppl. 6 replay check, 220/220 requests equal).
#   GPU=1,2,3,4 bash main/run85h1_dlsta.sh       per GPU k: policy port 8400+10k, detector port 6200+k, 5 workers
# Task i goes to GPU i mod n. One retry pass for episodes that stopped with an error (finished episodes are skipped).
set -uo pipefail
V=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_v81; cd $V; LOG=$V/results/logs; mkdir -p $LOG; E=$LOG/run85h1.exit
exec 9> $LOG/run85h1.lock; flock -n 9 || { echo "another run85h1 holds the lock"; exit 1; }
IFS=, read -ra GL <<< "${GPU:?GPU=<i>[,<j>...]}"; NG=${#GL[@]}; TAG=main85h1; OUT=main/runs/C0_$TAG
[ -e $OUT ] && { echo "$OUT exists" > $E; exit 1; }
rm -f $E
d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9); m=$(free | awk '/Mem/{print int(100*$3/$2)}')
for g in "${GL[@]}"; do
  n=$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l)
  u=$(nvidia-smi -i $g --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -dc 0-9)
  f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)
  echo "h1 gpu=$g procs=$n util=$u free=$f mem=$m disk=$d $(date)" >> $LOG/run85h1.alloc
  [ $n -eq 0 ] && [ $u -lt 10 ] && [ $f -ge 20000 ] && [ $m -lt 95 ] && [ $d -lt 90 ] || { echo "busy gpu=$g n=$n u=$u f=$f" > $E; exit 1; }
done
for k in $(seq 0 $((NG-1))); do for p in $((8400+10*k)) $((6200+k)); do
  (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null && { echo "port $p in use" > $E; exit 1; }; done; done
PIDS=""
for k in $(seq 0 $((NG-1))); do g=${GL[$k]}
  ( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_PREALLOCATE=false
    exec .venv/bin/python $V/main/guided_server.py --port $((8400+10*k)) ) > $LOG/run85h1_server$k.log 2>&1 & PIDS="$PIDS $!"
  ( CUDA_VISIBLE_DEVICES=$g exec /home/ubuntu/slocal1/third_party/.venv_yolo/bin/python main/det85_server.py \
      --weights main/yolo85/M/weights/best.pt --port $((6200+k)) --tmp $LOG/run85h1_det_tmp$k ) > $LOG/run85h1_det$k.log 2>&1 & PIDS="$PIDS $!"
done
trap 'kill $PIDS 2>/dev/null; wait 2>/dev/null; rm -rf $LOG/run85h1_det_tmp*' EXIT
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1
export NUM_STEPS_WAIT=10 PLAN1_ROLES=results/k85/roles/M/fresh OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
for k in $(seq 0 $((NG-1))); do
  until grep -q "server listening" $LOG/run85h1_server$k.log && grep -q "det85 ready" $LOG/run85h1_det$k.log; do
    for p in $PIDS; do kill -0 $p 2>/dev/null || { echo "server died" > $E; exit 1; }; done; sleep 5; done
  python main/warmup72.py $((8400+10*k)) >> $LOG/run85h1_warmup.log 2>&1 || { echo "warmup failed" > $E; exit 1; }
done
TASKS=$(for s in libero_spatial libero_object libero_goal libero_10; do for i in 0 1 2 3 4 5 6 7 8 9; do echo $s:$i; done; done)
for pass in 1 2; do WK=""
  for k in $(seq 0 $((NG-1))); do g=${GL[$k]}
    echo "$TASKS" | awk -v n=$NG -v k=$k '(NR-1)%n==k' | CUDA_VISIBLE_DEVICES=$g MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$g \
      PLAN1_PORT=$((6200+k)) xargs -P 5 -I{} bash -c 'python main/run_libero_std.py --cond C0 --task {} --idx 0-49 --tag '$TAG' \
        --official --port '$((8400+10*k))' 2>> '$LOG'/run85h1_C0.err | grep "^{"' >> $LOG/run85h1_client$k.log & WK="$WK $!"
  done
  wait $WK
done
n=$(ls $OUT/SL_STD_*_ep[0-9][0-9].json 2>/dev/null | wc -l); echo "C0=$n want=2000" > $E
