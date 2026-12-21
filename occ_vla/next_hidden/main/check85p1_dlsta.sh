#!/usr/bin/env bash
# PREREG (85) suppl. 4 §3.1: before the official C0 run, check on 20 OWN states (never the official ones) that logging plan (1)
# at the first frame does not change C0's actions. Three passes, each with a fresh guided_server (as (79)) + warmup72, the same
# serial order of episodes (the server's rng is split once per request, so the same order gives the same noise):
#   A: C0 without plan (1)   B: C0 without plan (1) (repeat: is the baseline itself reproducible?)   C: C0 with plan (1)
# States: next_hidden_std/main/std_states/all40, task 0 of each suite, ep 0-4 (20). Compare with main/check85p1_cmp.py.
#   GPU=<n> bash main/check85p1_dlsta.sh        (dlsta, copy next_hidden_v81; ports 8291 policy, 6091 detector)
set -u
V=$(pwd); GPU=${GPU:?set GPU}; PORT=8291; DPORT=6091; LOG=results/logs; mkdir -p $LOG
ST=~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/all40
TASKS="libero_spatial:0 libero_object:0 libero_goal:0 libero_10:0"
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}   # as run79_dlsta.sh
export JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl NUM_STEPS_WAIT=10 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU
for P in A B C; do
  ( cd /home/ubuntu/slocal1/third_party/openpi && export XLA_PYTHON_CLIENT_PREALLOCATE=false
    exec .venv/bin/python $V/main/guided_server.py --port $PORT ) > $LOG/p1chk_server$P.log 2>&1 & SRV=$!
  DET=""
  if [ $P = C ]; then
    /home/ubuntu/slocal1/third_party/.venv_yolo/bin/python main/det85_server.py --weights main/yolo85/M/weights/best.pt \
      --port $DPORT --tmp results/p1chk_det_tmp > $LOG/p1chk_det.log 2>&1 & DET=$!
    until grep -q "det85 ready" $LOG/p1chk_det.log; do kill -0 $DET 2>/dev/null || { echo "det died"; kill $SRV; exit 1; }; sleep 3; done
  fi
  until grep -q "server listening" $LOG/p1chk_server$P.log; do kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 5; done
  python main/warmup72.py $PORT >> $LOG/p1chk_warmup$P.log 2>&1 || { echo "warmup failed"; kill $SRV $DET; exit 1; }
  for T in $TASKS; do
    if [ $P = C ]; then
      PLAN1_PORT=$DPORT PLAN1_ROLES=results/k85/roles/M/fresh PLAN1_SAVE_FRAME=1 \
        python main/run_libero_std.py --cond C0 --task $T --idx 0-4 --tag p1chk$P --states $ST --port $PORT 2>> $LOG/p1chk$P.err | grep "^{" >> $LOG/p1chk$P.log
    else
      python main/run_libero_std.py --cond C0 --task $T --idx 0-4 --tag p1chk$P --states $ST --port $PORT 2>> $LOG/p1chk$P.err | grep "^{" >> $LOG/p1chk$P.log
    fi
  done
  kill $SRV $DET 2>/dev/null; wait $SRV $DET 2>/dev/null
  echo "pass $P done $(ls main/runs/C0_p1chk$P/*.json 2>/dev/null | wc -l)" | tee -a $LOG/p1chk.status
done
rm -rf results/p1chk_det_tmp
touch $LOG/p1chk.done
