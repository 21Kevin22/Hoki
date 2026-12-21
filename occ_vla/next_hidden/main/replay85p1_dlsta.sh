#!/usr/bin/env bash
# PREREG (85) suppl. 6: replay check on 20 own states (no policy). GPU=<n> bash main/replay85p1_dlsta.sh   (copy next_hidden_v81)
set -u
GPU=${GPU:?set GPU}; DPORT=6091; LOG=results/logs; O=results/p1replay; mkdir -p $LOG $O
ST=~/slocal1/Hoki/occ_vla/next_hidden_std/main/std_states/all40
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} JAX_ENABLE_COMPILATION_CACHE=false PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl NUM_STEPS_WAIT=10 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU
python main/replay85p1.py --mode off --states $ST --runs main/runs/C0_p1chkA --out $O/off.json > $LOG/p1replay_off.log 2>&1 || { echo off failed > $LOG/p1replay.done; exit 1; }
/home/ubuntu/slocal1/third_party/.venv_yolo/bin/python main/det85_server.py --weights main/yolo85/M/weights/best.pt \
  --port $DPORT --tmp $O/det_tmp > $LOG/p1replay_det.log 2>&1 & DET=$!
until grep -q "det85 ready" $LOG/p1replay_det.log; do kill -0 $DET 2>/dev/null || { echo det died > $LOG/p1replay.done; exit 1; }; sleep 3; done
PLAN1_PORT=$DPORT PLAN1_ROLES=results/k85/roles/M/fresh python main/replay85p1.py --mode on --states $ST --runs main/runs/C0_p1chkA --out $O/on.json > $LOG/p1replay_on.log 2>&1; r=$?
kill $DET; wait $DET 2>/dev/null; rm -rf $O/det_tmp
python main/replay85p1.py --cmp $O/off.json $O/on.json > $O/cmp.json; echo "on=$r cmp=$?" > $LOG/p1replay.done
