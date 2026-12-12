#!/usr/bin/env bash
# PREREG (59) D2 C0LOG on adam instead of dlsta (Kevin 2026-12-12「はい、adamで回して」: dlsta GPU 0 busy with main58 ~2 days).
# Same as `run59_dlsta.sh c0log` except: host adam, GPU ${GPU:-0}, the guided server is started from this copy
# (identical md5 to dlsta's main copy, checked 2026-12-12). Environment versions (mujoco 3.0.0, robosuite 1.4.1, torch 2.2.0,
# kit v5 md5, pi05_libero, openpi 215abfb) checked equal to dlsta. Needs the (59) kit patch and /home/ubuntu/local/safelibero_noinit.
set -uo pipefail
V=~/slocal1/Hoki/occ_vla/next_hidden_v59; cd $V; LOG=results/logs; mkdir -p $LOG
exec 9> $LOG/run59.lock; flock -n 9 || { echo "another run59 starter holds $LOG/run59.lock"; exit 1; }
G=${GPU:-0}
g=$(nvidia-smi -i $G --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print int(100*$1/$2)}')
n=$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l)
m=$(free | awk '/Mem/{print int(100*$3/$2)}'); d=$(df --output=pcent ~ | tail -1 | tr -dc 0-9)
echo "c0log adam gpu$G gpu_procs=$n gpu=$g mem=$m disk=$d $(date)" >> $LOG/run59.alloc
[ $n -eq 0 ] && [ $g -lt 95 ] && [ $m -lt 95 ] && [ $d -lt 95 ] || { echo "busy n=$n g=$g m=$m d=$d" | tee $LOG/run59_c0log.exit; exit 1; }
[ -f /home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe/stowsafe/camera_geom.py ] || { echo "kit v5 not patched" | tee $LOG/run59_c0log.exit; exit 1; }
python3 -c 'import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
try: s.bind(("0.0.0.0",8059))
except OSError: sys.exit(1)' || { echo "port 8059 in use" | tee $LOG/run59_c0log.exit; exit 1; }  # adam has no ss
export SAFELIBERO_ROOT=/home/ubuntu/local/safelibero_noinit/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero_noinit/config
export MUJOCO_GL=egl NUM_STEPS_WAIT=20
export SCRIPT=main/run_safelibero.py SERVER=guided GPU=$G PORT=8059 GUIDED_SERVER=$V/main/guided_server.py
J=${JOBS:-main/jobs59_c0log.txt}; NAME=${NAME:-run59_c0log}
SL_STATES=main/sl_states/dev16_rule7 bash main/run_jobs_parallel_gpu.sh $J $NAME 5
echo $? > $LOG/${NAME}.exit
