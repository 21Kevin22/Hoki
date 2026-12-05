#!/usr/bin/env bash
# PREREG (42) addendum 11 (dlsta): GT pinch hand-over to main42/7699 on h11 states FROM..TO-1, saving the sim state at t_open,
# +50, +150 (main/k42_handover.py --save-states). One policy server on one free GPU. Smoke first (dev lower 0, GT pinch,
# max 100 steps, out-tag _h11smoke, outside the counts).
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden
NH=$PWD; GPU=${GPU:?}; PORT=${PORT:-8046}; N=${N:-6}; FROM=${FROM:?}; TO=${TO:?}; L=results/k42/logs
CK=checkpoints35/pi05_libero_microwave35_lora/main42/7699
die() { echo "H11HO STOP: $*" | tee -a results/k42/h11_ho.err; exit 1; }
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || die "GPU $GPU busy ($used MiB)"
d=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$d" -lt 95 ] || die "disk ${d}%"
m=$(free | awk '/Mem/{print int(100*($3)/$2)}'); [ "$m" -lt 95 ] || die "host mem ${m}%"
( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
  exec .venv/bin/python "$NH/main/serve35.py" --port $PORT --ckpt "$NH/$CK" ) > $L/h11_server.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until grep -q "server listening" $L/h11_server.log; do kill -0 $SRV 2>/dev/null || die "server died"; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU OCC_SCENE=2mw OMP_NUM_THREADS=4
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
if [ ! -f results/k42/h11_ho_smoke.done ]; then
  OCC_MW=microwave_1 python main/k42_handover.py --root results/k42/dev_lift/pinch --split dev --label lower --state 0 --cond gt \
    --port $PORT --max-steps 100 --save-states --out-tag _h11smoke > $L/h11_smoke_ho.log 2>&1 || die "smoke crashed"
  grep -q saved_t results/k42/dev_lift/pinch/H/gt/lower/state0_h11smoke.json || die "smoke: no saved_t"
  echo SMOKE_OK > results/k42/h11_ho_smoke.done
fi
ho1() { lab=$1; k=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2)
  [ -f results/k42/h11/H/gt/$lab/state$k.done ] || return 0
  OCC_MW=$mw python main/k42_handover.py --root results/k42/h11 --split h11 --label $lab --state $k --cond gt --port $PORT \
    --max-steps 1000 --save-states > $L/h11_ho_${lab}_s$k.log 2>&1 || touch results/k42/h11/H/gt/$lab/state${k}_ho.crash; return 0; }
export -f ho1; export PORT L
for lab in lower upper; do for k in $(seq $FROM $((TO-1))); do echo "$lab $k"; done; done | xargs -P $N -L 1 bash -c 'ho1 "$0" "$1"'
echo DONE > results/k42/h11_ho_${FROM}_${TO}.done
