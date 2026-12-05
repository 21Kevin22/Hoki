#!/usr/bin/env bash
# PREREG (42) addendum 10 item 4/9 (dlsta): H- hand-over to main42/7699 after the pinch, states h10. One policy server on one
# free GPU (never with Molmo on the same GPU). Smoke first (dev lower 0, H-front from the dev exploration, max 100 steps,
# outside the counts), then all h10 H jobs (max 1000 steps).
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden
NH=$PWD; GPU=${GPU:?}; PORT=${PORT:-8045}; N=${N:-6}; L=results/k42/logs; CK=checkpoints35/pi05_libero_microwave35_lora/main42/7699
die() { echo "H10HO STOP: $*" | tee -a results/k42/h10_ho.err; exit 1; }
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || die "GPU $GPU busy ($used MiB)"
d=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$d" -lt 95 ] || die "disk ${d}%"
m=$(free | awk '/Mem/{print int(100*($3)/$2)}'); [ "$m" -lt 95 ] || die "host mem ${m}%"
( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
  exec .venv/bin/python "$NH/main/serve35.py" --port $PORT --ckpt "$NH/$CK" ) > $L/h10_server.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until grep -q "server listening" $L/h10_server.log; do kill -0 $SRV 2>/dev/null || die "server died"; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU OCC_SCENE=2mw OMP_NUM_THREADS=4
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
OCC_MW=microwave_1 python main/k42_handover.py --root results/k42/dev_lift/pinch --split dev --label lower --state 0 --cond molmo_front \
  --port $PORT --max-steps 100 --out-tag _h10smoke > $L/h10_smoke_ho.log 2>&1 || die "smoke crashed"
[ -f results/k42/dev_lift/pinch/H/molmo_front/lower/state0_h10smoke.json ] || die "smoke wrote nothing"
echo SMOKE_OK > results/k42/h10_ho_smoke.done
ho1() { lab=$1; k=$2; c=$3; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2)
  [ -f results/k42/h10/H/$c/$lab/state$k.done ] || return 0
  OCC_MW=$mw python main/k42_handover.py --root results/k42/h10 --split h10 --label $lab --state $k --cond $c --port $PORT \
    --max-steps 1000 > $L/h10_ho_${c}_${lab}_s$k.log 2>&1 || touch results/k42/h10/H/$c/$lab/state${k}_ho.crash; return 0; }
export -f ho1; export PORT L
cut -d' ' -f1-3 results/k42/h10/jobs_H.txt | xargs -P $N -L 1 bash -c 'ho1 "$0" "$1" "$2"'
echo DONE > results/k42/h10_ho.done
