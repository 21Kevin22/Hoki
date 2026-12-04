#!/usr/bin/env bash
# (42) dev-only exploration (Kevin 2026-12-04, item 2 / 1-B), dlsta: hand over to main42/7699 BEFORE the pinch (gripper open).
# Modes pre (stopped 10 cm in front of the handle) and insert (fingers at the handle, open). DEV states only; max 1000 steps.
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden
NH=$PWD; GPU=${GPU:?}; PORT=${PORT:-8043}; N=${N:-6}; L=results/k42/dev_lift/logs_ho; CK=checkpoints35/pi05_libero_microwave35_lora/main42/7699
mkdir -p $L; die() { echo "DEVHO STOP: $*" | tee -a results/k42/dev_lift/ho.err; exit 1; }
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1000 ] || die "GPU $GPU busy ($used MiB)"
d=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$d" -lt 95 ] || die "disk ${d}%"
m=$(free | awk '/Mem/{print int(100*($3)/$2)}'); [ "$m" -lt 95 ] || die "host mem ${m}%"
( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
  exec .venv/bin/python "$NH/main/serve35.py" --port $PORT --ckpt "$NH/$CK" ) > $L/server.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until grep -q "server listening" $L/server.log; do kill -0 $SRV 2>/dev/null || die "server died"; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU OCC_SCENE=2mw OMP_NUM_THREADS=4
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
ho1() { md=$1; lab=$2; k=$3; c=$4; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2)
  R=results/k42/dev_lift/$md; [ -f $R/H/$c/$lab/state${k}_ho.json ] && return 0; [ -f $R/H/$c/$lab/state$k.done ] || return 0
  OCC_MW=$mw python main/k42_handover.py --root $R --split dev --label $lab --state $k --cond $c --port $PORT --max-steps 1000 \
    > $L/${md}_${c}_${lab}_s$k.log 2>&1 || touch $R/H/$c/$lab/state${k}_ho.crash; return 0; }
export -f ho1; export PORT L
for md in ${MODES:-pre insert}; do sed "s/^/$md /" results/k42/dev_lift/jobs_H.txt | cut -d' ' -f1-4; done | xargs -P $N -L 1 bash -c 'ho1 "$0" "$1" "$2" "$3"'
echo DONE > results/k42/dev_lift/ho.done
