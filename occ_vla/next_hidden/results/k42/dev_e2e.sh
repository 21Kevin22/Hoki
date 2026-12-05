#!/usr/bin/env bash
# (42) dev-only exploration before addendum 12 (dlsta): main42/7699 from the start of the episode, no script, dev 20 states.
# Own policy server on GPU (port 8047). Outside every count.
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden
NH=$PWD; GPU=${GPU:?}; PORT=${PORT:-8047}; N=${N:-4}; L=results/k42/logs
CK=checkpoints35/pi05_libero_microwave35_lora/main42/7699
die() { echo "DEVE2E STOP: $*" | tee -a results/k42/dev_e2e.err; exit 1; }
d=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$d" -lt 95 ] || die "disk ${d}%"
m=$(free | awk '/Mem/{print int(100*($3)/$2)}'); [ "$m" -lt 95 ] || die "host mem ${m}%"
( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
  exec .venv/bin/python "$NH/main/serve35.py" --port $PORT --ckpt "$NH/$CK" ) > $L/dev_e2e_server.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until grep -q "server listening" $L/dev_e2e_server.log; do kill -0 $SRV 2>/dev/null || die "server died"; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU OCC_SCENE=2mw OMP_NUM_THREADS=4
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
e1() { lab=$1; k=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2)
  OCC_MW=$mw python main/k42_e2e_dev.py --label $lab --state $k --port $PORT > $L/dev_e2e_${lab}_s$k.log 2>&1 \
    || touch results/k42/dev_e2e/main42_${lab}_s$k.crash; return 0; }
export -f e1; export PORT L
mkdir -p results/k42/dev_e2e
for lab in lower upper; do for k in $(seq 0 9); do echo "$lab $k"; done; done | xargs -P $N -L 1 bash -c 'e1 "$0" "$1"'
echo DONE > results/k42/dev_e2e.done
