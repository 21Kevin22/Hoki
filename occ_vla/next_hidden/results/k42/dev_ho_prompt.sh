#!/usr/bin/env bash
# (42) dev-only exploration (Kevin 2026-12-05, "置く工程で指示を分ける"), dlsta: hand-over after the pinch (GT bar, dev 20 states),
# prompt modes full / splitA / splitB (main/k42_handover.py --prompt-mode). Writes state<k>_ho_<mode>.json/.mp4. Max 1000 steps.
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden
NH=$PWD; GPU=${GPU:?}; PORT=${PORT:-8044}; N=${N:-6}; L=results/k42/dev_lift/logs_prompt; CK=checkpoints35/pi05_libero_microwave35_lora/main42/7699
mkdir -p $L; die() { echo "DEVPROMPT STOP: $*" | tee -a results/k42/dev_lift/prompt.err; exit 1; }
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
R=results/k42/dev_lift/pinch
ho1() { pm=$1; lab=$2; k=$3; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2)
  [ -f $R/H/gt/$lab/state${k}_ho_$pm.json ] && return 0
  OCC_MW=$mw python main/k42_handover.py --root $R --split dev --label $lab --state $k --cond gt --port $PORT --max-steps 1000 \
    --prompt-mode $pm --out-tag _ho_$pm > $L/${pm}_${lab}_s$k.log 2>&1 || touch $R/H/gt/$lab/state${k}_ho_$pm.crash; return 0; }
export -f ho1; export PORT L R
for pm in full splitA splitB; do for lab in lower upper; do for k in $(seq 0 9); do echo $pm $lab $k; done; done; done \
  | xargs -P $N -L 1 bash -c 'ho1 "$0" "$1" "$2"'
echo DONE > results/k42/dev_lift/prompt.done
