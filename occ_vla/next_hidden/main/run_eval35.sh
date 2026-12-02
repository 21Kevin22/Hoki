#!/usr/bin/env bash
# PREREG (35) stage 4 launcher (dlsta): one policy server on one GPU + N env workers (rendering on the same GPU).
# Usage: bash main/run_eval35.sh <base|ft> <GPU> <PORT> <IDX a-b> <TAG> [N=4] [extra run_eval35.py args, e.g. (39): --states demo --list 0,1 --stages]
set -uo pipefail
cd "$(dirname "$0")/.."
NH=$PWD; COND=$1; GPU=$2; PORT=$3; IDX=$4; TAG=$5; N=${6:-4}; EXTRA=("${@:7}"); LOG=results/logs; mkdir -p "$LOG" main/runs
NAME=${COND}_${TAG}
( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
  if [ "$COND" = ft ]; then exec .venv/bin/python "$NH/main/serve35.py" --port "$PORT"
  else exec .venv/bin/python scripts/serve_policy.py --env LIBERO --port "$PORT"; fi ) > "$LOG/${NAME}_server.log" 2>&1 & SRV=$!
cleanup() { kill $SRV 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
until grep -q "server listening" "$LOG/${NAME}_server.log"; do kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for w in $(seq 1 "$N"); do
  python main/run_eval35.py --cond "$COND" --idx "$IDX" --tag "$TAG" --port "$PORT" "${EXTRA[@]}" 2>> "$LOG/${NAME}_w$w.err" | grep '^{' >> "$LOG/${NAME}_client.log" &
  sleep 20
done
while pgrep -f "run_eval35.py --cond $COND .*--tag $TAG" >/dev/null; do sleep 10; done
echo "${NAME}_DONE" | tee -a "$LOG/${NAME}_client.log"
