#!/usr/bin/env bash
# PREREG_main (44): LIBERO-Occ x pi0.5. Same as run_jobs_parallel_gpu.sh (unchanged), except the client is
# main/run_liberoocc.py, no --params is passed (values are fixed in run_liberoocc.PARAMS), and dev jobs get --states.
# One guided pi0.5 server (main/guided_server.py; lam = 0 / no guide points = stock pi0.5, PREREG (20) check (a)) on
# dlsta GPU 0 shared by N env workers.  RUN ONLY ON dlsta.
# Usage: STATES=main/occ_states/dev bash main/run_jobs_occ44.sh <jobfile> <name> [N=8]   jobfile lines: COND TASK SPLIT IDX TAG
set -uo pipefail
cd "$(dirname "$0")/.."
JOBS=$1; NAME=$2; N=${3:-8}; LOG=results/logs; mkdir -p "$LOG" main/runs
bash scripts/monitor.sh results/monitor_main.log & MON=$!
bash scripts/gpu_peak_sampler.sh "main/runs/${NAME}_gpu_1s.csv" & SAMP=$!
( cd /home/ubuntu/slocal1/third_party/openpi && export CUDA_VISIBLE_DEVICES=${GPU:-0} XLA_PYTHON_CLIENT_PREALLOCATE=false
  exec .venv/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/guided_server.py --port ${PORT:-8000}
) > "$LOG/${NAME}_server.log" 2>&1 & SRV=$!
cleanup() { kill $SRV $MON $SAMP 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
until grep -q "server listening" "$LOG/${NAME}_server.log"; do kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 5; done
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_EGL_DEVICE_ID=${GPU:-0} CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 STATES=${STATES:-}
run_one() {
  read -r COND TASK SPLIT IDX TAG <<< "$1"
  local st=(); [ "$SPLIT" = dev ] && st=(--states "$STATES")
  python main/run_liberoocc.py --cond "$COND" --task "$TASK" --split "$SPLIT" --idx "$IDX" --tag "$TAG" "${st[@]}" \
     2>> "results/logs/${NAME}_${COND}_${TASK/:/_}_${TAG}.err" | grep '^{'
}
export -f run_one; export NAME
grep -v -E '^\s*(#|$)' "$JOBS" | xargs -d '\n' -P "$N" -I{} bash -c 'run_one "$@"' _ {} | tee -a "$LOG/${NAME}_client.log"
echo "${NAME}_DONE" | tee -a "$LOG/${NAME}_client.log"
