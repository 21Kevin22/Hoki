#!/usr/bin/env bash
# Runs ON dlsta (PREREG (25), 2026-11-29): add 4 more episode workers per GPU that use the policy server already running on
# that GPU (port 800g). Same job lists, shuffled differently; per-episode .lock files keep every episode to one run.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export NO_BRANCH=1 NUM_STEPS_WAIT=20 SAFELIBERO_ROOT=/home/ubuntu/local/safelibero/vlsa-aegis/safelibero SL_LIBERO_CONFIG_PATH=/home/ubuntu/local/safelibero/config
for g in 0 1 2 3 4; do
  J=main/jobs_main25_s0.txt; [ $g -ge 3 ] && J=main/jobs_main25_g0.txt
  ( export CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g PORT=$((8000+g))
    shuf --random-source=<(yes $((g+100))) $J | xargs -d '\n' -P 4 -I{} bash -c 'read -r C T S I G P <<< "$1"; python main/run_safelibero.py --cond "$C" --task "$T" --split "$S" --idx "$I" --tag "$G" --params "$P" 2>> "results/logs/main25x'$g'_${C}.err" | grep "^{"' _ {} >> results/logs/main25x$g.log
    echo main25x${g}_DONE >> results/logs/main25x$g.log ) &
  sleep 10
done
wait
