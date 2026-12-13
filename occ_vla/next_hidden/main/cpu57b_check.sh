#!/usr/bin/env bash
# PREREG (57) add. 1 CPU check on Hinton: ORACLE (600-step budget, gate >= 15/20) and two-drawer paths (CPU-only 900 steps),
# scripted middle opener, dev states cheese53c_dev. 12 processes (3 conditions x 4 chunks of 5). Writes results/logs/cpu57b.exit.
cd "$(dirname "$0")/.."
TP=/home/ubuntu/slocal1/third_party
export PATH=$TP/.venv_oft/bin:$PATH PYTHONPATH=$TP/openpi_client_site:$TP/LIBERO LIBERO_CONFIG_PATH=$TP/libero_config
export LD_LIBRARY_PATH=$TP/syslibs/root/usr/lib/x86_64-linux-gnu MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=""
pids=()
for c in ORACLE TWO_TM TWO_MT; do
  ms=600; [ $c != ORACLE ] && ms=900
  for r in 0-4 5-9 10-14 15-19; do
    python main/run_cheese57b.py --cond $c --idx $r --states cheese53c_dev --script-middle --max-steps $ms --out results/cpu57b \
      > results/logs/cpu57b_${c}_${r}.log 2>&1 &
    pids+=($!)
  done
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo $rc > results/logs/cpu57b.exit
