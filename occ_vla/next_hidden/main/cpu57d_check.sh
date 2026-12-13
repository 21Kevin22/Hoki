#!/usr/bin/env bash
# CPU check 2 (2026-12-13): ORACLE and TWO_MT with the OSC-only return along the joint-return hand path (run_cheese57d.py), vs results/cpu57b.
# scripted middle opener, dev states cheese53c_dev. 8 processes (2 conditions x 4 chunks of 5). Writes results/logs/cpu57d.exit.
cd "$(dirname "$0")/.."
TP=/home/ubuntu/slocal1/third_party
export PATH=$TP/.venv_oft/bin:$PATH PYTHONPATH=$TP/openpi_client_site:$TP/LIBERO LIBERO_CONFIG_PATH=$TP/libero_config
export LD_LIBRARY_PATH=$TP/syslibs/root/usr/lib/x86_64-linux-gnu MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=""
pids=()
for c in ORACLE TWO_MT; do
  ms=600; [ $c != ORACLE ] && ms=900
  for r in 0-4 5-9 10-14 15-19; do
    python main/run_cheese57d.py --cond $c --idx $r --states cheese53c_dev --script-middle --max-steps $ms --return-mode osc_path --out results/cpu57d \
      > results/logs/cpu57d_${c}_${r}.log 2>&1 &
    pids+=($!)
  done
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo $rc > results/logs/cpu57d.exit
