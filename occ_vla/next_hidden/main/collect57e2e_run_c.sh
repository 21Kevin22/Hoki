#!/bin/bash
# PREREG (57) add. 2 (Kevin 2026-12-13 "はい、中段の状態を20個足して手本を集めて"): demos on the 20 extra middle states
# cheese56_train_c (seeds 997_600-997_619). 4 processes. Writes results/demo57e2e/collect_c.exit.
cd "$(dirname "$0")/.."
TP=/home/ubuntu/slocal1/third_party
export PATH=$TP/.venv_oft/bin:$PATH PYTHONPATH=$TP/openpi_client_site:$TP/LIBERO LIBERO_CONFIG_PATH=$TP/libero_config
export LD_LIBRARY_PATH=$TP/syslibs/root/usr/lib/x86_64-linux-gnu MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=""
O=results/demo57e2e
for r in 0-4 5-9 10-14 15-19; do python main/collect57e2e.py --states cheese56_train_c --idx $r --out $O > $O/logs/trainc_$r.log 2>&1 & done
wait; echo done > $O/collect_c.exit
