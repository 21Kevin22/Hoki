#!/bin/bash
# CPU check (2026-12-13): OSC-only demo paths on cheese53c_dev. top: mt_up20 (idx 0-9), middle: mid_up20 (idx 10-19).
cd "$(dirname "$0")/.."
TP=/home/ubuntu/slocal1/third_party
export PATH=$TP/.venv_oft/bin:$PATH PYTHONPATH=$TP/openpi_client_site:$TP/LIBERO LIBERO_CONFIG_PATH=$TP/libero_config
export LD_LIBRARY_PATH=$TP/syslibs/root/usr/lib/x86_64-linux-gnu MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=""
mkdir -p results/cpu57e/logs
for r in 0-1 2-3 4-5 6-7 8-9; do python main/probe57e_topopen.py --variant mt_up20 --idx $r --out results/cpu57e > results/cpu57e/logs/mt_up20_$r.log 2>&1 & done
for r in 10-11 12-13 14-15 16-17 18-19; do python main/probe57e_topopen.py --variant mid_up20 --idx $r --out results/cpu57e > results/cpu57e/logs/mid_up20_$r.log 2>&1 & done
wait; echo done > results/cpu57e/cpu57e.exit
