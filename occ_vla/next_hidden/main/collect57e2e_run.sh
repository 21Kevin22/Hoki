#!/bin/bash
# PREREG (57) add. 2: collect FT57 demos on Hinton CPU (osmesa). 15 processes. Writes results/demo57e2e/collect.exit.
cd "$(dirname "$0")/.."
TP=/home/ubuntu/slocal1/third_party
export PATH=$TP/.venv_oft/bin:$PATH PYTHONPATH=$TP/openpi_client_site:$TP/LIBERO LIBERO_CONFIG_PATH=$TP/libero_config
export LD_LIBRARY_PATH=$TP/syslibs/root/usr/lib/x86_64-linux-gnu MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=""
O=results/demo57e2e; mkdir -p $O/logs
for lo in $(seq 0 10 120); do hi=$((lo+9)); python main/collect57e2e.py --states cheese56_train --idx $lo-$hi --out $O > $O/logs/train_$lo.log 2>&1 & done
for lo in 0 10; do hi=$((lo+9)); python main/collect57e2e.py --states cheese56_train_b --idx $lo-$hi --out $O > $O/logs/trainb_$lo.log 2>&1 & done
wait; echo done > $O/collect.exit
