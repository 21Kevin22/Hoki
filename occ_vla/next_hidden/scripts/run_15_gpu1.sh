#!/usr/bin/env bash
# Plan C (Kevin 2026-11-26): (15) on GPU 1 while (13) runs on GPU 0.
cd "$(dirname "$0")/.."
U=/home/ubuntu/slocal1/third_party/unified-world-model
(cd $U && CUDA_VISIBLE_DEVICES=1 .venv_uwm/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/uwm14/uwm_modes15.py) > results/logs/uwm_modes15.log 2>&1
CUDA_VISIBLE_DEVICES=1 $U/.venv_uwm/bin/python main/uwm14/score15.py dev > results/logs/score15_dev.log 2>&1
CUDA_VISIBLE_DEVICES=1 $U/.venv_uwm/bin/python main/uwm14/score15.py test > results/logs/score15_test.log 2>&1
echo CHAIN15_DONE >> results/logs/score15_test.log
