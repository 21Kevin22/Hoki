#!/usr/bin/env bash
# PREREG (15): after (13) finishes on GPU 0: UWM extra modes, then dev scoring (selection), then test scoring.
cd "$(dirname "$0")/.."
until grep -q "run13b_DONE" results/logs/run13b_client.log 2>/dev/null; do sleep 60; done
sleep 30
U=/home/ubuntu/slocal1/third_party/unified-world-model
cd $U && CUDA_VISIBLE_DEVICES=0 .venv_uwm/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/uwm14/uwm_modes15.py > /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/logs/uwm_modes15.log 2>&1
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
CUDA_VISIBLE_DEVICES=0 $U/.venv_uwm/bin/python main/uwm14/score15.py dev > results/logs/score15_dev.log 2>&1
CUDA_VISIBLE_DEVICES=0 $U/.venv_uwm/bin/python main/uwm14/score15.py test > results/logs/score15_test.log 2>&1
echo CHAIN15_DONE >> results/logs/score15_test.log
