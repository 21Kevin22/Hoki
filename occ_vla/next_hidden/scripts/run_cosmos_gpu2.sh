#!/usr/bin/env bash
# Plan C (Kevin 2026-11-26): Cosmos Policy on GPU 2 (smoke, full predictions, scorer table).
cd "$(dirname "$0")/.."
C=/home/ubuntu/slocal1/third_party/cosmos-policy; U=/home/ubuntu/slocal1/third_party/unified-world-model
(cd $C && CUDA_VISIBLE_DEVICES=2 .venv/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/uwm14/cosmos_predict14.py --limit 1 --every 10) > results/logs/cosmos_smoke2.log 2>&1 || { echo "cosmos smoke failed" >> results/logs/cosmos_smoke2.log; exit 1; }
mv main/data14/cosmos main/data14/cosmos_smoke
(cd $C && CUDA_VISIBLE_DEVICES=2 .venv/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/uwm14/cosmos_predict14.py) > results/logs/cosmos_predict.log 2>&1
until grep -q CHAIN15_DONE results/logs/score15_test.log 2>/dev/null; do sleep 60; done   # test split scored only after (15) selection
CUDA_VISIBLE_DEVICES=2 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py dev > results/logs/score_cosmos15_dev.log 2>&1
CUDA_VISIBLE_DEVICES=2 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py test > results/logs/score_cosmos15_test.log 2>&1
echo CHAIN_COSMOS_DONE >> results/logs/score_cosmos15_test.log
