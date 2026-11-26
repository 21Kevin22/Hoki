#!/usr/bin/env bash
# After (15): Cosmos Policy predictions (GPU 0), then the scorer table (dev, then test).
cd "$(dirname "$0")/.."
until grep -q CHAIN15_DONE results/logs/score15_test.log 2>/dev/null; do sleep 60; done
C=/home/ubuntu/slocal1/third_party/cosmos-policy; U=/home/ubuntu/slocal1/third_party/unified-world-model
(cd $C && CUDA_VISIBLE_DEVICES=0 .venv/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/uwm14/cosmos_predict14.py --limit 1 --every 10) > results/logs/cosmos_smoke2.log 2>&1 || { echo "cosmos smoke failed" >> results/logs/cosmos_smoke2.log; exit 1; }
mv main/data14/cosmos main/data14/cosmos_smoke      # smoke used every 10th decision only; the full run starts clean
(cd $C && CUDA_VISIBLE_DEVICES=0 .venv/bin/python /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main/uwm14/cosmos_predict14.py) > results/logs/cosmos_predict.log 2>&1
CUDA_VISIBLE_DEVICES=0 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py dev > results/logs/score_cosmos15_dev.log 2>&1
CUDA_VISIBLE_DEVICES=0 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py test > results/logs/score_cosmos15_test.log 2>&1
echo CHAIN_COSMOS_DONE >> results/logs/score_cosmos15_test.log
