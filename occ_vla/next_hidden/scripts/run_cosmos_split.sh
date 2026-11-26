#!/usr/bin/env bash
# Cosmos predictions split 5 ways (Kevin 2026-11-26: dlsta only as the extra server): shard 0/5 on local GPU 2,
# shards 1-4/5 on dlsta GPUs 0-3. Then pull dlsta results back and score (test after (15) selection).
cd "$(dirname "$0")/.."
C=/home/ubuntu/slocal1/third_party/cosmos-policy; U=/home/ubuntu/slocal1/third_party/unified-world-model
R=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
(cd $C && SHARD=0/5 CUDA_VISIBLE_DEVICES=2 .venv/bin/python $R/main/uwm14/cosmos_predict14.py) > results/logs/cosmos_predict_shard0.log 2>&1
until [ "$(ssh -o BatchMode=yes dlsta 'ps -eo args | grep -c "[c]osmos_predict14"')" = "0" ]; do sleep 120; done
rsync -a dlsta:$R/main/data14/cosmos/ main/data14/cosmos/
rsync -a dlsta:$R/results/logs/cosmos_predict_shard*.log results/logs/
echo "cosmos files: $(ls main/data14/cosmos | wc -l)" >> results/logs/cosmos_split.log
until grep -q CHAIN15_DONE results/logs/score15_test.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=2 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py dev > results/logs/score_cosmos15_dev.log 2>&1
CUDA_VISIBLE_DEVICES=2 $U/.venv_uwm/bin/python main/uwm14/score_cosmos15.py test > results/logs/score_cosmos15_test.log 2>&1
echo CHAIN_COSMOS_DONE >> results/logs/score_cosmos15_test.log
