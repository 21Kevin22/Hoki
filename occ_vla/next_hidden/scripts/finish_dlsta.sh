#!/usr/bin/env bash
# Hinton side (Kevin 2026-11-26): when everything on dlsta is done, pull ALL results back, check them, then delete
# everything this session copied to dlsta (so its disk and GPUs are free again). Log: results/logs/finish_dlsta.log
cd "$(dirname "$0")/.."
R=/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden; LOG=results/logs/finish_dlsta.log
# 2026-11-26: wait until dlsta's plan is done AND the (13) re-run (run13e) is done AND nothing is still running there
busy() { ssh -o BatchMode=yes dlsta 'ps -eo args | grep -cE "[c]osmos_predict14|[r]un_vislog|[s]erve_policy|[u]wm_modes15|[s]core15|[s]core_cosmos15"'; }
until ssh -o BatchMode=yes dlsta "test -f $R/results/logs/dlsta_all.done && grep -q run13f4_DONE $R/results/logs/run13f4_client.log && grep -q run13f0_DONE $R/results/logs/run13f0_client.log" && [ "$(busy)" = "0" ]; do sleep 300; done
rsync -a --ignore-existing dlsta:$R/main/runs/ main/runs/ && rsync -a dlsta:$R/main/data14/uwm15 dlsta:$R/main/data14/cosmos main/data14/ \
  && rsync -a --include='score*.json' --exclude='*' dlsta:$R/main/data14/ main/data14/ \
  && rsync -a dlsta:$R/results/logs/ results/logs/dlsta/ || { echo "$(date -Is) pull failed; NOT deleting" >> $LOG; exit 1; }
nc=$(ls main/data14/cosmos/*.npz | wc -l); nu=$(ls main/data14/uwm15/*.npz | wc -l)
n13=$(ls main/runs/LOOK32FB_main13/T1_hidb_eval*.json | wc -l)
echo "$(date -Is) pulled: cosmos $nc/120, uwm15 $nu/120, (13) H3b LOOK32FB $n13/40, scores: $(ls main/data14/score*json | tr '\n' ' ')" >> $LOG
if [ "$nc" -lt 120 ] || [ "$nu" -lt 120 ] || [ "$n13" -lt 40 ] || [ ! -f main/data14/score15_test.json ] || [ ! -f main/data14/score_cosmos15_test.json ]; then
  echo "$(date -Is) incomplete; NOT deleting" >> $LOG; exit 1; fi
if [ "$(ssh -o BatchMode=yes dlsta 'ps -eo args | grep -cE "[c]osmos_predict14|[r]un_vislog|[s]erve_policy|[u]wm_modes15|[s]core15|[s]core_cosmos15"')" != "0" ]; then
  echo "$(date -Is) dlsta still busy; NOT deleting" >> $LOG; exit 1; fi
ssh -o BatchMode=yes dlsta 'rm -rf /home/ubuntu/local/slocal1 && rm -f /home/ubuntu/slocal1 && rm -rf /home/ubuntu/.local/share/uv/python /home/ubuntu/.cache/openpi /home/ubuntu/.cache/torch/hub && rm -rf /home/ubuntu/.cache/huggingface/hub/models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B /home/ubuntu/.cache/huggingface/hub/models--nvidia--Cosmos-Predict2-2B-Video2World /home/ubuntu/.cache/huggingface/hub/models--nvidia--Cosmos-Policy-ALOHA-Predict2-2B; ls -la ~ ~/local ~/.cache ~/.cache/huggingface/hub; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader' >> $LOG 2>&1
echo "$(date -Is) dlsta cleaned" >> $LOG
