#!/usr/bin/env bash
# PREREG (83) stage 0 on adam (next_hidden_p47): Qwen p(yes) for every item of main/vis83/manifest83.json (cal83_vis.py ask).
#   GPU=<n> MODEL=3b|7b [ONLY=obs] bash main/run83_adam.sh   -> main/vis83/answers83_<MODEL>.json, results/logs/run83_ask_<MODEL>.{log,exit}
# Gate before start: the GPU has no process and < 500 MiB used. Never touches other GPUs or ports (no server, in-process Qwen).
set -uo pipefail
cd ~/slocal1/Hoki/occ_vla/next_hidden_p47; GPU=${GPU:?GPU}; MODEL=${MODEL:-3b}; L=results/logs/run83_ask_$MODEL
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
np=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)")
[ "$used" -lt 500 ] && [ "$np" -eq 0 ] || { echo "GPU $GPU busy ($used MiB, $np procs)"; echo 2 > $L.exit; exit 2; }
CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 /home/ubuntu/slocal1/third_party/.venv_qwen37/bin/python main/cal83_vis.py ask \
  main/vis83/manifest83.json main/vis83 main/vis83/answers83_$MODEL.json $MODEL ${ONLY:-} > $L.log 2>&1
echo $? > $L.exit
