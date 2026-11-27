#!/usr/bin/env bash
# PREREG (23) gate 0, ON dlsta: 20 diffusion-head fine-tune steps, batch 1, one A5000 (GPU $1); nothing saved, not counted.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
g=${1:-3}; L=results/logs/gate0
until grep -q GATE0_DL_DONE results/logs/gate0_download.log; do sleep 30; done; rm -f results/logs/gate0_summary.txt
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=$g WANDB_MODE=disabled HF_HUB_OFFLINE=1
rm -f ${L}_mem.csv; ( while true; do nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits >> ${L}_mem.csv; sleep 1; done ) & SAMP=$!
t0=$(date +%s)
cd /home/ubuntu/slocal1/third_party/openvla-oft
torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path $(ls -d /home/ubuntu/.cache/huggingface/hub/models--openvla--openvla-7b/snapshots/*) --data_root_dir /home/ubuntu/local/slocal1/data/rlds --dataset_name libero_10_no_noops \
  --run_root_dir /home/ubuntu/local/slocal1/data/gate0_runs --use_l1_regression False --use_diffusion True --use_film False \
  --num_images_in_input 2 --use_proprio True --batch_size 1 --learning_rate 5e-4 --num_steps_before_decay 100000 \
  --max_steps 20 --save_freq 1000000 --image_aug True --lora_rank 32 --shuffle_buffer_size 2000 \
  --wandb_entity none --wandb_project none --run_id_note gate0 > /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/${L}_train.log 2>&1
rc=$?
kill $SAMP; cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
echo "exit $rc wall $(( $(date +%s) - t0 )) s peak_mem_MiB $(sort -n ${L}_mem.csv | tail -1)" > ${L}_summary.txt
grep -o "[0-9.]*s/it\|[0-9.]*it/s" ${L}_train.log | tail -3 >> ${L}_summary.txt
grep -i -m3 "out of memory\|Error" ${L}_train.log >> ${L}_summary.txt
echo GATE0_DONE >> ${L}_summary.txt
