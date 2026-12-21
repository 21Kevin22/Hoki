#!/bin/bash
# PREREG (85) suppl. 3 §5: stage-1 G78 states (dr_top 20 + dr_mid 20, base 957000). CPU + EGL on GPU $GPU. Never overwrites.
cd ~/slocal1/Hoki/occ_vla/next_hidden_v81
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:${PYTHONPATH:-} MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${GPU:?GPU} \
       CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
test -e main/init_states_hidden/g85s1.npz && { echo "g85s1 exists"; exit 2; }
python main/states78.py --out g85s1 --base 957000 --n 20 --places dr_top,dr_mid --tries 30 --img 0 > results/logs/st85s1.log 2>&1
echo $? > results/logs/st85s1.exit
