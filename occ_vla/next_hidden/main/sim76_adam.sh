#!/usr/bin/env bash
# PREREG (76) stage 0 on adam: sim only (EGL on GPU 1, no policy, no Qwen). bash main/sim76_adam.sh <logname> python main/xxx.py args...
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_p47
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=/home/ubuntu/slocal1/third_party/openpi_client_site:$PYTHONPATH OMP_NUM_THREADS=4
L=$1; shift
"$@" > results/logs/$L.log 2>&1
echo $? > results/logs/$L.exit
