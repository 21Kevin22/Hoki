#!/usr/bin/env bash
# PREREG (41) revision: pick DART sigma on 10 training states not in the 40 eval states (selected50 #21-30), seed 9 (not used in demos)
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
O=results/sigma41; mkdir -p $O
IDS="26 28 29 30 31 32 33 35 38 40"
for s in 0.05 0.1 0.2; do for k in $IDS; do echo "$s $k"; done; done | xargs -P 6 -n 2 bash -c 'MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 python scripts/scripted_expert.py --init results/init35/demo_states.npz --state $1 --place settle_contact --limit --save-every 1000 --res 128 --stall-exit --dart $0 --dart-seed 9 --out results/sigma41/s$0 > results/sigma41/s$0_$1.log 2>&1' 
echo DONE > $O/done
