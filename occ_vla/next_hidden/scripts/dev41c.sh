#!/usr/bin/env bash
# PREREG (41) rev 2 dev: gentle place + stall window 4 + around_door rot_tol 1.0, on the sigma41 dev states
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
O=results/dev41c; mkdir -p $O
one() { v=$1; k=$2; extra=""; [ "$v" = dart ] && extra="--dart 0.1 --dart-seed 9 --dart-skip open:insert,take:insert"
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 python scripts/scripted_expert.py --init results/init35/demo_states.npz \
    --state $k --place gentle --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --record \
    --stall-exit --stall-phases open:retreat $extra --out $O/$v > $O/log_${v}_$k.txt 2>&1; }
export -f one; export O
for v in clean; do for k in 26 28 29 30 31 32 33 35 38 40; do echo "$v $k"; done; done | xargs -P 20 -n 2 bash -c 'one "$0" "$1"'
echo DONE > $O/done
