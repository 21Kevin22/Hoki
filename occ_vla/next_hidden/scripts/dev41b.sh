#!/usr/bin/env bash
# (41) dev round 2 (Hinton CPU): stall exit only in open:retreat; DART without noise in the insert phases
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
C="--init results/init35/demo_states.npz --place settle_contact --limit --save-every 1000 --stall-exit --stall-phases open:retreat"
{ for k in 10 19 40 54 60 69 72; do echo "clean $k"; done
  for s in 0.05 0.1 0.2; do for k in 26 28 29 30 31 32 33 35 38 40; do echo "$s $k"; done; done; } | \
 xargs -P 12 -n 2 bash -c 'if [ "$0" = clean ]; then x="--res 128 --out results/dev41b/clean"; else x="--res 128 --dart $0 --dart-seed 9 --dart-skip open:insert,take:insert --out results/dev41b/s$0"; fi; MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 python scripts/scripted_expert.py '"$C"' --state $1 $x > results/dev41b/log_$0_$1.txt 2>&1'
echo DONE > results/dev41b/done
