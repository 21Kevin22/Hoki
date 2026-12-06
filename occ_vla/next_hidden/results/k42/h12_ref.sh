#!/usr/bin/env bash
# PREREG (42) add. 12 rev 1: reference demos for the rewind expert = scripts/scripted_expert12.py from the START (normal path, no
# --from-state) on h12 states. Usage: bash results/k42/h12_ref.sh "lower 10" ... ; out results/k42/h12/ref/<lab>/state<k>.*
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
FLAGS="--place gentle --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat"
export FLAGS
one() { lab=$1; k=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  o=results/k42/h12/ref/$lab; mkdir -p $o; [ -f $o/state$k.json ] && return 0
  OCC_MW=$mw python scripts/scripted_expert12.py --init results/k42/states/h12/$lab.npz --state $k --bar-dy $bd $FLAGS --tag "" --out $o \
    > results/k42/logs/h12ref_${lab}_s$k.log 2>&1 || touch $o/state$k.crash; }
export -f one
for x in "$@"; do echo $x; done | xargs -P ${P:-4} -L 1 bash -c 'one "$0" "$1"'
# done marker for waiters (wait on this file; never `pgrep -f h12_ref.sh` from a shell whose own command line contains that name)
echo DONE > results/k42/h12/ref/done${DONE_SUFFIX:-}
