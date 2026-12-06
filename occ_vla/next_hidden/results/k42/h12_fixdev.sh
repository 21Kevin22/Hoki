#!/usr/bin/env bash
# PREREG (42) add. 12 rev 1: dev bed for fixing the --from-state-closed path. h12 states (>= 10 only) from the untouched start
# state (no pi0.5), scripts/scripted_expert12.py. Usage: TAG=v0 bash results/k42/h12_fixdev.sh "lower 10" "lower 11" ...
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
O=results/k42/h12/fixdev/${TAG:?}; mkdir -p $O; export O
FLAGS="--place gentle --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat --widen-deg 92"
export FLAGS
one() { lab=$1; k=$2; [ "$k" -ge 10 ] || { echo "refuse state $k (< 10 is the stage-0 gate set)"; return 0; }
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  mkdir -p $O/$lab; f=$O/$lab/init$k.npz
  python -c "import numpy as np; s=np.load('results/k42/states/h12/$lab.npz')['states']; np.savez('$f', states=s[$k:$k+1], t=np.array([0]))"
  OCC_MW=$mw python scripts/scripted_expert12.py --init results/k42/states/h12/$lab.npz --state $k --bar-dy $bd $FLAGS \
    --from-state $f --from-idx 0 --from-state-closed --tag "" --out $O/$lab > $O/$lab/s$k.log 2>&1 || touch $O/$lab/state$k.crash; }
export -f one
for x in "$@"; do echo $x; done | xargs -P ${P:-6} -L 1 bash -c 'one "$0" "$1"'
echo DONE > $O/done
