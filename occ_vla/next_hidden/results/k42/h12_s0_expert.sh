#!/usr/bin/env bash
# PREREG (42) addendum 12 stage 0, part 2 (Hinton CPU): from main42's saved closed-door state at policy step 100
# (results/k42/h12_e2e/main42/<lab>/state<k>_cstates.npz), scripted_expert --from-state-closed --widen-deg 92 does
# recover -> reach/pinch -> pull -> take -> place. Same expert flags as add. 11 stage 0/1. Gate (k42_h12.py): >= 14/20 env done.
# If the door opened before step 100, the latest saved closed state before it (t=50) is used; if none exists, the state is
# recorded as "no_t100" and counted as not done (clarification appended to PREREG before any run). Parallel 4.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
O=results/k42; export O; P=${P:-4}
FLAGS="--place gentle --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat --widen-deg 92"
export FLAGS
one() { lab=$1; k=$2
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  out=$O/h12/S0/$lab; mkdir -p $out; [ -f $out/state$k.json ] && return 0
  cs=$O/h12_e2e/main42/$lab/state${k}_cstates.npz
  idx=$([ -f $cs ] && python -c "import numpy as np; t=list(np.load('$cs')['t']); c=[i for i,x in enumerate(t) if x<=100]; print(max(c,key=lambda i:t[i]) if c else -1)" || echo -1)
  if [ "$idx" -lt 0 ]; then echo '{"summary": {"env_done": false}, "no_t100": true}' > $out/state$k.json; return 0; fi
  OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/h12/$lab.npz --state $k --bar-dy $bd $FLAGS \
    --from-state $cs --from-idx $idx --from-state-closed --tag "" --record --out $out > $O/logs/h12s0_${lab}_s$k.log 2>&1 \
    || touch $out/state$k.crash
  return 0; }
export -f one
for lab in lower upper; do for k in $(seq 0 9); do echo "$lab $k"; done; done | xargs -P $P -L 1 bash -c 'one "$0" "$1"'
echo DONE > $O/h12_s0_expert.done
