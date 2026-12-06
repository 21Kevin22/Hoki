#!/usr/bin/env bash
# PREREG (42) add. 12 rev 1: rewind expert (scripts/rewind_expert.py) from main42's saved closed-door state (t=100, or the latest
# earlier saved closed state; same rule as stage 0), reference = results/k42/h12/ref/<lab>/state<k>_traj.npz.
# Usage: OUT=results/k42/h12/<dir> bash results/k42/h12_rewind.sh "lower 10" ... (states with no closed state -> no_t100, not done)
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
export O=${OUT:?}; EXTRA=${EXTRA:-}; export EXTRA
one() { lab=$1; k=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2)
  out=$O/$lab; mkdir -p $out; [ -f $out/state$k.json ] && return 0
  cs=results/k42/h12_e2e/main42/$lab/state${k}_cstates.npz; ref=results/k42/h12/ref/$lab/state${k}_traj.npz
  [ -f $ref ] || { echo "no ref $lab $k"; return 0; }
  idx=$([ -f $cs ] && python -c "import numpy as np; t=list(np.load('$cs')['t']); c=[i for i,x in enumerate(t) if x<=100]; print(max(c,key=lambda i:t[i]) if c else -1)" || echo -1)
  if [ "$idx" -lt 0 ]; then echo '{"summary": {"env_done": false}, "no_t100": true}' > $out/state$k.json; return 0; fi
  OCC_MW=$mw python scripts/rewind_expert.py --init results/k42/states/h12/$lab.npz --state $k --ref $ref --from-state $cs --from-idx $idx \
    --out $out $EXTRA > results/k42/logs/h12rw_$(basename $O)_${lab}_s$k.log 2>&1 || touch $out/state$k.crash; }
export -f one
for x in "$@"; do echo $x; done | xargs -P ${P:-4} -L 1 bash -c 'one "$0" "$1"'
echo DONE > $O/done
