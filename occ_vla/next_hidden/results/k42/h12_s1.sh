#!/usr/bin/env bash
# PREREG (42) add. 12 rev 1 note 9: stage 1 data. Rewind expert (note-7 settings) from every saved closed-door main42 state
# (t = 50/100/200) of h12 states given as args: 1 clean demo + DART sigma 0.1 demos (seeds 1,2; failed seeds topped up with 3..5,
# at most 2 successful DART demos). --record. Out: $OUT/<lab>/t<t>_s<seed>/state<k>.{json,_traj.npz,_demo.npz}; done marker $OUT/done.
# Usage: OUT=results/k42/h12/S1 P=10 bash results/k42/h12_s1.sh "lower 10" ...
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh >/dev/null 2>&1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
export O=${OUT:?}
export BASE="--join joint --posture --reopen-deg 15 --place-align --held-dist 0.12 --seat --record"
run1() { lab=$1; k=$2; ti=$3; t=$4; seed=$5; mw=$6
  out=$O/$lab/t${t}_s${seed}; mkdir -p $out
  [ -f $out/state$k.json ] || { d=""; [ $seed -gt 0 ] && d="--dart 0.1 --dart-seed $seed"
    OCC_MW=$mw python scripts/rewind_expert.py --init results/k42/states/h12/$lab.npz --state $k --ref results/k42/h12/ref/$lab/state${k}_traj.npz \
      --from-state results/k42/h12_e2e/main42/$lab/state${k}_cstates.npz --from-idx $ti --out $out $BASE $d \
      > results/k42/logs/h12s1_${lab}_s${k}_t${t}_d${seed}.log 2>&1 || touch $out/state$k.crash; }
  python -c "import json,sys; print(int(bool(json.load(open('$out/state$k.json'))['summary'].get('env_done'))))" 2>/dev/null || echo 0; }
export -f run1
one() { lab=$1; k=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2)
  cs=results/k42/h12_e2e/main42/$lab/state${k}_cstates.npz
  [ -f $cs ] || { echo "no cstates $lab $k"; return 0; }
  for p in $(python -c "import numpy as np; t=list(np.load('$cs')['t']); print(' '.join(f'{i}:{x}' for i,x in enumerate(t)))"); do
    ti=${p%%:*}; t=${p##*:}
    run1 $lab $k $ti $t 0 $mw > /dev/null
    ok=0; for seed in 1 2 3 4 5; do [ $ok -ge 2 ] && break;
      ok=$((ok + $(run1 $lab $k $ti $t $seed $mw))); done
  done; }
export -f one
for x in "$@"; do echo $x; done | xargs -P ${P:-4} -L 1 bash -c 'one "$0" "$1"'
echo DONE > $O/done
