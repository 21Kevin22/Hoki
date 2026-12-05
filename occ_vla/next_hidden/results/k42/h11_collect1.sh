#!/usr/bin/env bash
# PREREG (42) addendum 11 stage 1 (+ rev 1): take+place demos from pi0.5's post-open states (Hinton CPU).
# h11 states 10..69 per label x saved offsets 0/50/150 (t_open, +50, +150). Per (state, offset): clean (no noise) + DART sigma 0.1
# (no noise in open:insert/take:insert, as collect42.sh) seeds 1,2; if fewer than 2 DART successes, refill with seeds 3,4,5 up to 2.
# Same expert flags as stage 0 (h11_run.sh FS, incl. --widen-deg 92). Out: results/k42/h11/S1/<variant>/off<off>/<lab>/state<k>.*
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
O=results/k42; export O; P=${P:-10}
FLAGS="--place gentle --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --stall-exit --stall-phases open:retreat --widen-deg 92"
export FLAGS
one() {  # variant label state offset
  v=$1; lab=$2; k=$3; off=$4
  mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); bd=$([ $lab = upper ] && echo 0.012 || echo -0.005)
  ds=$O/h11/H/gt/$lab/state${k}_ho_dstates.npz; [ -f $ds ] || return 0
  idx=$(python -c "import numpy as np; o=list(np.load('$ds')['offsets']); print(o.index($off) if $off in o else -1)")
  [ "$idx" -ge 0 ] || return 0
  extra=""; [ "$v" != clean ] && extra="--dart 0.1 --dart-seed ${v#dart} --dart-skip open:insert,take:insert"
  out=$O/h11/S1/$v/off$off/$lab; mkdir -p $out; [ -f $out/state$k.json ] && return 0
  OCC_MW=$mw python scripts/scripted_expert.py --init $O/states/h11/$lab.npz --state $k --bar-dy $bd $FLAGS $extra \
    --from-state $ds --from-idx $idx --tag "" --record --out $out > $O/logs/h11s1_${v}_off${off}_${lab}_s$k.log 2>&1 \
    || touch $out/state$k.crash
  return 0
}
ok() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['summary']['env_done'])" $1 2>/dev/null; }
export -f one ok
jobs() { for lab in lower upper; do for k in $(seq 10 69); do for off in 0 50 150; do echo "$lab $k $off"; done; done; done; }
for v in clean dart1 dart2; do jobs | while read l k o; do echo "$v $l $k $o"; done; done | xargs -P $P -L 1 bash -c 'one "$0" "$1" "$2" "$3"'
for v in dart3 dart4 dart5; do
  jobs | while read l k o; do n=0; for w in dart1 dart2 dart3 dart4 dart5; do
      [ "$(ok $O/h11/S1/$w/off$o/$l/state$k.json)" = True ] && n=$((n+1)); done
    [ $n -lt 2 ] && echo "$v $l $k $o"; done | xargs -r -P $P -L 1 bash -c 'one "$0" "$1" "$2" "$3"'
done
echo DONE > $O/h11/S1_collect.done
