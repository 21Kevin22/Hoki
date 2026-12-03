#!/usr/bin/env bash
# PREREG (41) demos (Hinton CPU): selected50 states x {clean, dart1..3} with --stall-exit; refill failed DART with seeds 4,5.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
O=results/demo41; mkdir -p $O results/logs/demo41; rm -f $O/collect.done
IDS=$(tr ',' ' ' < results/demo35/selected50.txt)
one() {  # $1 state, $2 variant
  k=$1; v=$2; extra=""; [ "$v" != clean ] && extra="--dart 0.1 --dart-seed ${v#dart}"
  [ -f $O/$v/state${k}.json ] && return
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 python scripts/scripted_expert.py --init results/init35/demo_states.npz \
    --state $k --place settle_contact --limit --save-every 1000 --res 256 --record --stall-exit $extra --out $O/$v \
    > results/logs/demo41/${v}_$k.log 2>&1
}
export -f one; export O
for k in $IDS; do for v in clean dart1 dart2 dart3; do echo "$k $v"; done; done | xargs -P 10 -n 2 bash -c 'one "$0" "$1"'
ok() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['summary']['success'])" $1 2>/dev/null; }
for k in $IDS; do
  n=0; for v in dart1 dart2 dart3; do [ "$(ok $O/$v/state$k.json)" = True ] && n=$((n+1)); done
  for v in dart4 dart5; do [ $n -ge 3 ] && break; one $k $v; [ "$(ok $O/$v/state$k.json)" = True ] && n=$((n+1)); done
done
echo DONE > $O/collect.done
