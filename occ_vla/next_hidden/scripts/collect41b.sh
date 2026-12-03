#!/usr/bin/env bash
# PREREG (41) revised demos (Hinton CPU): selected50 x clean (stall exit only in open:retreat) and DART sigma 0.1
# (no noise in open:insert / take:insert), seeds 1-3, refilled with seeds 4,5 until 3 successful DART demos per state.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
O=results/demo41; mkdir -p $O results/logs/demo41; rm -f $O/collect.done
one() {  # $1 = variant, $2 = state
  v=$1; k=$2; extra=""; [ "$v" != clean ] && extra="--dart 0.1 --dart-seed ${v#dart} --dart-skip open:insert,take:insert"
  [ -f $O/$v/state${k}.json ] && return
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 python scripts/scripted_expert.py --init results/init35/demo_states.npz \
    --state $k --place settle_contact --limit --save-every 1000 --res 256 --record --stall-exit --stall-phases open:retreat $extra \
    --out $O/$v > results/logs/demo41/${v}_$k.log 2>&1
}
export -f one; export O
IDS=$(tr ',' ' ' < results/demo35/selected50.txt)
for v in clean dart1 dart2 dart3; do for k in $IDS; do echo "$v $k"; done; done | xargs -P 16 -n 2 bash -c 'one "$0" "$1"'
ok() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['summary']['success'])" $1 2>/dev/null; }
for v in dart4 dart5; do
  for k in $IDS; do n=0; for w in dart1 dart2 dart3 dart4 dart5; do [ "$(ok $O/$w/state$k.json)" = True ] && n=$((n+1)); done; [ $n -lt 3 ] && echo "$v $k"; done | xargs -r -P 16 -n 2 bash -c 'one "$0" "$1"'
done
echo DONE > $O/collect.done
