#!/usr/bin/env bash
# PREREG (42) + addendum 4: training demos for the stacked two-microwave scene (Hinton CPU).
# Demo init states: 60 per microwave (seeds lower 3000+, upper 4000+; dev = 1000+/2000+, eval must use other seeds).
# Per state: clean (stall exit only in open:retreat) + DART sigma 0.1 (no noise in open:insert/take:insert) seeds 1-3,
# refilled with seeds 4,5 up to 3 successful DART demos. Same flags as gate42 (place gentle; bar-dy upper 0.012 / lower -0.005).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
O=results/demo42; mkdir -p $O/logs; rm -f $O/collect.done
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw O
for mw in microwave_1 microwave_2; do base=$([ $mw = microwave_1 ] && echo 3000 || echo 4000)
  for b in 0 1 2 3 4 5; do [ -f $O/init/$mw/b$b/init_states.npz ] || echo "$mw $b $((base + b*40))"; done
done | xargs -P 12 -L 1 bash -c 'OCC_MW=$0 python scripts/build_init_states.py --n 10 --max-tries 40 --seed-start $2 --out $O/init/$0/b$1 > $O/logs/build_$0_b$1.log 2>&1'
python - <<'PY'
import numpy as np, os
O=os.environ["O"]
with open(f"{O}/states.txt","w") as fh:
    for mw in ["microwave_1","microwave_2"]:
        for b in range(6):
            f=f"{O}/init/{mw}/b{b}/init_states.npz"
            if os.path.exists(f):
                for i in range(len(np.load(f)["states"])): fh.write(f"{mw} {b} {i}\n")
PY
one() {  # $1 variant, $2 mw, $3 builder, $4 state
  v=$1; mw=$2; b=$3; k=$4; bd=$([ $mw = microwave_2 ] && echo 0.012 || echo -0.005); extra=""
  [ "$v" != clean ] && extra="--dart 0.1 --dart-seed ${v#dart} --dart-skip open:insert,take:insert"
  out=$O/$v/${mw}_b$b; [ -f $out/state$k.json ] && return
  OCC_MW=$mw python scripts/scripted_expert.py --init $O/init/$mw/b$b/init_states.npz --state $k --place gentle --bar-dy $bd \
    --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --record --stall-exit --stall-phases open:retreat $extra \
    --out $out > $O/logs/${v}_${mw}_b${b}_s$k.log 2>&1
}
ok() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['summary']['success'])" $1 2>/dev/null; }
export -f one ok
for v in clean dart1 dart2 dart3; do while read mw b k; do echo "$v $mw $b $k"; done < $O/states.txt; done | xargs -P 16 -n 4 bash -c 'one "$0" "$1" "$2" "$3"'
for v in dart4 dart5; do
  while read mw b k; do n=0; for w in dart1 dart2 dart3 dart4 dart5; do [ "$(ok $O/$w/${mw}_b$b/state$k.json)" = True ] && n=$((n+1)); done
    [ $n -lt 3 ] && echo "$v $mw $b $k"; done < $O/states.txt | xargs -r -P 16 -n 4 bash -c 'one "$0" "$1" "$2" "$3"'
done
echo DONE > $O/collect.done
