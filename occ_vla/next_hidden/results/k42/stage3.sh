#!/usr/bin/env bash
# PREREG (42) addendum 7 (Hinton CPU): after stage2 and build_x finish
#  1. extend test hidden states to 50/50 (existing 25 + seeds 8900-9099 lower / 9100-9299 upper; first 50 by seed)
#  2. render closed images (test lower/upper, all 50; deterministic, so states 0-24 are re-rendered identically)
#  3. extras (body masks, depth, camera) for dev + test hidden closed images
#  4. opened frames for the new test states (same open1 as stage2; existing ones are skipped by their seed file)
#  5. items_dev.json / items_test.json
set -o pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
O=results/k42; export O
die() { echo "STAGE3 STOP: $*" | tee -a $O/stage3.err; exit 1; }
while [ ! -f $O/stage2.done ] || [ ! -f $O/build_x.done ]; do [ -s $O/stage2.err ] && die "stage2 stopped"; sleep 60; done

python - <<'PY' || die "extend failed"
import numpy as np, glob, os, json, sys
O = os.environ["O"]; rep = {}
for lab, lo in [("lower", 8900), ("upper", 9100)]:
    old = np.load(f"{O}/states/test/{lab}.npz"); assert len(old["states"]) == 25
    st, sd, tried = list(old["states"]), list(old["seeds"]), []
    for d in sorted(glob.glob(f"{O}/init/testx/{lab}/s*/")):
        if not os.path.exists(d + "done"):
            sys.exit(f"build_x job without done: {d}")
        ck = json.load(open(d + "init_checks.json")); z = np.load(d + "init_states.npz")
        ps = [c["seed"] for c in ck["checks"] if c["pass"]]
        assert len(ps) == len(z["states"]) and list(z["seeds"]) == ps, d
        tried += [c["seed"] for c in ck["checks"]]; st += list(z["states"]); sd += ps
    assert all(lo <= s < lo + 200 for s in tried) and len(set(tried)) == 200, (lab, len(set(tried)))
    order = np.argsort(sd)[:50]
    assert list(order[:25]) == list(range(25))           # the existing 25 keep their index
    if len(order) < 50:
        sys.exit(f"test {lab}: only {len(order)} states after all seeds")
    os.rename(f"{O}/states/test/{lab}.npz", f"{O}/states/test/{lab}_25.npz")
    np.savez_compressed(f"{O}/states/test/{lab}.npz", states=np.array(st)[order], seeds=np.array(sd)[order])
    rep[lab] = dict(passing=len(sd), used=50, new_passing=len(sd) - 25)
json.dump(rep, open(f"{O}/states/extend_test.json", "w"), indent=1); print(rep)
PY

for lab in lower upper; do echo "test $lab"; done | xargs -P 2 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed > $O/logs/render3_$0_$1.log 2>&1' \
  || die "render failed"
for sp in dev test; do for lab in lower upper; do echo "$sp $lab"; done; done | xargs -P 4 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed --extras-only > $O/logs/extras_$0_$1.log 2>&1' \
  || die "extras failed"

open1() {  # identical to stage2.sh
  sp=$1; lab=$2; k=$3; kind=$4
  if [ $lab = lower ]; then mug=microwave_1; other=microwave_2; else mug=microwave_2; other=microwave_1; fi
  mw=$([ $kind = present ] && echo $mug || echo $other); bd=$([ $mw = microwave_2 ] && echo 0.012 || echo -0.005)
  out=$O/open/$sp/$lab/$kind
  seed=$(python -c "import numpy as np;print(int(np.load('$O/states/$sp/$lab.npz')['seeds'][$k]))")
  [ -f $out/state$k.json ] && [ -f $out/state${k}_demo.npz ] && [ "$(cat $out/state$k.seed 2>/dev/null)" = "$seed" ] && return 0
  rm -f $out/state$k.json $out/state${k}_demo.npz $out/state$k.seed
  OCC_MW=$mw OCC_OPEN_ONLY=1 python scripts/scripted_expert.py --init $O/states/$sp/$lab.npz --state $k --place gentle --bar-dy $bd \
    --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --record --stall-exit --stall-phases open:retreat \
    --out $out > $O/logs/open_${sp}_${lab}_${kind}_s$k.log 2>&1 \
    && [ -f $out/state${k}_demo.npz ] && echo $seed > $out/state$k.seed
  return 0
}
export -f open1
for lab in lower upper; do for k in $(seq 0 49); do for kind in present absent; do echo "test $lab $k $kind"; done; done; done \
  | xargs -P 16 -n 4 bash -c 'open1 "$0" "$1" "$2" "$3"'
for sp in dev test; do python main/k42_items.py --root $O --split $sp > $O/logs/items_$sp.log 2>&1 || die "items $sp"; done
echo DONE > $O/stage3.done
