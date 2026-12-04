#!/usr/bin/env bash
# PREREG (42) addendum 8 item 1: fresh hidden states for T2-2step (lower 9300-9499, upper 9500-9699), 10-seed blocks,
# every seed tried; then merge (first 50 by seed), render closed images, record the opened frames, build items_fresh.json.
set -o pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_VISIBLE=0
O=results/k42; export O
die() { echo "BUILD_F STOP: $*" | tee -a $O/build_f.err; exit 1; }
jobf() { lab=$1; s=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); out=$O/init/fresh/$lab/s$s
  [ -f $out/done ] && return 0
  OCC_MW=$mw python scripts/build_init_states.py --n 10 --max-tries 10 --seed-start $s --out $out > $O/logs/buildf_${lab}_$s.log 2>&1 && touch $out/done; }
export -f jobf
{ for s in $(seq 9300 10 9490); do echo "lower $s"; done; for s in $(seq 9500 10 9690); do echo "upper $s"; done; } | xargs -P 10 -L 1 bash -c 'jobf "$0" "$1"'
python - <<'PY' || die "merge failed"
import numpy as np, glob, os, json, sys
O = os.environ["O"]; rep = {}
for lab, lo in [("lower", 9300), ("upper", 9500)]:
    st, sd, tried = [], [], []
    for d in sorted(glob.glob(f"{O}/init/fresh/{lab}/s*/")):
        if not os.path.exists(d + "done"):
            sys.exit(f"job without done: {d}")
        ck = json.load(open(d + "init_checks.json")); z = np.load(d + "init_states.npz")
        ps = [c["seed"] for c in ck["checks"] if c["pass"]]
        assert len(ps) == len(z["states"]) and list(z["seeds"]) == ps, d
        tried += [c["seed"] for c in ck["checks"]]; st += list(z["states"]); sd += ps
    assert all(lo <= s < lo + 200 for s in tried) and len(set(tried)) == 200, (lab, len(set(tried)))
    order = np.argsort(sd)[:50]
    os.makedirs(f"{O}/states/fresh", exist_ok=True)
    np.savez_compressed(f"{O}/states/fresh/{lab}.npz", states=np.array(st)[order], seeds=np.array(sd)[order])
    rep[lab] = dict(passing=len(sd), used=int(len(order)))
json.dump(rep, open(f"{O}/states/fresh_counts.json", "w"), indent=1); print(rep)
PY
for lab in lower upper; do echo "fresh $lab"; done | xargs -P 2 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed > $O/logs/render_$0_$1.log 2>&1' || die "render"
source <(sed -n '/^open1() {/,/^}/p' $O/stage2.sh); export -f open1
for lab in lower upper; do n=$(python -c "import numpy as np;print(len(np.load('$O/states/fresh/$lab.npz')['seeds']))")
  for k in $(seq 0 $((n-1))); do for kind in present absent; do echo "fresh $lab $k $kind"; done; done; done \
  | xargs -P 16 -n 4 bash -c 'open1 "$0" "$1" "$2" "$3"'
python main/k42_items.py --root $O --split fresh > $O/logs/items_fresh.log 2>&1 || die "items"
echo DONE > $O/build_f.done
