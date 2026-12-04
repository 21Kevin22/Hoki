#!/usr/bin/env bash
# PREREG (42) addendum 9 item 2: new hidden states for the hand-over test (lower 11000-11199, upper 11500-11699),
# 10-seed blocks, every seed tried; merge (first 20 passing by seed); render the closed images (same renderer as add. 7).
set -o pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_VISIBLE=0
O=results/k42; export O
die() { echo "BUILD9 STOP: $*" | tee -a $O/build9.err; exit 1; }
job9() { lab=$1; s=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); out=$O/init/h9/$lab/s$s
  [ -f $out/done ] && return 0
  OCC_MW=$mw python scripts/build_init_states.py --n 10 --max-tries 10 --seed-start $s --out $out > $O/logs/build9_${lab}_$s.log 2>&1 && touch $out/done; }
export -f job9
{ for s in $(seq 11000 10 11190); do echo "lower $s"; done; for s in $(seq 11500 10 11690); do echo "upper $s"; done; } | xargs -P 8 -L 1 bash -c 'job9 "$0" "$1"'
python - <<'PY' || die "merge failed"
import numpy as np, glob, os, json, sys
O = os.environ["O"]; rep = {}
for lab, lo in [("lower", 11000), ("upper", 11500)]:
    st, sd, tried = [], [], []
    for d in sorted(glob.glob(f"{O}/init/h9/{lab}/s*/")):
        if not os.path.exists(d + "done"):
            sys.exit(f"job without done: {d}")
        ck = json.load(open(d + "init_checks.json")); z = np.load(d + "init_states.npz")
        ps = [c["seed"] for c in ck["checks"] if c["pass"]]
        assert len(ps) == len(z["states"]) and list(z["seeds"]) == ps, d
        tried += [c["seed"] for c in ck["checks"]]; st += list(z["states"]); sd += ps
    assert all(lo <= s < lo + 200 for s in tried) and len(set(tried)) == 200, (lab, len(set(tried)))
    order = np.argsort(sd)[:20]
    os.makedirs(f"{O}/states/h9", exist_ok=True)
    np.savez_compressed(f"{O}/states/h9/{lab}.npz", states=np.array(st)[order], seeds=np.array(sd)[order])
    rep[lab] = dict(passing=len(sd), used=int(len(order)))
json.dump(rep, open(f"{O}/states/h9_counts.json", "w"), indent=1); print(rep)
PY
for lab in lower upper; do echo "h9 $lab"; done | xargs -P 2 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed > $O/logs/render_$0_$1.log 2>&1' || die "render"
echo DONE > $O/build9.done
