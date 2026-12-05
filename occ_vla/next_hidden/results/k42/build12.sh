#!/usr/bin/env bash
# PREREG (42) addendum 12 (states for stage 0 and stage 1): new hidden states for the hand-over test (lower 14000-14399, upper 15000-15399),
# 10-seed blocks, every seed tried; merge: first 70 passing by seed per label (10 for stage 0, next 60 for stage 1). No images (not pointed at).
set -o pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_VISIBLE=0
O=results/k42; export O
die() { echo "BUILD12 STOP: $*" | tee -a $O/build12.err; exit 1; }
job12() { lab=$1; s=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); out=$O/init/h12/$lab/s$s
  [ -f $out/done ] && return 0
  OCC_MW=$mw python scripts/build_init_states.py --n 10 --max-tries 10 --seed-start $s --out $out > $O/logs/build12_${lab}_$s.log 2>&1 && touch $out/done; }
export -f job12
for i in $(seq 0 39); do echo "lower $((14000+10*i))"; echo "upper $((15000+10*i))"; done | xargs -P 6 -L 1 bash -c 'job12 "$0" "$1"'
python - <<'PY' || die "merge failed"
import numpy as np, glob, os, json, sys
O = os.environ["O"]; rep = {}
for lab, lo in [("lower", 14000), ("upper", 15000)]:
    st, sd, tried = [], [], []
    for d in sorted(glob.glob(f"{O}/init/h12/{lab}/s*/")):
        if not os.path.exists(d + "done"):
            sys.exit(f"job without done: {d}")
        ck = json.load(open(d + "init_checks.json")); z = np.load(d + "init_states.npz")
        ps = [c["seed"] for c in ck["checks"] if c["pass"]]
        assert len(ps) == len(z["states"]) and list(z["seeds"]) == ps, d
        tried += [c["seed"] for c in ck["checks"]]; st += list(z["states"]); sd += ps
    assert all(lo <= s < lo + 400 for s in tried) and len(set(tried)) == 400, (lab, len(set(tried)))
    order = np.argsort(sd)[:70]
    os.makedirs(f"{O}/states/h12", exist_ok=True)
    np.savez_compressed(f"{O}/states/h12/{lab}.npz", states=np.array(st)[order], seeds=np.array(sd)[order])
    rep[lab] = dict(passing=len(sd), used=int(len(order)))
json.dump(rep, open(f"{O}/states/h12_counts.json", "w"), indent=1); print(rep)
PY
echo DONE > $O/build12.done
