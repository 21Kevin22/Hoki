#!/usr/bin/env bash
# PREREG (42) addendum 10 item 2: new hidden states for the hand-over test (lower 11200-11399, upper 11700-11899),
# 10-seed blocks, every seed tried; merge (first 20 passing by seed); render the closed images (same renderer as add. 7).
set -o pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_VISIBLE=0
O=results/k42; export O
die() { echo "BUILD10 STOP: $*" | tee -a $O/build10.err; exit 1; }
job10() { lab=$1; s=$2; mw=$([ $lab = lower ] && echo microwave_1 || echo microwave_2); out=$O/init/h10/$lab/s$s
  [ -f $out/done ] && return 0
  OCC_MW=$mw python scripts/build_init_states.py --n 10 --max-tries 10 --seed-start $s --out $out > $O/logs/build10_${lab}_$s.log 2>&1 && touch $out/done; }
export -f job10
{ for s in $(seq 11200 10 11390); do echo "lower $s"; done; for s in $(seq 11700 10 11890); do echo "upper $s"; done; } | xargs -P 8 -L 1 bash -c 'job10 "$0" "$1"'
python - <<'PY' || die "merge failed"
import numpy as np, glob, os, json, sys
O = os.environ["O"]; rep = {}
for lab, lo in [("lower", 11200), ("upper", 11700)]:
    st, sd, tried = [], [], []
    for d in sorted(glob.glob(f"{O}/init/h10/{lab}/s*/")):
        if not os.path.exists(d + "done"):
            sys.exit(f"job without done: {d}")
        ck = json.load(open(d + "init_checks.json")); z = np.load(d + "init_states.npz")
        ps = [c["seed"] for c in ck["checks"] if c["pass"]]
        assert len(ps) == len(z["states"]) and list(z["seeds"]) == ps, d
        tried += [c["seed"] for c in ck["checks"]]; st += list(z["states"]); sd += ps
    assert all(lo <= s < lo + 200 for s in tried) and len(set(tried)) == 200, (lab, len(set(tried)))
    order = np.argsort(sd)[:20]
    os.makedirs(f"{O}/states/h10", exist_ok=True)
    np.savez_compressed(f"{O}/states/h10/{lab}.npz", states=np.array(st)[order], seeds=np.array(sd)[order])
    rep[lab] = dict(passing=len(sd), used=int(len(order)))
json.dump(rep, open(f"{O}/states/h10_counts.json", "w"), indent=1); print(rep)
PY
for lab in lower upper; do echo "h10 $lab"; done | xargs -P 2 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed > $O/logs/render_$0_$1.log 2>&1' || die "render"
echo DONE > $O/build10.done
# extras (depth_raw, world2pix, body masks) for the points, as build9x.sh
for lab in lower upper; do echo "h10 $lab"; done | xargs -P 2 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed --extras-only > $O/logs/extras_$0_$1.log 2>&1' || die "extras"
n=$(ls $O/img/h10/closed/*_extras.npz | wc -l); [ "$n" = 40 ] || die "$n extras (want 40)"
echo DONE > $O/build10x.done
