#!/usr/bin/env bash
# PREREG (42) addendum 6, stage 2 (Hinton CPU): check the builds, refill short splits from the unused part of the
# preregistered seed range, merge (first N by seed), render closed images (256 px), and record the opened frames with
# the scripted expert in OCC_OPEN_ONLY mode (present = open the mug's microwave, absent = open the other one).
# Stops (exit 1) if any build job did not finish or a split cannot reach its preregistered count. No Qwen / DINO here.
set -o pipefail
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
O=results/k42; export O
die() { echo "STAGE2 STOP: $*" | tee -a $O/stage2.err; exit 1; }

# 1. every first-pass build job must have finished (done file written only on exit 0)
python - <<'PY' || die "build jobs missing"
import os, sys
O = os.environ["O"]
jobs = [("dev", l, b + i * 20) for l, b in [("lower", 8000), ("upper", 8100), ("visible", 8200)] for i in range(2)]
jobs += [("test", l, b + i * 20) for l, b in [("lower", 8500), ("upper", 8600)] for i in range(5)]
jobs += [("test", "visible", 8700 + i * 10) for i in range(10)]
miss = [j for j in jobs if not os.path.exists(f"{O}/init/{j[0]}/{j[1]}/s{j[2]}/done")]
print("missing build jobs:", miss) if miss else print("all", len(jobs), "build jobs done")
sys.exit(1 if miss else 0)
PY

# 2. merge; seeds come from init_checks.json (passed checks, in kept order) so files saved without `seeds` still work
merge() { python - <<'PY'
import numpy as np, glob, os, json, sys
O = os.environ["O"]
N = {("dev", "lower"): 10, ("dev", "upper"): 10, ("dev", "visible"): 10,
     ("test", "lower"): 25, ("test", "upper"): 25, ("test", "visible"): 50}
RANGE = {("dev", "lower"): 8000, ("dev", "upper"): 8100, ("dev", "visible"): 8200,
         ("test", "lower"): 8500, ("test", "upper"): 8600, ("test", "visible"): 8700}
rep, short = {}, []
for (sp, lab), n in N.items():
    st, sd, used_seeds = [], [], []
    for d in glob.glob(f"{O}/init/{sp}/{lab}/[sr]*/"):
        if not os.path.exists(d + "done"):
            sys.exit(f"build dir without done (crashed or running): {d}")
        ck = json.load(open(d + "init_checks.json"))
        z = np.load(d + "init_states.npz")
        ps = [c["seed"] for c in ck["checks"] if c["pass"]]
        assert len(ps) == len(z["states"]), d
        if "seeds" in z.files:
            assert list(z["seeds"]) == ps, d
        st += list(z["states"]); sd += ps; used_seeds += [c["seed"] for c in ck["checks"]]
    lo = RANGE[(sp, lab)]
    assert all(lo <= s < lo + 100 for s in used_seeds), (sp, lab, "seed outside the preregistered range")
    order = np.argsort(sd)[:n]
    os.makedirs(f"{O}/states/{sp}", exist_ok=True)
    np.savez_compressed(f"{O}/states/{sp}/{lab}.npz", states=np.array(st)[order], seeds=np.array(sd)[order])
    tried = set(used_seeds)
    free = [x for x in range(lo, lo + 100) if x not in tried]
    rep[f"{sp}/{lab}"] = dict(wanted=n, built=len(st), used=int(len(order)), tried=len(tried), free_seeds=len(free))
    if len(order) < n:
        gaps, g = [], []
        for x in free:                                   # contiguous runs of untried seeds (gaps between/after blocks)
            if g and x != g[-1] + 1:
                gaps.append(g); g = []
            g.append(x)
        if g:
            gaps.append(g)
        short += [f"{sp} {lab} {gg[0]} {len(gg)}" for gg in gaps] or [f"{sp} {lab} -1 0"]
json.dump(rep, open(f"{O}/states/counts.json", "w"), indent=1)
print(json.dumps(rep), file=sys.stderr)
open(f"{O}/states/short.txt", "w").write("".join(s + "\n" for s in short))
PY
}
merge || die "merge failed"
# 3. refill short splits: try EVERY untried seed of their own preregistered range (each gap = one job, run in parallel),
#    then merge again (first N by seed among all passing seeds tried). Never outside the range.
if [ -s $O/states/short.txt ]; then
  refill() {  # split label seed_start tries
    sp=$1; lab=$2; s=$3; t=$4; [ "$t" -le 0 ] && return 0
    case $lab in lower) mw=microwave_1; vis=0;; upper) mw=microwave_2; vis=0;; visible) mw=microwave_1; vis=1;; esac
    out=$O/init/$sp/$lab/r$s; [ -f $out/done ] && return 0
    OCC_MW=$mw OCC_VISIBLE=$vis python scripts/build_init_states.py --n $t --max-tries $t --seed-start $s --out $out \
      > $O/logs/build_${sp}_${lab}_r${s}.log 2>&1 && touch $out/done
  }
  export -f refill
  xargs -P 13 -L 1 bash -c 'refill "$0" "$1" "$2" "$3"' < $O/states/short.txt
  merge || die "merge failed"
  [ -s $O/states/short.txt ] && die "split(s) short of the preregistered count after trying every seed in range: $(cut -d' ' -f1,2 $O/states/short.txt | sort -u | tr '\n' ';')"
fi

# 4. closed images
for sp in dev test; do for lab in lower upper visible; do echo "$sp $lab"; done; done | xargs -P 6 -L 1 bash -c \
  'python main/render_k42.py --states $O/states/$0/$1.npz --label $1 --res 256 --out $O/img/$0/closed > $O/logs/render_$0_$1.log 2>&1' \
  || die "render failed"

# 5. opened frames
open1() {  # split label state kind(present|absent)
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
  return 0   # a crash leaves no seed file; k42_items.py reports it as missing
}
export -f open1
for sp in dev test; do for lab in lower upper; do n=$(python -c "import numpy as np;print(len(np.load('$O/states/$sp/$lab.npz')['states']))")
  for k in $(seq 0 $((n-1))); do for kind in present absent; do echo "$sp $lab $k $kind"; done; done; done; done \
  | xargs -P 16 -n 4 bash -c 'open1 "$0" "$1" "$2" "$3"'
echo DONE > $O/stage2.done
