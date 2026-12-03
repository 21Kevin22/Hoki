#!/usr/bin/env bash
# PREREG (42) addendum 4: 12/7 gate. Dev init states (new stacked layout, porcelain at x~0.27) for both microwaves,
# then the scripted expert on the first 10 dev states of each. Dev seeds: lower 1000+, upper 2000+ (eval states must use other seeds).
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
O=results/gate42; mkdir -p $O/logs
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw
# 1) build: 5 builders per microwave, 2 states each, disjoint seed ranges
for mw in microwave_1 microwave_2; do
  base=$([ $mw = microwave_1 ] && echo 1000 || echo 2000)
  for b in 0 1 2 3 4; do
    [ -f $O/init/$mw/b$b/init_states.npz ] && continue
    echo "$mw $b $((base + b*20))"
  done
done | xargs -P 10 -L 1 bash -c 'OCC_MW=$0 python scripts/build_init_states.py --n 2 --max-tries 20 --seed-start $2 --out '$O'/init/$0/b$1 > '$O'/logs/build_$0_b$1.log 2>&1'
# 2) list first 10 kept states per microwave
python - <<PY
import numpy as np, os, json
O="$O"; out={}
for mw in ["microwave_1","microwave_2"]:
    L=[]
    for b in range(5):
        f=f"{O}/init/{mw}/b{b}/init_states.npz"
        if not os.path.exists(f): continue
        n=len(np.load(f,allow_pickle=True)["states"])
        L += [(b,i) for i in range(n)]
    out[mw]=L[:10]
json.dump(out,open(f"{O}/dev_list.json","w"))
with open(f"{O}/jobs.txt","w") as fh:
    for mw,L in out.items():
        for b,i in L: fh.write(f"{mw} {b} {i}\n")
print({k:len(v) for k,v in out.items()})
PY
# 3) expert on each (upper: --bar-dy 0.012, lower: default -0.005), as fixed in addendum 4
xargs -P 10 -L 1 bash -c 'bd=$([ $0 = microwave_2 ] && echo 0.012 || echo -0.005); [ -f '$O'/logs/ex_$0_b$1_s$2.log ] && exit 0; OCC_MW=$0 python scripts/scripted_expert.py --init '$O'/init/$0/b$1/init_states.npz --state $2 --place gentle --bar-dy $bd --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 128 --stall-exit --stall-phases open:retreat --out '$O'/ex/$0_b$1 > '$O'/logs/ex_$0_b$1_s$2.log 2>&1' < $O/jobs.txt
echo DONE > $O/gate.done
