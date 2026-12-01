#!/usr/bin/env bash
# PREREG (35) stage 1 (Hinton CPU): wait for the init-state builders, merge + split (even index -> demo, odd -> eval),
# then record settle_contact demos on demo states, 10 in parallel, until all demo states are done.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
while pgrep -f "build_init_states.py --n 1000" >/dev/null; do sleep 30; done
python - <<'PY'
import numpy as np, glob, json
S, seeds = [], []
for k in range(12):
    f = f"results/init35/p{k}/init_states.npz"
    try:
        z = np.load(f); ck = json.load(open(f.replace("init_states.npz", "init_checks.json")))
        ps = [c["seed"] for c in ck["checks"] if c["pass"]]; assert len(ps) == len(z["states"])
        S += list(z["states"]); seeds += ps
    except FileNotFoundError: pass
o = np.argsort(seeds); S = np.array(S)[o]; seeds = np.array(seeds)[o]
np.savez_compressed("results/init35/demo_states.npz", states=S[0::2], seeds=seeds[0::2])
np.savez_compressed("results/init35/eval_states.npz", states=S[1::2], seeds=seeds[1::2])
json.dump(dict(total=len(S), demo=len(S[0::2]), eval=len(S[1::2])), open("results/init35/split.json", "w"))
print(len(S), len(S[0::2]), len(S[1::2]))
PY
rm -f results/demo35/collect.done
N=$(python -c "import numpy as np;print(len(np.load('results/init35/demo_states.npz')['states']))")
seq 0 $((N-1)) | xargs -P 10 -I{} bash -c 'MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 python scripts/scripted_expert.py --init results/init35/demo_states.npz --state {} --place settle_contact --save-every 1000 --res 256 --record --out results/demo35 > results/logs/demo35_{}.log 2>&1'
echo DONE > results/demo35/collect.done
