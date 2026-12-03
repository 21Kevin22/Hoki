#!/usr/bin/env bash
# PREREG (42) addendum 2 item 5: visible-mug demos (mug on the table, both microwaves shut, OCC_VISIBLE=1), clean only.
# 25 states (seeds 7000+; visible-control eval states must use other seeds), first 20 successful demos go into training.
cd /home/ubuntu/slocal1/Hoki/occ_vla/next_hidden
source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
O=results/demo42vis; mkdir -p $O/logs; rm -f $O/collect.done
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=2 OCC_SCENE=2mw OCC_VISIBLE=1 OCC_MW=microwave_1 O
for b in 0 1 2 3 4; do [ -f $O/init/b$b/init_states.npz ] || echo "$b $((7000 + b*20))"; done | \
  xargs -P 5 -L 1 bash -c 'python scripts/build_init_states.py --n 5 --max-tries 20 --seed-start $1 --out $O/init/b$0 > $O/logs/build_b$0.log 2>&1'
python -c "
import numpy as np, os
O=os.environ['O']
with open(O+'/states.txt','w') as f:
    for b in range(5):
        p=f'{O}/init/b{b}/init_states.npz'
        if os.path.exists(p):
            for i in range(len(np.load(p)['states'])): f.write(f'{b} {i}\n')"
xargs -P 8 -L 1 bash -c '[ -f $O/clean/b$0/state$1.json ] || python scripts/scripted_expert.py --init $O/init/b$0/init_states.npz --state $1 --place gentle --stall-window 4 --around-rot-tol 1.0 --limit --save-every 1000 --res 256 --record --stall-exit --stall-phases open:retreat --out $O/clean/b$0 > $O/logs/clean_b$0_s$1.log 2>&1' < $O/states.txt
echo DONE > $O/collect.done
