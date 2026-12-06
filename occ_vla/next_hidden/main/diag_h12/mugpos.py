import os, sys, json, numpy as np
ND="/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden"; os.chdir(ND); sys.path.insert(0, ND+"/scripts")
lab=sys.argv[1]; os.environ["OCC_MW"]="microwave_1" if lab=="lower" else "microwave_2"
import scripted_expert12 as se
from build_init_states import make_env
from libero.libero.envs.predicates import eval_predicate_fn
env=make_env(res=64,horizon=4000); env.seed(0); env.reset()
d=env.sim.data._data
OBJ,PLATE=se.OBJ,se.PLATE
def info(s):
    env.sim.set_state_from_flattened(s); env.sim.forward()
    st=env.env.object_states_dict
    m=d.body(f"{OBJ}_main").xpos.copy(); p=d.body(f"{PLATE}_main").xpos.copy()
    R=d.body(f"{OBJ}_main").xmat.reshape(3,3); tilt=np.degrees(np.arccos(np.clip(R[2,2],-1,1)))
    return dict(xy=round(float(np.linalg.norm(m[:2]-p[:2])),3), dz=round(float(m[2]-p[2]),3), tilt=round(float(tilt),1),
                on=bool(eval_predicate_fn("on",st[OBJ],st[PLATE])), touch=bool(st[PLATE].check_contact(st[OBJ])),
                mug=np.round(m,3).tolist(), plate=np.round(p,3).tolist())
for k in [int(x) for x in sys.argv[2:]]:
    run=np.load(f"results/k42/h12/sel_jointP/{lab}/state{k}_traj.npz"); ref=np.load(f"results/k42/h12/ref/{lab}/state{k}_traj.npz")
    S=run["states"]; i_on=None
    for i in range(0,len(S),5):
        if info(S[i])["on"]: i_on=i if i_on is None else i_on
    print(lab,k,"RUN",info(S[-1]),"first_on",i_on,"n",len(S)); print("   REF",info(ref["states"][-1]))
