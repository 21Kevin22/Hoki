import os, sys, json, numpy as np
ND="/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden"; os.chdir(ND); sys.path.insert(0, ND+"/scripts")
lab=sys.argv[1]; os.environ["OCC_MW"]="microwave_1" if lab=="lower" else "microwave_2"
import scripted_expert12 as se
from build_init_states import make_env, DOOR_JOINT
env=make_env(res=64,horizon=4000); env.seed(0); env.reset(); d=env.sim.data._data; OBJ=se.OBJ
def pose(s):
    env.sim.set_state_from_flattened(s); env.sim.forward()
    return d.site("gripper0_grip_site").xpos.copy(), d.body(f"{OBJ}_main").xpos.copy()
for k in [int(x) for x in sys.argv[2:]]:
    J=json.load(open(f"results/k42/h12/sel_jointP/{lab}/state{k}.json")); L=J["log"]; j0=J["summary"]["phases"]["join_idx"]
    run=np.load(f"results/k42/h12/sel_jointP/{lab}/state{k}_traj.npz"); ref=np.load(f"results/k42/h12/ref/{lab}/state{k}_traj.npz")
    RP=[str(p) for p in ref["phases"]]; S=run["states"]
    # track phase: run steps whose phase is a reference phase name; align run step t with ref index j0+1+(t-t0)
    t0=next(i for i,x in enumerate(L) if not x["phase"].startswith("rewind")); 
    out={}
    for t in range(t0,len(L),3):
        i=min(j0+(t-t0),len(ref["states"])-1)
        e,m=pose(S[t]); er,mr=pose(ref["states"][i])
        ph=L[t]["phase"]; o=out.setdefault(ph,[0,0,0]); o[0]=max(o[0],np.linalg.norm(e-er)); o[1]=max(o[1],np.linalg.norm(m-mr)); o[2]=L[t]["door_deg"]
    print(lab,k,"join",j0,"t0",t0)
    for ph,(ee,mm,dd) in out.items(): print("   %-22s eef_err_max %.3f  mug_err_max %.3f door_end %.0f"%(ph,ee,mm,dd))
