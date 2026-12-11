"""Descriptive only: does C0's first gripper close (dev16_c0 runs) happen at the GT target? object positions from step-20 seg npz."""
import sys, json, glob, os
import numpy as np
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main")
from rgt59 import classify, type_key, WS
S="/tmp/claude-1000/s/728321327994/scratchpad/"
GT=json.load(open("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/k59/gt59.json"))["table"]
D1={r["stem"]:r for r in json.load(open("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/k59/d1_prompt0.json"))["states"]} \
    if "states" in json.load(open("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/k59/d1_prompt0.json")) else {}
rows=[]
for f in sorted(glob.glob(S+"c0dev/*.npz")):
    stem=os.path.basename(f)[:-4]; d=np.load(f); u=d["u"]; eef=d["eef"]
    j=json.load(open(f[:-4]+".json"))
    sg=np.load(S+f"step20_dev/{stem}_seg.npz", allow_pickle=True)
    names, broot, bx = sg["body_name"], sg["body_root"], sg["body_xpos"]
    objs={str(names[b]).rsplit("_main",1)[0]: bx[b] for b in range(len(names)) if broot[b]==b and b!=0
          and not classify(str(names[b]), b) and WS(bx[b])}
    gt=GT[type_key(stem)]
    K=int(os.environ.get("K","1"))
    c=u[:,6]>0                        # close command (the policy's own output)
    g=np.array([c[t:t+K].all() for t in range(len(c))])   # close command held for K steps
    closes=[t for t in range(len(g)) if g[t] and (t==0 or not g[t-1])]
    MODE=os.environ.get("MODE","xy")
    row=dict(stem=stem, success=j["success"], targets=gt["targets"], dests=gt["destinations"])
    def near(p, excl=()):
        k=2 if MODE=="xy" else 3
        c=sorted((float(np.linalg.norm(p[:k]-v[:k])), o) for o,v in objs.items() if o not in excl)
        return c[0] if c else (None,None)
    if closes:
        t=closes[0]; dist,o=near(eef[t]); row.update(close_t=t, close_obj=o, close_d=round(dist,3))
        opens=[s for s in range(t+1,len(c)) if not c[s] and c[s-1] and np.linalg.norm(eef[s,:2]-eef[t,:2]) > float(os.environ.get("MOVE","0.10"))]
        if opens:
            dd,od=near(eef[opens[0]], excl=(o,)); row.update(open_obj=od, open_d=round(dd,3))
    row["qwen_ok"]=D1.get(stem,{}).get("roles_ok")
    rows.append(row)
json.dump(rows, open(S+"intent/intent_rows.json","w"), indent=1)
n=len(rows); hit=[r for r in rows if r.get("close_obj") in r["targets"]]
print("episodes", n, "with a close", sum("close_obj" in r for r in rows))
print("first close nearest object == GT target:", len(hit), "/", n)
for ok in (True, False):
    rr=[r for r in rows if r["success"]==ok]; print(" success" if ok else " failed", sum(r.get("close_obj") in r["targets"] for r in rr), "/", len(rr))
print("open nearest == GT dest:", sum(r.get("open_obj") in r["dests"] for r in rows), "/", n)
print("qwen wrong states:", sum(r["qwen_ok"] is False for r in rows), "of which intent target right:",
      sum(r["qwen_ok"] is False and r.get("close_obj") in r["targets"] for r in rows))
for r in rows:
    if r.get("close_obj") not in r["targets"]: print("MISS", r["stem"], r["success"], r.get("close_obj"), r.get("close_d"), r["targets"])
