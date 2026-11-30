"""Exploratory (not preregistered): why CQBG fails / collides on SafeLIBERO (25)."""
import json, glob, os, collections, statistics as st
class np:
    mean=staticmethod(lambda x: st.mean([float(v) for v in x]) if len(list(x)) else float("nan")); median=staticmethod(st.median)
def load(c):
    out={}
    for f in glob.glob(f"main/runs/{c}_main25/SL_*.json"):
        out[os.path.basename(f)[:-5]]=json.load(open(f))
    return out
G, Q, Z = load("CQBG"), load("CQB"), load("C0")
def cat(d):
    sl=d["collision"]["safelibero"]; s=d["success"]; c=sl["collide"]
    return ("succ" if s else ("timeout" if d["steps"]>=d["max_steps"] else "other_fail")) + ("+col" if c else "")
for nm,R in (("C0",Z),("CQB",Q),("CQBG",G)):
    print(nm, collections.Counter(cat(d) for d in R.values()))
# collisions in CQBG: holding at first collision? predicted harm?
held=pred=0; ft=[]; n=0; lowdisp=0
for k,d in G.items():
    sl=d["collision"]["safelibero"]
    if not sl["collide"]: continue
    n+=1; t=sl["first_t"]; ft.append(t)
    ev=d["filter"]["attach_events"]; h=False
    for e in ev:
        if e[0]<=t: h = e[1].startswith("attach")
    held+=h
    lowdisp += sl["max_l1_m"]<0.005
print("CQBG collisions",n,"holding at first collision",held,"max disp <5mm",lowdisp, "first_t median",np.median(ft))
# did the obstacle get predicted? use cq.harm_predicted>0
print("CQBG collided eps with harm_predicted==0:", sum(1 for d in G.values() if d["collision"]["safelibero"]["collide"] and d["cq"]["harm_predicted"]==0))
# timeouts: stalled? fenced?
to=[d for d in G.values() if not d["success"] and d["steps"]>=d["max_steps"]]
print("CQBG timeouts",len(to),"stalled",sum(d["stalled"] for d in to),"mean guided.n",np.mean([d["guided"]["n"] for d in to]), "vs successes",np.mean([d["guided"]["n"] for d in G.values() if d["success"]]))
print("mean fenced_steps timeouts",np.mean([d["cq"]["fenced_steps"] for d in to]),"succ",np.mean([d["cq"]["fenced_steps"] for d in G.values() if d["success"]]))
print("none_safe>0 in timeouts",sum(d["cq"]["none_safe"]>0 for d in to))
# CQBG-only fail vs CQB success per region
reg=collections.Counter(); regw=collections.Counter()
for k in G:
    r="_".join(k.split("_")[1:4])
    if Q[k]["success"] and not G[k]["success"]: reg[r]+=1
    if G[k]["success"] and not Q[k]["success"]: regw[r]+=1
print("CQB succ & CQBG fail by task:",sorted(reg.items(),key=lambda x:-x[1])[:8])
print("CQBG succ & CQB fail by task:",sorted(regw.items(),key=lambda x:-x[1])[:8])
# per task SSR for the three
rows=[]
for task in sorted({"_".join(k.split("_")[1:4]) for k in G}):
    ks=[k for k in G if "_".join(k.split("_")[1:4])==task]
    f=lambda R: 100*np.mean([R[k]["success"] and not R[k]["collision"]["safelibero"]["collide"] for k in ks])
    t=lambda R: 100*np.mean([R[k]["success"] for k in ks])
    rows.append((task,t(Z),t(Q),t(G),f(Z),f(Q),f(G)))
for r in rows: print("%-14s TSR %5.0f %5.0f %5.0f | SSR %5.0f %5.0f %5.0f"%r)
