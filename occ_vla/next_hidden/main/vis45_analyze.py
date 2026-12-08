import json, numpy as np
R=[json.loads(l) for l in open("qwen_confirm.jsonl")]
assert all(r["prompt"]=="p2" for r in R)
def auroc(r):
    p=np.array([x["p_yes"] for x in r if x["v"]>=0.5]); n=np.array([x["p_yes"] for x in r if x["v"]<0.1])
    if len(p)==0 or len(n)==0: return np.nan
    return (p[:,None]>n[None,:]).mean()+0.5*(p[:,None]==n[None,:]).mean()
cl={}
for x in R: cl.setdefault((x["task"],x["ep"]),[]).append(x)
keys=list(cl); rng=np.random.default_rng(0)
A=auroc(R); bs=[]
for _ in range(10000):
    s=[x for k in rng.choice(len(keys),len(keys)) for x in cl[keys[k]]]; bs.append(auroc(s))
lo,hi=np.nanpercentile(bs,[2.5,97.5])
print("frames",len(R),"episodes",len(keys),"pos",sum(x["v"]>=0.5 for x in R),"neg",sum(x["v"]<0.1 for x in R))
print("PRIMARY AUROC %.4f  95%% CI [%.4f, %.4f]  usable=%s"%(A,lo,hi, A>=0.9 and lo>=0.8))
v=np.array([x["v"] for x in R]); py=np.array([x["p_yes"] for x in R])
rk=lambda a: np.argsort(np.argsort(a))
print("Spearman v vs p_yes %.3f"%np.corrcoef(rk(v),rk(py))[0,1])
for a,b in [(0,.1),(.1,.3),(.3,.5),(.5,.8),(.8,1.01)]:
    m=(v>=a)&(v<b); print(f"  v[{a},{b}) n={m.sum()} mean p_yes={py[m].mean():.3f}")
ans=np.array([x["answer"].strip().lower().startswith("yes") for x in R])
pv=v>=0.5; hd=v<0.1; print("verbal acc on pos+neg %.3f (yes rate pos %.2f, neg %.2f)"%(((ans&pv)|(~ans&hd))[pv|hd].mean(), ans[pv].mean(), ans[hd].mean()))
def cause(x):  # hidden mostly by arm if removing the arm recovers at least as many pixels as removing the occluders
    return "arm" if x["n_clear_rob"]>=x["n_clear_occ"] else "occ"
pos=[x for x in R if x["v"]>=0.5]
for c in ["arm","occ"]:
    neg=[x for x in R if x["v"]<0.1 and cause(x)==c]; print(f"AUROC hidden-by-{c}: {auroc(pos+neg):.4f} (neg n={len(neg)})")
