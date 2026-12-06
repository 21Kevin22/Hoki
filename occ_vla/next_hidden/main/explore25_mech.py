"""Exploratory (not preregistered, 2026-12-06): from the existing (25) SafeLIBERO per-episode jsons (no new runs), (1) success given
collision per condition, (2) paired C0 -> CQBG transitions split by collision status, (3) per-task TSR difference CQBG - C0."""
import json, glob, os, collections, re
T = {"C0": "C0_main25", "CQB": "CQB_main25", "CQBG": "CQBG_main25"}; R = {}
for c, t in T.items():
    for f in glob.glob(f"main/runs/{t}/SL_*.json"):
        d = json.load(open(f)); k = os.path.basename(f)[:-5]; sl = d["collision"]["safelibero"]
        R.setdefault(c, {})[k] = dict(s=bool(d["success"]), col=bool(sl["collide"]))
K = sorted(set.intersection(*[set(v) for v in R.values()])); print("paired n", len(K))
for c in T:
    a = [R[c][k] for k in K]; cc = [x for x in a if x["col"]]; nc = [x for x in a if not x["col"]]
    print(f"{c}: success|collide {100*sum(x['s'] for x in cc)/len(cc):.1f}% (n={len(cc)}), success|no-collide {100*sum(x['s'] for x in nc)/len(nc):.1f}% (n={len(nc)})")
tr = collections.Counter((R["C0"][k]["col"], R["CQBG"][k]["col"], R["C0"][k]["s"], R["CQBG"][k]["s"]) for k in K)
for name, f in (("C0 collided, CQBG not", lambda a, b: a and not b), ("neither collided", lambda a, b: not a and not b),
                ("both collided", lambda a, b: a and b), ("only CQBG collided", lambda a, b: (not a) and b)):
    g = {kk: v for kk, v in tr.items() if f(kk[0], kk[1])}; n = sum(g.values())
    only_g = sum(v for kk, v in g.items() if kk[3] and not kk[2]); only_0 = sum(v for kk, v in g.items() if kk[2] and not kk[3])
    print(f"{name}: n={n}, success only CQBG {only_g}, only C0 {only_0}, net {only_g-only_0:+d}")
pt = collections.defaultdict(lambda: [0, 0, 0])
for k in K:
    m = re.match(r"SL_(\w+?)_(\d+)_(I+)_ep", k); key = f"{m.group(1)}_{m.group(2)}_{m.group(3)}"
    pt[key][0] += 1; pt[key][1] += R["C0"][k]["s"]; pt[key][2] += R["CQBG"][k]["s"]
ds = sorted((round(100 * (v[2] - v[1]) / v[0]), key) for key, v in pt.items())
print("tasks", len(ds), "| CQBG >= +10:", sum(d >= 10 for d, _ in ds), "| <= -10:", sum(d <= -10 for d, _ in ds)); print("all", ds)
