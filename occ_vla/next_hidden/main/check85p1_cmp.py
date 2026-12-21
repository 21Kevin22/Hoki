"""PREREG (85) suppl. 4 §3.1: compare C0's first 50 actions on the 20 own states, passes A / B (no plan (1)) and C (plan (1)).
Also: every C episode has a plan1 record; its score vs the gate's score for the same own state (gate85_M.json per_item,
set "old_pos": the (84) old items, which include the all40 ep00-04 states), when that state was scored there.
usage: python main/check85p1_cmp.py [main/runs] [results/k85/gate85_M.json] > out.json"""
import glob, json, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "main/runs"
G = sys.argv[2] if len(sys.argv) > 2 else "results/k85/gate85_M.json"
N = 50


def acts(p):
    return np.load(p)["a"][:N]


stems = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{R}/C0_p1chkA/SL_STD_*.json"))
gate = {x["stem"]: x for x in json.load(open(G))["per_item"] if x["set"] == "old_pos"}
rows, ok = [], True
for s in stems:
    a, b, c = (acts(f"{R}/C0_p1chk{P}/{s}.npz") for P in "ABC")
    ja, jc = (json.load(open(f"{R}/C0_p1chk{P}/{s}.json")) for P in "AC")
    p1 = jc.get("plan1") or {}
    g = gate.get(s)
    row = dict(stem=s, n=[len(a), len(b), len(c)], AB_equal=bool(a.shape == b.shape and np.array_equal(a, b)),
               AC_equal=bool(a.shape == c.shape and np.array_equal(a, c)),
               AC_maxabs=float(np.abs(a - c).max()) if a.shape == c.shape else None,
               success=[ja["success"], jc["success"]], steps=[ja["steps"], jc["steps"]],
               plan1_visible=p1.get("visible"), plan1_score=p1.get("score"),
               gate_visible=g and g["visible"], gate_score=g and g["score"])
    ok &= row["AC_equal"] and len(a) == N and p1.get("visible") is not None
    rows.append(row)
print(json.dumps(dict(n=len(rows), all_AB_equal=all(r["AB_equal"] for r in rows), all_AC_equal=all(r["AC_equal"] for r in rows),
                      pass_=bool(ok and len(rows) == 20), rows=rows), indent=1))
