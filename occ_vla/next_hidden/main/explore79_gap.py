"""(79) post-hoc exploration (not preregistered): CQBG-R success vs the gap between the target box and the nearest obstacle box
(r59.boxes at setup), layer-on episodes only. Usage: python main/explore79_gap.py [runs dir with C0_run79/ CQBGRGT_run79/]"""
import collections, glob, json, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "main/runs79_official"


def gap(a, b):
    d = np.maximum(0, np.maximum(np.array(a["lo"]) - b["hi"], np.array(b["lo"]) - a["hi"]))
    return float(np.linalg.norm(d))


rows = []
for f in sorted(glob.glob(f"{D}/CQBGRGT_run79/*.json")):
    d = json.load(open(f)); r = d["r59"]
    if r.get("off") is not None or not r.get("boxes"):
        continue
    T = [b for b in r["boxes"] if b["name"].startswith("tgt")]; O = [b for b in r["boxes"] if b["name"].startswith("obs")]
    g = min(gap(t, o) for t in T for o in O) if T and O else np.inf
    c0 = json.load(open(f.replace("CQBGRGT_run79", "C0_run79")))["success"]
    rows.append((d["task"].replace("SL_STD_", ""), g, d["success"], c0, bool(r["held"]), d["guided"]["n"]))
print("layer-on episodes", len(rows))
for lo, hi in [(0, 1e-4), (1e-4, 0.03), (0.03, 0.06), (0.06, np.inf)]:
    R = [x for x in rows if lo <= x[1] < hi]
    print(f"gap [{lo}, {hi}) n {len(R)} C0 {100*np.mean([x[3] for x in R]):.1f} CQ {100*np.mean([x[2] for x in R]):.1f} "
          f"held {100*np.mean([x[4] for x in R]):.1f} guided {np.mean([x[5] for x in R]):.1f}")
by = collections.defaultdict(list)
for x in rows:
    by[x[0]].append(x)
for t in sorted(by):
    R = by[t]
    print(t, len(R), f"gap_med {np.median([x[1] for x in R]):.3f} C0 {sum(x[3] for x in R)} CQ {sum(x[2] for x in R)} "
          f"held {sum(x[4] for x in R)} guided {np.mean([x[5] for x in R]):.1f}")
