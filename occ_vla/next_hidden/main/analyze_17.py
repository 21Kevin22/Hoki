"""PREREG (17): decision-level recall / precision of the swept-volume prediction (delta = 2 cm primary) vs (16)."""
import json, glob, os, collections
D = {}
for f in sorted(glob.glob("main/data17/*.json")):
    a = json.load(open(f)); b = json.load(open(f.replace("data17", "data16")))
    tb = {r["t"]: r for r in b["records"]}
    for r in a["records"]:
        D[(a["task"], a["idx"], r["t"])] = (bool(r["true"]), r["min_dist_m"], bool(tb[r["t"]]["est"]))
print("files", len(glob.glob("main/data17/*.json")), "decisions", len(D), "positives", sum(v[0] for v in D.values()))
def pr(pred, keys=None):
    ks = keys or list(D)
    tp = sum(D[k][0] and pred(D[k]) for k in ks); fp = sum((not D[k][0]) and pred(D[k]) for k in ks)
    fn = sum(D[k][0] and not pred(D[k]) for k in ks); tn = len(ks) - tp - fp - fn
    return tp, fp, fn, tn, tp / max(tp + fn, 1), tp / max(tp + fp, 1)
for dl in (0.0, 0.01, 0.02, 0.03, 0.04):
    tp, fp, fn, tn, rc, pc = pr(lambda v, dl=dl: v[1] <= dl + 1e-9)
    print(f"SV delta {dl*100:.0f} cm: TP {tp} FP {fp} FN {fn} TN {tn} recall {rc:.3f} precision {pc:.3f}" + ("  <- primary" if dl == 0.02 else ""))
tp, fp, fn, tn, rc, pc = pr(lambda v: v[2])
print(f"(16) map->sim same decisions: TP {tp} FP {fp} FN {fn} TN {tn} recall {rc:.3f} precision {pc:.3f}")
for task in ("T1", "T2", "T5"):
    ks = [k for k in D if k[0] == task]
    tp, fp, fn, tn, rc, pc = pr(lambda v: v[1] <= 0.02 + 1e-9, ks)
    print(f"  {task} (2 cm): n {len(ks)} pos {tp+fn} recall {rc:.3f} precision {pc:.3f}")
import statistics as st
pos = [v[1] for v in D.values() if v[0]]; neg = [v[1] for v in D.values() if not v[0]]
print("min dist median: positives", round(st.median(pos), 4), "negatives", round(st.median(neg), 4))
