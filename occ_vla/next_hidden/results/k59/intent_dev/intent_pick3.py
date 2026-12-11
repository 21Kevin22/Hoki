"""Descriptive only: which of SAM's 3 point-prompt masks to use (no GT in the choice; GT only to score)."""
import json, numpy as np
from collections import Counter
S = "/tmp/claude-1000/s/728321327994/scratchpad/"
J = json.load(open(S+"intent/intent_points.json")); M1 = np.load(S+"intent/intent_masks.npz"); M3 = np.load(S+"intent/intent_masks3.npz")
C0 = json.load(open(S+"intent/intent_score.json"))["c0_success"]
CAP = 0.25 * 256 * 256
def choose(s, k, rule):
    if rule == "single": return M1[f"{s}|{k}"] if f"{s}|{k}" in M1.files else None
    if f"{s}|{k}|0" not in M3.files: return None
    ms = [(M3[f"{s}|{k}|{i}"], float(M3[f"{s}|{k}|{i}|score"])) for i in range(3)]
    if rule == "score": return max(ms, key=lambda x: x[1])[0]
    ok = [m for m, _ in ms if m.sum() <= CAP] if rule == "largest_cap" else [m for m, _ in ms]
    return max(ok, key=lambda m: m.sum()) if ok else None
def grade(s, k, mk):
    if mk is None or not mk.any(): return "no point"
    sg = np.load(S+f"step20_dev/{s}_seg.npz", allow_pickle=True); names, groot, seg = sg["body_name"], sg["geom_root_id"], sg["seg"]
    pr = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot)-1)], -1); nm = lambda x: str(names[x]).rsplit("_main",1)[0] if x >= 0 else "bg"
    want = J[s]["gt"]["targets" if k=="tgt" else "destinations"]
    for o in want:
        rr = [x for x in np.unique(pr) if x >= 0 and nm(x) == o]; vis = np.isin(pr, rr)
        if not vis.any(): continue
        pur = np.isin(pr[mk], rr).mean(); cov = (mk & vis).sum() / vis.sum()
        if pur >= 0.5 and cov >= 0.5: return "right"
        if pur >= 0.5: return "right obj, cover<0.5"
        if cov >= 0.5: return "covers it, but spills (purity<0.5)"
    return "other object"
for rule in ("single", "score", "largest", "largest_cap"):
    for k in ("tgt", "dst"):
        g = {s: grade(s, k, choose(s, k, rule)) for s in J}
        al = Counter(g.values()); su = sum(g[s] == "right" for s in J if C0[s])
        print(f"{rule:12s} {k}: right {al['right']}/96 (C0 success {su}/53)  {dict(al)}")
