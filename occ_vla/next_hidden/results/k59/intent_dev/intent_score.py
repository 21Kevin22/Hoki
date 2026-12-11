"""Descriptive only: score SAM point-prompt masks (+ Qwen yes/no) against GT with the D1 rule (>= half the mask on the object,
covering >= half its visible pixels)."""
import json, numpy as np, sys
S = "/tmp/claude-1000/s/728321327994/scratchpad/"
J = json.load(open(S + "intent/intent_points.json")); M = np.load(S + "intent/intent_masks.npz"); Q = json.load(open(S + "intent/intent_qwen.json"))
C0 = {s: json.load(open(S + f"c0dev/{s}.json"))["success"] for s in J}
def right(s, k):
    key = f"{s}|{k}"
    if key not in M.files: return False
    mk = M[key]; sg = np.load(S + f"step20_dev/{s}_seg.npz", allow_pickle=True)
    names, groot, seg = sg["body_name"], sg["geom_root_id"], sg["seg"]
    pr = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
    want = J[s]["gt"]["targets" if k == "tgt" else "destinations"]
    for o in want:
        rr = [r for r in np.unique(pr) if r >= 0 and str(names[r]).rsplit("_main", 1)[0] == o]
        vis = np.isin(pr, rr)
        if mk.sum() and vis.any() and np.isin(pr[mk], rr).mean() >= 0.5 and (mk & vis).sum() >= 0.5 * vis.sum(): return True
    return False
R = {s: {k: right(s, k) for k in ("tgt", "dst")} for s in J}
py = lambda s, k: (Q.get(f"{s}|{k}") or {}).get("p_yes", 0.0)
for lab, ss in (("all", list(J)), ("C0 success", [s for s in J if C0[s]]), ("C0 failed", [s for s in J if not C0[s]])):
    n = len(ss)
    print(f"{lab} ({n}): mask right tgt {sum(R[s]['tgt'] for s in ss)} dst {sum(R[s]['dst'] for s in ss)} both {sum(R[s]['tgt'] and R[s]['dst'] for s in ss)}")
    for tau in (0.3, 0.5, 0.7):
        acc = {s: {k: py(s, k) >= tau for k in ("tgt", "dst")} for s in ss}
        ok = sum(all(acc[s][k] and R[s][k] for k in ("tgt", "dst")) for s in ss)
        bad = sum(any(acc[s][k] and not R[s][k] for k in ("tgt", "dst")) for s in ss)   # a WRONG object let through
        print(f"   tau {tau}: both accepted & right {ok}/{n}; states with a wrong object accepted {bad}")
print("p_yes when mask right / wrong (tgt):", np.round(np.mean([py(s,'tgt') for s in J if R[s]['tgt']]),3), np.round(np.mean([py(s,'tgt') for s in J if not R[s]['tgt'] and f'{s}|tgt' in M.files]),3))
print("p_yes when mask right / wrong (dst):", np.round(np.mean([py(s,'dst') for s in J if R[s]['dst']]),3), np.round(np.mean([py(s,'dst') for s in J if not R[s]['dst'] and f'{s}|dst' in M.files]),3))
json.dump(dict(right=R, p_yes={k: v for k, v in Q.items()}, c0_success=C0), open(S + "intent/intent_score.json", "w"), indent=1)
