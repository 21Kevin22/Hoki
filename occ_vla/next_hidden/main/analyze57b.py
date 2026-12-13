"""PREREG (57) add. 1: analysis of main/runs/cheese57b (4 conditions x 60 states), as preregistered.
Primary: QWEN vs BLIND, paired McNemar mid-p (two-sided). Gate: ORACLE >= 45/60. Descriptive: NONE vs each (exact and mid-p),
old (57) (joint write) vs new per condition, return records, drawers opened, steps.
Usage: python main/analyze57b.py > results/k57b/analysis.json"""
import json, glob, os, statistics as st
from math import comb

def load(d, c):
    return {json.load(open(f))["i"]: json.load(open(f)) for f in sorted(glob.glob(f"{d}/{c}/{c}_dev*.json"))}

def binom_cdf(k, n):
    return sum(comb(n, j) for j in range(k + 1)) / 2 ** n

def mcnemar(a, b):
    """a, b: {i: success}. a_only = a success & b fail, b_only = b success & a fail. Returns counts, exact two-sided p, mid-p two-sided."""
    x = sum(a[i] and not b[i] for i in a); y = sum(b[i] and not a[i] for i in a); n = x + y
    if n == 0:
        return dict(a_only=x, b_only=y, p_exact=1.0, p_mid=1.0)
    k = min(x, y)
    p_ex = min(1.0, 2 * binom_cdf(k, n))
    p_mid = min(1.0, 2 * (binom_cdf(k, n) - comb(n, k) / 2 ** n / 2))
    return dict(a_only=x, b_only=y, p_exact=p_ex, p_mid=p_mid)

R = {c: load("main/runs/cheese57b", c) for c in ("NONE", "ORACLE", "QWEN", "BLIND")}
O = {c: load("main/runs/cheese57", c) for c in ("ORACLE", "QWEN", "BLIND")}
assert all(sorted(v) == list(range(60)) for v in R.values()), {c: len(v) for c, v in R.items()}
S = {c: {i: bool(r["success"]) for i, r in v.items()} for c, v in R.items()}
out = dict(n=60)
out["success"] = {c: dict(all=sum(s.values()), top=sum(s[i] for i in s if R[c][i]["where"] == "top"),
                          middle=sum(s[i] for i in s if R[c][i]["where"] == "middle")) for c, s in S.items()}
out["primary_QWEN_vs_BLIND"] = mcnemar(S["QWEN"], S["BLIND"])
out["gate_ORACLE_ge_45"] = out["success"]["ORACLE"]["all"] >= 45
out["vs_NONE"] = {c: mcnemar(S[c], S["NONE"]) for c in ("ORACLE", "QWEN", "BLIND")}
out["old57"] = {c: dict(old=sum(bool(r["success"]) for r in O[c].values()), new=out["success"][c]["all"],
                        old_vs_new=mcnemar({i: bool(O[c][i]["success"]) for i in O[c]}, S[c])) for c in O}
rets = [e["ret"] for c in ("ORACLE", "QWEN", "BLIND") for r in R[c].values() for e in r["events"] if e["ev"] == "open"]
out["return"] = dict(n=len(rets), reached=sum(x["reached"] for x in rets), dist_m_median=st.median(x["dist_m"] for x in rets),
                     dist_m_max=max(x["dist_m"] for x in rets), dq_max=max(x["dq"] for x in rets),
                     steps_median=st.median(x["steps"] for x in rets), steps_max=max(x["steps"] for x in rets))
out["drawers_opened"] = {c: {str(k): sum(len(r["opened"]) == k for r in R[c].values()) for k in (0, 1, 2)} for c in R}
out["steps_budgeted_median"] = {c: st.median(r["steps_budgeted"] for r in R[c].values()) for c in R}
vis = [e for r in R["QWEN"].values() for e in r["events"] if e["ev"] == "vis"]
out["qwen_vis"] = {lvl: {f"truth{t}": dict(n=sum(e["lvl"] == lvl and e["truth"] == t for e in vis),
                                            said_visible=sum(e["lvl"] == lvl and e["truth"] == t and e["visible"] for e in vis))
                         for t in (0, 1)} for lvl in ("top", "middle")}
out["qwen_first_drawer"] = {lvl: sum(r["opened"][:1] == [lvl] for r in R["QWEN"].values()) for lvl in ("top", "middle")}
out["end_event"] = {c: {} for c in R}
for c in R:
    for r in R[c].values():
        k = (r["events"][-1]["ev"] if r["events"] else "none") + ("_ok" if r["success"] else "_fail")
        out["end_event"][c][k] = out["end_event"][c].get(k, 0) + 1
out["old57_note"] = "old vs new: success counts are the preregistered description; the McNemar p values are reference only"
out["pi05_opened_middle"] = {c: sum(r["q_end"]["middle"] <= -0.13 or any(e["ev"] == "open" and e["lvl"] == "middle" and e["q_after_open"] <= -0.13
                                for e in r["events"]) for r in R[c].values()) for c in ("QWEN", "BLIND", "ORACLE")}
out["pi05_opened_middle_note"] = "q_after_open <= -0.13 of the middle drawer opened by pi0.5 (ORACLE: middle states only, 30)"
out["NONE_top_drawer_q_end"] = dict(le_013=sum(r["q_end"]["top"] <= -0.13 for r in R["NONE"].values()),
                                    lt_005=sum(r["q_end"]["top"] < -0.05 for r in R["NONE"].values()),
                                    cheese_lifted=sum(r["cheese_dz_max"] > 0.02 for r in R["NONE"].values()))
rl = {}
for c in ("ORACLE", "QWEN", "BLIND"):
    for r in R[c].values():
        for e in r["events"]:
            if e["ev"] == "open":
                rl.setdefault(e["lvl"], []).append(e["ret"])
out["return_by_level"] = {l: dict(n=len(v), steps_median=st.median(x["steps"] for x in v), dq_median=st.median(x["dq"] for x in v),
                                  rot_max=max(x["rot_rad"] for x in v)) for l, v in rl.items()}
out["return_note"] = "ret.steps includes a 5-step hold that counts against the 600-step budget (k_ret does not include it)"
print(json.dumps(out, indent=1))
