"""PREREG (59) 追記 8 §3: summary of the D1 scores of each role-grounding method (output of main/d1_59.py).
Reports, per method: both roles right on all 96 and on the C0LOG successes (stop rule 0.85, 追記 4), per suite, why wrong.
Usage: python main/cmp59_summary.py --c0log main/runs/C0LOG_main59dev_C0 --out results/k59/cmp/summary.json \
           q3b=results/k59/cmp/d1_q3b_recheck.json gdino=results/k59/cmp/d1_gdino.json ..."""
import argparse, json, os
from collections import Counter

STOP = 0.85
ap = argparse.ArgumentParser()
ap.add_argument("--c0log", required=True); ap.add_argument("--out", required=True); ap.add_argument("runs", nargs="+")
a = ap.parse_args()
out = {}
for kv in a.runs:
    name, path = kv.split("=", 1)
    S = json.load(open(path))["states"]
    succ = {s["stem"]: bool(json.load(open(os.path.join(a.c0log, s["stem"] + ".json")))["success"]) for s in S}
    ok = {s["stem"]: bool(s["roles_ok"]) for s in S}
    ns = sum(succ.values()); ks = sum(ok[k] for k in ok if succ[k])
    suite = Counter(); suite_n = Counter()
    for k in ok:
        su = k.split("_")[1]; suite_n[su] += 1; suite[su] += ok[k]
    why = Counter(w.split(":")[0] for s in S if not s["roles_ok"] for w in s["why"])
    out[name] = dict(file=path, n=len(S), both_right=sum(ok.values()), n_c0log_success=ns, both_right_on_success=ks,
                     acc_on_success=ks / ns if ns else None, stop=(ks / ns < STOP) if ns else True,
                     per_suite={su: f"{suite[su]}/{suite_n[su]}" for su in sorted(suite_n)}, why_wrong=dict(why))
    print(name, out[name])
json.dump(out, open(a.out, "w"), indent=1)
