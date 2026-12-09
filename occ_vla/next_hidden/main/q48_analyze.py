"""PREREG (48) analysis. dev: AUROC per prompt (choose max). confirm: AUROC + episode-clustered bootstrap 95% CI
(10,000), criterion AUROC >= 0.8 and lower >= 0.7. Secondary: AUROC of the correction size ||a-u|| alone,
verbal-answer accuracy, AUROC per task.   python main/q48_analyze.py results/q48/qwen_dev.jsonl"""
import json, sys, collections
import numpy as np


def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                       # average ranks for ties
        m = s == v; r[m] = r[m].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(rows, key, n=10000, seed=0):
    eps = sorted({r["ep"] for r in rows}); by = collections.defaultdict(list)
    for r in rows:
        by[r["ep"]].append(r)
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        pick = [x for e in rng.choice(eps, len(eps)) for x in by[e]]
        v = auroc([x["label"] for x in pick], [x[key] for x in pick])
        if v == v:
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5])


rows = [json.loads(l) for l in open(sys.argv[1])]
for p in sorted({r["prompt"] for r in rows}):
    R = [r for r in rows if r["prompt"] == p]
    y = [r["label"] for r in R]
    a = auroc(y, [r["p_yes"] for r in R]); lo, hi = boot(R, "p_yes")
    verbal = np.mean([(r["answer"].lower().startswith("yes")) == bool(r["label"]) for r in R])
    say_yes = np.mean([r["answer"].lower().startswith("yes") for r in R])
    print(f"{p}: n={len(R)} needed={sum(y)} AUROC={a:.3f} [{lo:.3f}, {hi:.3f}]  verbal acc={verbal:.3f} (says yes {say_yes:.2f})  "
          f"mean yn_mass={np.mean([r['yn_mass'] for r in R]):.3f}")
    for t in sorted({r["task"] for r in R}):
        Rt = [r for r in R if r["task"] == t]
        print(f"   {t}: n={len(Rt)} needed={sum(r['label'] for r in Rt)} AUROC={auroc([r['label'] for r in Rt], [r['p_yes'] for r in Rt]):.3f}")
R = [r for r in rows if r["prompt"] == rows[0]["prompt"]]
lo, hi = boot(R, "corr_norm")
print(f"reference (no VLM) ||a-u||: AUROC={auroc([r['label'] for r in R], [r['corr_norm'] for r in R]):.3f} [{lo:.3f}, {hi:.3f}]")
