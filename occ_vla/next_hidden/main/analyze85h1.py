"""PREREG (85) suppl. 4 §2-§4: H1 and H4 on the official LIBERO 2,000 (one C0 run with plan (1) logged on the post-wait frame).
  python main/analyze85h1.py <runs dir: main/runs/C0_main85h1> <out.json>
Rules (suppl. 4 §2): an episode plan (1) calls 'not visible' counts as a failure for UNI-N; a 'visible' one takes the same
run's C0 result. So the paired difference UNI-N - C0 = -(#C0 successes with plan (1) 'not visible') / n.
H1: paired Wald 95% interval of the difference (b = C0 success & UNI-N failure, c = 0), passes iff the lower end > -2 points.
H4 (description): the share plan (1) calls 'visible', with the exact (Clopper-Pearson) 95% interval.
Checks (stop on any): 40 tasks x 50 episodes, cond C0, params {}, plan1 present with visible a bool, one detector weights md5."""
import glob, json, math, os, re, sys

from scipy.stats import beta

EXPECT_TASKS = [f"SL_STD_{s}_{t}" for s in ("spatial", "object", "goal", "10") for t in range(10)]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return [round(float(lo), 6), round(float(hi), 6)]


def main(runs, out):
    E = {}
    for p in sorted(glob.glob(os.path.join(runs, "SL_STD_*_ep??.json"))):
        j = json.load(open(p))
        m = re.match(r"(SL_STD_\w+?_\d+)_ep(\d\d)\.json$", os.path.basename(p))
        assert m, p
        task, ep = m.group(1), int(m.group(2))
        assert j["task"] == task and j["cond"] == "C0" and j["params"] == {}, p
        assert not j.get("error"), p
        pl = j["plan1"]
        assert isinstance(pl, dict) and isinstance(pl.get("visible"), bool), p
        E[(task, ep)] = dict(success=bool(j["success"]), visible=pl["visible"], score=pl.get("score"), w=pl.get("weights_md5"),
                             steps=j["steps"], max_steps=j["max_steps"])
    want = {(t, e) for t in EXPECT_TASKS for e in range(50)}
    missing, extra = sorted(want - set(E)), sorted(set(E) - want)
    assert not missing and not extra, dict(missing=missing[:10], n_missing=len(missing), extra=extra[:10])
    ws = {v["w"] for v in E.values()}
    assert len(ws) == 1, ws
    n = len(E)
    c0 = sum(v["success"] for v in E.values())
    nv = [k for k, v in E.items() if not v["visible"]]
    b = sum(E[k]["success"] for k in nv); c = 0
    d = (c - b) / n
    se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0.0)) / n
    lo, hi = d - 1.96 * se, d + 1.96 * se
    vis = n - len(nv)
    per_suite = {}
    for s in ("spatial", "object", "goal", "10"):
        ks = [k for k in E if k[0].startswith(f"SL_STD_{s}_")]
        per_suite[s] = dict(n=len(ks), c0=sum(E[k]["success"] for k in ks), visible=sum(E[k]["visible"] for k in ks))
    scores = sorted(v["score"] for v in E.values())
    R = dict(n=n, weights_md5=ws.pop(), C0=dict(k=c0, rate=round(c0 / n, 4)),
             UNI_N=dict(k=c0 - b, rate=round((c0 - b) / n, 4)),
             H1=dict(b_c0_success_not_visible=b, c=c, diff_pt=round(100 * d, 3), wald95_pt=[round(100 * lo, 3), round(100 * hi, 3)],
                     line_pt=-2.0, passed=bool(100 * lo > -2.0)),
             H4=dict(visible=vis, n=n, rate=round(vis / n, 6), exact95=cp(vis, n),
                     not_visible=[dict(task=k[0], ep=k[1], score=E[k]["score"], c0_success=E[k]["success"]) for k in sorted(nv)]),
             per_suite=per_suite,
             score_min=scores[0], score_q01=scores[int(0.01 * n)], score_median=scores[n // 2],
             per_task={t: dict(c0=sum(E[(t, e)]["success"] for e in range(50)), visible=sum(E[(t, e)]["visible"] for e in range(50)))
                       for t in EXPECT_TASKS})
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps({k: R[k] for k in ("n", "C0", "UNI_N", "H1", "per_suite")} | dict(H4={k: v for k, v in R["H4"].items() if k != "not_visible"}),
                     indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
