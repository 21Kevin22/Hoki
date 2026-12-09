"""PREREG (53) stage 2 add. 1: score results/q53calib_open with main/qwen52_server.py ("vis"). Per opened drawer (top,
middle): AUROC (ties averaged) + image bootstrap 10,000 (seed 0) 95% CI; gate both AUROC >= 0.8 and lower >= 0.7.
tau = Youden's J max over all 120 images (ties -> smaller).  QWEN_PORT"""
import json, os, pathlib
from multiprocessing.connection import Client
import numpy as np
from scipy.stats import rankdata
HERE = pathlib.Path(__file__).resolve().parent.parent
C = HERE / "results" / os.environ.get("OUTDIR", "q53calib_open")


def auroc(p, y):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    out = C / "qwen.jsonl"; assert not out.exists()
    rows = [r for r in map(json.loads, open(C / "labels.jsonl")) if r["label"] is not None]
    q = Client(("127.0.0.1", int(os.environ.get("QWEN_PORT", 6052))), authkey=b"q52")
    with open(out, "w") as fo:
        for r in rows:
            q.send(dict(op="vis", png=(C / "png" / r["file"]).read_bytes())); v = q.recv()
            r.update(p_yes=v["p_yes"], yn_mass=v["yn_mass"], answer=v["answer"]); fo.write(json.dumps(r) + "\n")
    res = {}; rng = np.random.default_rng(0)
    for dr in ("top", "middle"):
        rr = [r for r in rows if r["opened"] == dr]
        p = np.array([r["p_yes"] for r in rr]); y = np.array([r["label"] for r in rr]); bs = []
        for _ in range(10000):
            ii = rng.integers(0, len(rr), len(rr))
            if 0 < y[ii].sum() < len(ii):
                bs.append(auroc(p[ii], y[ii]))
        a = auroc(p, y); lo, hi = np.percentile(bs, [2.5, 97.5])
        res[dr] = dict(n=len(rr), n_visible=int(y.sum()), auroc=a, ci=[float(lo), float(hi)], passed=bool(a >= 0.8 and lo >= 0.7),
                       p_visible_median=float(np.median(p[y == 1])), p_empty_median=float(np.median(p[y == 0])))
    p = np.array([r["p_yes"] for r in rows]); y = np.array([r["label"] for r in rows]); best = None
    for t in sorted(set(p.tolist())):
        j = (p[y == 1] >= t).mean() + (p[y == 0] < t).mean() - 1
        if best is None or j > best[1] + 1e-12:
            best = (t, j)
    res["tau"] = best[0]; res["youden_j"] = best[1]
    res["by_drawer_at_tau"] = {dr: dict(sens=float(np.mean([r["p_yes"] >= best[0] for r in rows if r["opened"] == dr and r["label"] == 1])),
                                        spec=float(np.mean([r["p_yes"] < best[0] for r in rows if r["opened"] == dr and r["label"] == 0])))
                               for dr in ("top", "middle")}
    res["passed"] = res["top"]["passed"] and res["middle"]["passed"]
    json.dump(res, open(C / "result.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
