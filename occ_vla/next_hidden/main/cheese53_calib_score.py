"""PREREG (53) stage 1 (and stage 2 top drawer with CALIB_DIR=q53calib_top: gate there is AUROC >= 0.7): score results/q53calib with main/qwen52_server.py ("vis"), AUROC (ties averaged) with a
state-clustered bootstrap (10,000, seed 0) 95% CI; gate AUROC >= 0.8 and CI lower >= 0.7.  QWEN_PORT=6052"""
import json, os, pathlib
from multiprocessing.connection import Client
import numpy as np
from scipy.stats import rankdata
HERE = pathlib.Path(__file__).resolve().parent.parent
C = HERE / "results" / os.environ.get("CALIB_DIR", "q53calib")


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
    p = np.array([r["p_yes"] for r in rows]); y = np.array([r["label"] for r in rows]); s = np.array([r["seed"] for r in rows])
    seeds = np.unique(s); idx = {k: np.where(s == k)[0] for k in seeds}; rng = np.random.default_rng(0); bs = []
    for _ in range(10000):
        ii = np.concatenate([idx[k] for k in rng.choice(seeds, len(seeds))])
        if 0 < y[ii].sum() < len(ii):
            bs.append(auroc(p[ii], y[ii]))
    a = auroc(p, y); lo, hi = np.percentile(bs, [2.5, 97.5])
    res = dict(n=len(rows), n_visible=int(y.sum()), auroc=a, ci=[float(lo), float(hi)], passed=bool(a >= 0.8 and lo >= 0.7),
               p_hidden=dict(min=float(p[y == 0].min()), median=float(np.median(p[y == 0])), max=float(p[y == 0].max())),
               p_visible_median_by_q={str(qq): float(np.median([r["p_yes"] for r in rows if r["q"] == qq and r["label"] == 1] or [np.nan]))
                                      for qq in (-0.05, -0.10, -0.16)},
               verbal_yes_rate_hidden=float(np.mean([r["answer"].lower().startswith("yes") for r in rows if r["label"] == 0])),
               verbal_yes_rate_visible=float(np.mean([r["answer"].lower().startswith("yes") for r in rows if r["label"] == 1])))
    json.dump(res, open(C / "result.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
