"""PREREG (52) add. 1: score results/q52calib with the running main/qwen52_server.py ("vis" only), pick tau by Youden's J
(ties -> smaller), AUROC (ties averaged). -> results/q52calib/{qwen.jsonl, tau.json}.  QWEN_PORT=6052"""
import json, os, pathlib
from multiprocessing.connection import Client
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
C = HERE / "results" / "q52calib"


def auroc(p, y):
    p, y = np.asarray(p), np.asarray(y)
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    out = C / "qwen.jsonl"; assert not out.exists()
    rows = [json.loads(l) for l in open(C / "labels.jsonl")]
    rows = [r for r in rows if r["label"] is not None]
    q = Client(("127.0.0.1", int(os.environ.get("QWEN_PORT", 6052))), authkey=b"q52")
    with open(out, "w") as fo:
        for r in rows:
            q.send(dict(op="vis", png=(C / "png" / r["file"]).read_bytes())); v = q.recv()
            r.update(p_yes=v["p_yes"], yn_mass=v["yn_mass"], answer=v["answer"]); fo.write(json.dumps(r) + "\n")
    p = np.array([r["p_yes"] for r in rows]); y = np.array([r["label"] for r in rows])
    best = None
    for t in sorted(set(p.tolist())):
        j = (p[y == 1] >= t).mean() + (p[y == 0] < t).mean() - 1
        if best is None or j > best[1] + 1e-12:
            best = (t, j)
    res = dict(n=len(rows), n_visible=int(y.sum()), auroc=auroc(p, y), tau=best[0], youden_j=best[1],
               sens=float((p[y == 1] >= best[0]).mean()), spec=float((p[y == 0] < best[0]).mean()),
               p_hidden=dict(min=float(p[y == 0].min()), median=float(np.median(p[y == 0])), max=float(p[y == 0].max())),
               p_visible_by_q={str(qq): float(np.median([r["p_yes"] for r in rows if r["q"] == qq])) for qq in (-0.05, -0.10, -0.16)})
    json.dump(res, open(C / "tau.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
