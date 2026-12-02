"""PREREG (36): DreamAvoid-style evaluator UPPER BOUND with real future frames. Frozen DINOv2-B CLS of the current and the
8-steps-later (next decision) agent / wrist frames -> PCA 32 (train only) + a 'no future frame' flag, same model / threshold
rules as (19); primary = test AUROC(future) - AUROC(19), episode-bootstrap 95% CI (2,000, seed 0). Also current-only and
(19) + future. Copied from main/train27.py (only the feature block and outputs differ).
Run with .venv_oft (torch), OMP_NUM_THREADS=8: python main/train36.py"""
import json, glob, os
import numpy as np, torch
torch.set_num_threads(8)
KEYS = ["min_ex", "min_all", "n1", "n2", "n3", "n4", "n6", "first2", "now_dist", "n_vox", "path", "eef_z", "grip",
        "act_mag", "grip_cmd", "held"]
rows = []
for f in sorted(glob.glob("main/data19/*.json")):
    a = json.load(open(f)); name = os.path.basename(f)[:-5]
    u = np.load(f"main/data36/{name}.npz"); t = [int(x) for x in u["t"]]
    tpos = {x: j for j, x in enumerate(t)}
    for r in a["records"]:
        j = tpos[r["t"]]
        nxt = j + 1 if j + 1 < len(t) and t[j + 1] == t[j] + 8 else None
        cur = np.concatenate([u["cls_agent"][j], u["cls_wrist"][j]])
        fut = np.concatenate([u["cls_agent"][nxt], u["cls_wrist"][nxt]]) if nxt is not None else cur
        rows.append((a["task"], a["idx"], [r["f"][k] for k in KEYS], cur, fut, float(nxt is None), bool(r["true"])))
assert len({(r[0], r[1]) for r in rows}) == 105
tr = [r for r in rows if r[1] >= 10]; te = [r for r in rows if r[1] < 10]
Xh = np.array([r[2] for r in tr], np.float32); y = np.array([r[6] for r in tr], np.float32)
Xt_h = np.array([r[2] for r in te], np.float32); yt = np.array([r[6] for r in te], bool)


def pca(cols, k=32):
    A = np.array([np.concatenate([r[c] for c in cols]) for r in tr], np.float32)
    B = np.array([np.concatenate([r[c] for c in cols]) for r in te], np.float32)
    mu = A.mean(0); _, _, Vt = np.linalg.svd(A - mu, full_matrices=False); W = Vt[:k].T          # fit on train only
    return ((A - mu) @ W).astype(np.float32), ((B - mu) @ W).astype(np.float32)


flag_tr = np.array([[r[5]] for r in tr], np.float32); flag_te = np.array([[r[5]] for r in te], np.float32)
fut_tr, fut_te = pca((3, 4)); fut_tr = np.concatenate([fut_tr, flag_tr], 1); fut_te = np.concatenate([fut_te, flag_te], 1)
cur_tr, cur_te = pca((3,))
episodes = sorted({(r[0], r[1]) for r in tr}); rng = np.random.RandomState(0); rng.shuffle(episodes)
fold_of = {e: n % 5 for n, e in enumerate(episodes)}; fold = np.array([fold_of[(r[0], r[1])] for r in tr])


def auroc(s, y):
    y = np.asarray(y, float); o = np.argsort(s, kind="mergesort"); s, y = s[o], y[o]
    r = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        r[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    p = y.sum(); n = len(y) - p
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n))


def fit(kind, Xa, ya, dim):
    torch.manual_seed(0)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    net = torch.nn.Linear(dim, 1) if kind == "logreg" else torch.nn.Sequential(
        torch.nn.Linear(dim, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    xt = torch.tensor((Xa - mu) / sd); yt_ = torch.tensor(ya)[:, None]
    for _ in range(400):
        opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt_); loss.backward(); opt.step()
    return lambda Xb: torch.sigmoid(net(torch.tensor((Xb - mu) / sd))).detach().numpy()[:, 0]


def pipeline(X, Xt, name):
    dim = X.shape[1]; oof = {}
    for kind in ("logreg", "mlp"):
        p = np.zeros(len(y))
        for k in range(5):
            m = fit(kind, X[fold != k], y[fold != k], dim); p[fold == k] = m(X[fold == k])
        oof[kind] = p
    kind = max(("logreg", "mlp"), key=lambda k: (round(auroc(oof[k], y), 3), k == "logreg"))
    p = oof[kind]; best = None
    for th in np.unique(p):
        pr = p >= th; tp = (pr & (y == 1)).sum(); rc = tp / y.sum(); pc = tp / max(pr.sum(), 1)
        if rc >= 0.85 and (best is None or pc > best[1]):
            best = (float(th), float(pc), float(rc))
    s = fit(kind, X, y, dim)(Xt); pr = s >= best[0]
    tp = int((pr & yt).sum()); fp = int((pr & ~yt).sum()); fn = int((~pr & yt).sum())
    res = dict(name=name, kind=kind, cv_auroc={k: round(auroc(v, y), 4) for k, v in oof.items()}, threshold=best[0],
               test_auroc=auroc(s, yt), recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1), tp=tp, fp=fp, fn=fn)
    print(json.dumps(res)); return s, res


s19, r19 = pipeline(Xh, Xt_h, "19 only (re-fit, should equal (19))")
sF, rF = pipeline(fut_tr, fut_te, "DINOv2 current + real future (PCA32 + flag)  [upper bound]")
sC, rC = pipeline(cur_tr, cur_te, "DINOv2 current only (PCA32)")
sAll, rAll = pipeline(np.concatenate([Xh, fut_tr], 1), np.concatenate([Xt_h, fut_te], 1), "19 + DINOv2 future")
eps = sorted({(r[0], r[1]) for r in te}); idx = {e: [i for i, r in enumerate(te) if (r[0], r[1]) == e] for e in eps}
b = np.random.RandomState(0); deltas = []
for _ in range(2000):
    pick = np.concatenate([idx[eps[j]] for j in b.randint(0, len(eps), len(eps))])
    if yt[pick].all() or (~yt[pick]).all():
        continue
    deltas.append(auroc(sF[pick], yt[pick]) - auroc(s19[pick], yt[pick]))
lo, hi = np.percentile(deltas, [2.5, 97.5])
out = dict(delta=rF["test_auroc"] - r19["test_auroc"], ci=[float(lo), float(hi)], met=bool(lo > 0), r19=r19, rF=rF, rC=rC, rAll=rAll,
           n_no_future_test=int(flag_te.sum()))
print(json.dumps(dict(delta_auroc=round(out["delta"], 4), ci95=[round(lo, 4), round(hi, 4)], met=out["met"])))
json.dump(out, open("main/result36.json", "w"), indent=1)
