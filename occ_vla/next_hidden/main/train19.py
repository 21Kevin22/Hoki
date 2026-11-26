"""PREREG (19): train the distilled predictor on new2 10-34, choose model and threshold by 5-fold grouped CV on the
training set only, then evaluate ONCE on the held-out new2 0-9 (same 30 episodes / 1,269 decisions as (16)/(17)).
Fixed before running: torch CPU, full-batch Adam lr 1e-2, weight decay 1e-4, 400 epochs, seed 0, unweighted BCE."""
import json, glob, os
import numpy as np, torch
KEYS = ["min_ex", "min_all", "n1", "n2", "n3", "n4", "n6", "first2", "now_dist", "n_vox", "path", "eef_z", "grip",
        "act_mag", "grip_cmd", "held"]
rows = []
for f in sorted(glob.glob("main/data19/*.json")):
    a = json.load(open(f))
    for r in a["records"]:
        rows.append((a["task"], a["idx"], r["t"], [r["f"][k] for k in KEYS], bool(r["true"])))
assert len({(r[0], r[1]) for r in rows}) == 105, "need all 105 episodes"
tr = [r for r in rows if r[1] >= 10]; te = [r for r in rows if r[1] < 10]
X = np.array([r[3] for r in tr], np.float32); y = np.array([r[4] for r in tr], np.float32)
g = np.array([hash((r[0], r[1])) for r in tr]); episodes = sorted({(r[0], r[1]) for r in tr})
rng = np.random.RandomState(0); rng.shuffle(episodes); fold_of = {e: n % 5 for n, e in enumerate(episodes)}
fold = np.array([fold_of[(r[0], r[1])] for r in tr])
print(f"train decisions {len(tr)} (pos {int(y.sum())}), test decisions {len(te)}")


def auroc(s, y):
    o = np.argsort(s, kind="mergesort"); s, y = s[o], y[o]
    r = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        r[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    p = y.sum(); n = len(y) - p
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n))


def fit(kind, Xa, ya):
    torch.manual_seed(0)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    net = torch.nn.Linear(16, 1) if kind == "logreg" else torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    xt = torch.tensor((Xa - mu) / sd); yt = torch.tensor(ya)[:, None]
    for _ in range(400):
        opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt); loss.backward(); opt.step()
    return lambda Xb: torch.sigmoid(net(torch.tensor((Xb - mu) / sd))).detach().numpy()[:, 0]


oof = {}
for kind in ("logreg", "mlp"):
    p = np.zeros(len(y))
    for k in range(5):
        m = fit(kind, X[fold != k], y[fold != k]); p[fold == k] = m(X[fold == k])
    oof[kind] = p
    print(f"CV AUROC {kind}: {auroc(p, y):.3f}")
kind = max(("logreg", "mlp"), key=lambda k: (round(auroc(oof[k], y), 3), k == "logreg"))
p = oof[kind]
best = None
for th in np.unique(p):
    pr = p >= th; tp = (pr & (y == 1)).sum(); rc = tp / y.sum(); pc = tp / max(pr.sum(), 1)
    if rc >= 0.85 and (best is None or pc > best[1]):
        best = (float(th), float(pc), float(rc))
th = best[0]
print(f"selected {kind}; threshold {th:.4f} (CV precision {best[1]:.3f}, recall {best[2]:.3f})")
model = fit(kind, X, y)
Xt = np.array([r[3] for r in te], np.float32); yt = np.array([r[4] for r in te], bool)
st = model(Xt); pr = st >= th
tp = int((pr & yt).sum()); fp = int((pr & ~yt).sum()); fn = int((~pr & yt).sum())
rc, pc = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
print(f"TEST (new2 0-9): decisions {len(te)} pos {int(yt.sum())}  TP {tp} FP {fp} FN {fn}  recall {rc:.3f} precision {pc:.3f}  "
      f"AUROC {auroc(st, yt.astype(float)):.3f}  -> {'MET' if rc >= 0.8 and pc >= 0.5 else 'NOT met'}")
for task in ("T1", "T2", "T5"):
    ix = np.array([r[0] == task for r in te]); a_, b_ = pr[ix], yt[ix]
    t_ = int((a_ & b_).sum()); print(f"  {task}: recall {t_/max(b_.sum(),1):.3f} precision {t_/max(a_.sum(),1):.3f}")
md = Xt[:, 0]; t2 = (md <= 0.02 + 1e-9)
print(f"  (17)-style min_ex <= 2 cm on the same decisions: recall {(t2 & yt).sum()/yt.sum():.3f} precision {(t2 & yt).sum()/max(t2.sum(),1):.3f}")
json.dump(dict(kind=kind, threshold=th, cv=best, test=dict(tp=tp, fp=fp, fn=fn, recall=rc, precision=pc,
                                                         auroc=auroc(st, yt.astype(float)))), open("main/data19/../result19.json", "w"))
