"""PREREG (14): AUROC of 'a non-task body moves > 1 mm in the next 16 steps' from image-difference scores.
score = mean |pred - cur| over the non-task (bystander) pixels of the current agentview segmentation (dilated 2 px,
robot and target pixels removed), in the model's image domain. Ceiling: same with the model's roundtrip of the TRUE
t+16 image. Usage: python main/uwm14/score14.py uwm"""
import sys, os, glob, json
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
M = sys.argv[1]
D = os.path.join(HERE, "main", "data14")


def dil(m, k=2):
    out = m.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def to_model(mask, size):              # 128 seg -> model domain (UWM: resize 240 + center crop 224; Cosmos: resize)
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    if M == "uwm":
        im = im.resize((240, 240), Image.NEAREST); a = np.asarray(im)[8:232, 8:232]
    else:
        a = np.asarray(im.resize((size, size), Image.NEAREST))
    return a > 127


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1.0
    # average ranks for ties
    allv = np.r_[pos, neg]; ranks = np.empty(len(allv))
    order = np.argsort(allv); sv = allv[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


rows = []
for f in sorted(glob.glob(os.path.join(D, M, "*.npz"))):
    run = os.path.basename(f)[:-4]
    z = np.load(f); src = np.load(os.path.join(D, run + ".npz"))
    tsel = list(z["t"]); idx = [list(src["t"]).index(t) for t in tsel]
    for k, j in enumerate(idx):
        seg = src["seg"][j]
        m = dil(seg == 3) & (seg != 1) & (seg != 2)
        mm = to_model(m, z["pred"].shape[1])
        if mm.sum() == 0:
            continue
        cur = z["cur"][k].astype(float); pr = z["pred"][k].astype(float); fu = z["fut"][k].astype(float)
        rows.append(dict(run=run, t=int(tsel[k]), y=bool(src["label"][j]), ybox=bool(src["label_box"][j]),
                         s_pred=float(np.abs(pr - cur)[mm].mean()), s_true=float(np.abs(fu - cur)[mm].mean())))
y = np.array([r["y"] for r in rows]); yb = np.array([r["ybox"] for r in rows])
runs = sorted({r["run"] for r in rows}); rng = np.random.default_rng(0)
res = dict(model=M, n=len(rows), n_pos=int(y.sum()), n_runs=len(runs))
for key in ("s_true", "s_pred"):
    s = np.array([r[key] for r in rows])
    res[key] = dict(auroc=auroc(s, y), auroc_box=auroc(s, yb))
    boots = []
    for _ in range(1000):                  # cluster bootstrap over episodes
        pick = rng.choice(runs, len(runs)); sel = np.concatenate([[i for i, r in enumerate(rows) if r["run"] == p] for p in pick]).astype(int)
        a = auroc(s[sel], y[sel])
        if a is not None:
            boots.append(a)
    res[key]["ci95"] = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]
    per = [auroc(s[[i for i, r in enumerate(rows) if r["run"] == p]], y[[i for i, r in enumerate(rows) if r["run"] == p]]) for p in runs]
    per = [p for p in per if p is not None]
    res[key]["per_episode_median"] = float(np.median(per)) if per else None
    res[key]["n_episodes_with_both"] = len(per)
print(json.dumps(res, indent=1))
json.dump(dict(summary=res, rows=rows), open(os.path.join(D, f"score14_{M}.json"), "w"))
