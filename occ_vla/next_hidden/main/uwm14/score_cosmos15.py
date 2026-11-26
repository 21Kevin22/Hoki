"""PREREG (14) amendment 2 + (15): Cosmos Policy on the same scorer table. Run in .venv_uwm (numpy/cv2/torch/DINOv2).
Sources: true (Cosmos encode/decode roundtrip of the true t+16 frame) and pred (Cosmos world-model prediction).
Scorers P1-P4 as in score15.py (masks: 128 seg resized to the Cosmos image size). Stage dev = C0/VIS runs, test = LOOK.
Usage: python score_cosmos15.py dev|test"""
import sys, os, glob, json
import numpy as np, cv2, torch
sys.argv = [sys.argv[0]] + sys.argv[1:]
HERE = "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden"; D = os.path.join(HERE, "main", "data14")
stage = sys.argv[1]; dev = "cuda" if torch.cuda.is_available() else "cpu"
SEL = ("C0_side9", "VIS_side9") if stage == "dev" else ("LOOK_main10",)
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]; STD = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]


def feats(imgs):
    x = torch.from_numpy(np.stack([cv2.resize(i, (224, 224)) for i in imgs])).to(dev).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        f = dino.forward_features((x - MEAN) / STD)["x_norm_patchtokens"]
    return torch.nn.functional.normalize(f, dim=-1).reshape(len(imgs), 16, 16, -1)


def auroc(s, y):
    from scipy.stats import rankdata
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    r = rankdata(s); p, q = y.sum(), (~y).sum()
    return float((r[y].sum() - p * (p + 1) / 2) / (p * q))


rows = []
for f in sorted(glob.glob(os.path.join(D, "cosmos", "*.npz"))):
    run = os.path.basename(f)[:-4]
    if not run.startswith(SEL):
        continue
    z = np.load(f); src = np.load(os.path.join(D, run + ".npz")); ts = list(src["t"])
    S = {"true": z["fut"], "pred": z["pred"]}; size = z["cur"].shape[1]
    F = {k: feats(v) for k, v in [("cur", z["cur"])] + list(S.items())}
    for k, t in enumerate(z["t"]):
        j = ts.index(int(t)); seg = src["seg"][j]
        dl = lambda mm, r: cv2.dilate(mm.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        m1 = dl(seg == 3, 2) & (seg != 1) & (seg != 2)
        j15 = ts.index(int(t) + 15) if int(t) + 15 in ts else None
        rob = (src["seg"][j15] == 1) if j15 is not None else (seg == 1)
        m2 = m1 & ~dl(rob, 3)
        R = lambda mm: cv2.resize(mm.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
        m1, m2 = R(m1), R(m2)
        if not m1.any():
            continue
        mp = cv2.resize(m2.astype(np.uint8), (16, 16), interpolation=cv2.INTER_AREA) > 0
        c = z["cur"][k].astype(float); row = dict(run=run, t=int(t), y=bool(src["label"][j]))
        for name, X in S.items():
            x = X[k].astype(float)
            row[f"P1|{name}"] = float(np.abs(x - c)[m1].mean())
            row[f"P2|{name}"] = float(np.abs(x - c)[m2].mean()) if m2.any() else 0.0
            row[f"P3|{name}"] = float((1 - (F[name][k] * F["cur"][k]).sum(-1)).cpu().numpy()[mp].mean()) if mp.any() else 0.0
            g1, g2 = (cv2.cvtColor(v.astype(np.uint8), cv2.COLOR_RGB2GRAY) for v in (z["cur"][k], X[k]))
            fl = np.linalg.norm(cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0), axis=-1)
            row[f"P4|{name}"] = float(fl[m2].mean()) if m2.any() else 0.0
        rows.append(row)
y = np.array([r["y"] for r in rows])
table = {k: auroc([r[k] for r in rows], y) for k in rows[0] if k not in ("run", "t", "y")}
out = dict(stage=stage, n=len(rows), n_pos=int(y.sum()), auroc=table)
print(json.dumps(out, indent=1))
json.dump(dict(summary=out, rows=rows), open(os.path.join(D, f"score_cosmos15_{stage}.json"), "w"))
