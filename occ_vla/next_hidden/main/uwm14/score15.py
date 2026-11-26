"""PREREG (15): scorer x source grid. Run in .venv_uwm. Stage 'dev' scores only the 80 selection runs (C0/VIS) and
picks the best combination; stage 'test' (run only after 'dev') scores the 40 LOOK runs for every combination.
Sources: true (ceiling: VAE roundtrip of the true t+16 frame), U1 (14), U2 p50, U3 ens mean-score, U4 ens std-score,
U5 forward-minus-marginal, U6 latent diff. Scorers: P1 pixel (bystander mask), P2 pixel (mask minus robot at t+15),
P3 DINOv2 ViT-S/14 patch-feature cosine distance (P2 mask), P4 Farneback flow magnitude (P2 mask); P5 kinematic.
Usage: python score15.py dev|test [--device cuda]"""
import sys, os, glob, json, argparse
import numpy as np
import cv2, torch
from PIL import Image

HERE = "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden"
D = os.path.join(HERE, "main", "data14")
ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
SEL = ("C0_side9", "VIS_side9"); TEST = ("LOOK_main10",)
runs = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(D, "uwm", "*.npz")))
runs = [r for r in runs if r.startswith(SEL if a.stage == "dev" else TEST)]
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(a.device).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=a.device)[:, None, None]; STD = torch.tensor([0.229, 0.224, 0.225], device=a.device)[:, None, None]


def dil(m, k):
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0


def to224(mask):                       # 128 seg -> UWM domain (resize 240, center crop 224)
    im = cv2.resize(mask.astype(np.uint8), (240, 240), interpolation=cv2.INTER_NEAREST)
    return im[8:232, 8:232] > 0


def feats(imgs):                       # (B,224,224,3) uint8 -> (B,16,16,384) patch features
    x = torch.from_numpy(imgs).to(a.device).permute(0, 3, 1, 2).float() / 255
    x = (x - MEAN) / STD
    with torch.no_grad():
        f = dino.forward_features(x)["x_norm_patchtokens"]
    return torch.nn.functional.normalize(f, dim=-1).reshape(len(imgs), 16, 16, -1)


def flowmag(a_, b_):
    g1, g2 = cv2.cvtColor(a_, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b_, cv2.COLOR_RGB2GRAY)
    fl = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return np.linalg.norm(fl, axis=-1)


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    from scipy.stats import rankdata
    r = rankdata(s); p = y.sum(); q = (~y).sum()
    return float((r[y].sum() - p * (p + 1) / 2) / (p * q))


rows = []
for run in runs:
    src = np.load(os.path.join(D, run + ".npz")); u1 = np.load(os.path.join(D, "uwm", run + ".npz"))
    u = np.load(os.path.join(D, "uwm15", run + ".npz"))
    ts = list(src["t"]); n = len(ts)
    cur, true, p1 = u1["cur"], u1["fut"], u1["pred"]
    S = {"true": true, "U1": p1, "U2": u["p50"]}
    for k in range(4):
        S[f"E{k}"] = u["ens"][:, k]
    S["marg"] = u["marg"]
    F = {k: feats(v) for k, v in [("cur", cur)] + list(S.items())}
    for j in range(n):
        seg = src["seg"][j]
        m1 = to224(dil(seg == 3, 2) & (seg != 1) & (seg != 2))
        j15 = ts.index(ts[j] + 15) if ts[j] + 15 in ts else None
        rob = (src["seg"][j15] == 1) if j15 is not None else (seg == 1)
        m2 = m1 & ~to224(dil(rob, 3))
        if m1.sum() == 0:
            continue
        mp = cv2.resize(m2.astype(np.uint8), (16, 16), interpolation=cv2.INTER_AREA) > 0
        ml = cv2.resize(m2.astype(np.uint8), (28, 28), interpolation=cv2.INTER_AREA) > 0
        row = dict(run=run, t=int(ts[j]), y=bool(src["label"][j]))
        c = cur[j].astype(float)
        for name, X in S.items():
            x = X[j].astype(float)
            row[f"P1|{name}"] = float(np.abs(x - c)[m1].mean())
            row[f"P2|{name}"] = float(np.abs(x - c)[m2].mean()) if m2.any() else 0.0
            row[f"P3|{name}"] = float((1 - (F[name][j] * F["cur"][j]).sum(-1)).cpu().numpy()[mp].mean()) if mp.any() else 0.0
            row[f"P4|{name}"] = float(flowmag(cur[j], X[j])[m2].mean()) if m2.any() else 0.0
        lp, lc, lf = (u[k][j].astype(float) for k in ("lat_p", "lat_c", "lat_f"))
        row["U6|true"] = float(np.abs(lf - lc).mean(0)[ml].mean()) if ml.any() else 0.0
        row["U6|U1"] = float(np.abs(lp - lc).mean(0)[ml].mean()) if ml.any() else 0.0
        prop, act = src["proprio"][j], src["actions"][j]
        row["P5"] = float(prop[3] + 0.0127 * act[:, 1].sum())     # predicted eef y (depth into the microwave)
        rows.append(row)
# derived: U3 (mean over ensemble), U4 (std), U5 (forward minus marginal)
for r in rows:
    for P in ("P1", "P2", "P3", "P4"):
        e = [r[f"{P}|E{k}"] for k in range(4)]
        r[f"{P}|U3"] = float(np.mean(e)); r[f"{P}|U4"] = float(np.std(e)); r[f"{P}|U5"] = r[f"{P}|U1"] - r[f"{P}|marg"]
y = np.array([r["y"] for r in rows])
keys = [k for k in rows[0] if k not in ("run", "t", "y") and not k.split("|")[-1].startswith(("E", "marg"))]
table = {k: auroc([r[k] for r in rows], y) for k in keys}
out = dict(stage=a.stage, n=len(rows), n_pos=int(y.sum()), runs=len(runs), auroc=table)
if a.stage == "dev":
    cand = {k: v for k, v in table.items() if v is not None and "|" in k and "|true" not in k}   # P5 is a comparator, not selected
    out["selected"] = max(cand, key=lambda k: cand[k])
print(json.dumps(out, indent=1))
json.dump(dict(summary=out, rows=rows), open(os.path.join(D, f"score15_{a.stage}.json"), "w"))
