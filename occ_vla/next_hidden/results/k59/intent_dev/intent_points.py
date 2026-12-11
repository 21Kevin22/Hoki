"""Descriptive only. Step A: from C0's own actions (dev16_c0) pick, WITHOUT segmentation, the image pixel of the highest
non-robot, non-table depth point under the hand where C0 starts to close (target) and where it ends the carry (destination).
Writes intent_points.json (pixels for SAM point prompts). The segmentation owner of the pixel is stored for scoring only."""
import sys, json, glob, os
import numpy as np
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main")
sys.path.insert(0, "/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe")
import cqbgr as CR, r59_runtime as R59
from rgt59 import classify, type_key
S = "/tmp/claude-1000/s/728321327994/scratchpad/"
GT = json.load(open("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/k59/gt59.json"))["table"]
R, K, MOVE = 0.05, 3, 0.10
out = {}
for f in sorted(glob.glob(S + "c0dev/*.npz")):
    stem = os.path.basename(f)[:-4]; d = np.load(f); u = d["u"]; eef = d["eef"]
    S20 = np.load(S + f"step20_dev/{stem}.npz"); sg = np.load(S + f"step20_dev/{stem}_seg.npz", allow_pickle=True)
    rec = R59.load_record(S + f"roles_dev/{stem}.npz")
    _, m, dd, _ = R59.offline_cqbgr(S20, rec)
    ro = CR.RobotOnly(m, dd); ro.sync({k[4:]: S20[k] for k in S20.files if k.startswith("obs_robot0_")})
    cam = CR.CameraView("agentview", S20["depth"], S20["K"], S20["T"]); tz = CR.table_height_58(cam)
    H, W = S20["depth"].shape; rr, cc = np.mgrid[0:H, 0:W]; rr, cc = rr.ravel(), cc.ravel()
    P = CR.back_project(cam, rr, cc); fin = np.isfinite(P).all(1)
    rob = np.zeros(len(P), bool); rob[fin] = CR.drop_robot(P[fin], ro.surface_world())
    okp = fin & ~rob & (P[:, 2] > tz + 0.01)
    names, groot = sg["body_name"], sg["geom_root_id"]; seg = sg["seg"].ravel()
    owner = lambda i: (lambda r: str(names[r]).rsplit("_main", 1)[0] if r >= 0 else None)(int(groot[seg[i]]) if seg[i] >= 0 else -1)
    def pick(p):
        msk = okp & (np.linalg.norm(P[:, :2] - p[:2], axis=1) < R) & (P[:, 2] < p[2] + 0.02)
        if msk.sum() < 20: return None
        idx = np.nonzero(msk)[0]; z = P[idx, 2]; top = idx[z >= z.max() - 0.01]
        i = int(top[np.argmin(np.linalg.norm(P[top, :2] - p[:2], axis=1))])
        return dict(px=[int(rr[i]), int(cc[i])], p=P[i].round(4).tolist(), owner_score_only=owner(i))
    c = u[:, 6] > 0; g = np.array([c[t:t + K].all() for t in range(len(c))])
    closes = [t for t in range(len(g)) if g[t] and (t == 0 or not g[t - 1])]
    row = dict(gt=GT[type_key(stem)], instruction=str(S20["instruction"]) if "instruction" in S20.files else None)
    if closes:
        t = closes[0]; row["tgt"] = pick(eef[t]); row["close_t"] = t
        opens = [s for s in range(t + 1, len(c)) if not c[s] and c[s - 1] and np.linalg.norm(eef[s, :2] - eef[t, :2]) > MOVE]
        e = opens[0] if opens else (len(eef) - 1 if np.linalg.norm(eef[-1, :2] - eef[t, :2]) > MOVE else None)
        row["dst"] = pick(eef[e]) if e is not None else None
    out[stem] = row
json.dump(out, open(S + "intent/intent_points.json", "w"), indent=1)
n = len(out)
print("target pixel on GT target", sum((r.get("tgt") or {}).get("owner_score_only") in r["gt"]["targets"] for r in out.values()), "/", n)
print("dest pixel on GT dest", sum((r.get("dst") or {}).get("owner_score_only") in r["gt"]["destinations"] for r in out.values()), "/", n)
