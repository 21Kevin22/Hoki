"""Descriptive only (dev16_rule7, dev16_c0): which object is under the hand where C0 starts to close (target intent) and where it
ends the carry (destination intent)? Object identity read from the step-20 depth points under the hand (runtime-like); the
segmentation is used only to score."""
import sys, json, glob, os
import numpy as np
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/main")
sys.path.insert(0, "/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe")
from rgt59 import classify, type_key
from stowsafe.camera_geom import CameraView, back_project
S = "/tmp/claude-1000/s/728321327994/scratchpad/"
GT = json.load(open("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/k59/gt59.json"))["table"]
D1 = {r["stem"]: r for r in json.load(open("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/k59/d1_prompt0.json"))["states"]}
R = float(os.environ.get("R", "0.03")); K = int(os.environ.get("K", "3")); MOVE = float(os.environ.get("MOVE", "0.10"))
rows = []
for f in sorted(glob.glob(S + "c0dev/*.npz")):
    stem = os.path.basename(f)[:-4]; d = np.load(f); u = d["u"]; eef = d["eef"]; j = json.load(open(f[:-4] + ".json"))
    S20 = np.load(S + f"step20_dev/{stem}.npz"); sg = np.load(S + f"step20_dev/{stem}_seg.npz", allow_pickle=True)
    names, groot = sg["body_name"], sg["geom_root_id"]; seg = sg["seg"]
    pix_root = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
    cam = CameraView("agentview", S20["depth"], S20["K"], S20["T"])
    H, W = seg.shape; rr, cc = np.mgrid[0:H, 0:W]
    P = back_project(cam, rr.ravel(), cc.ravel()); own = pix_root.ravel()
    name = lambda r: str(names[r]).rsplit("_main", 1)[0]
    keep = np.array([r >= 0 and r != 0 and not classify(str(names[r]), r) for r in range(len(names))])
    okpix = (own >= 0) & keep[np.clip(own, 0, None)] & np.isfinite(P).all(1)
    def under(p, excl=()):
        m = okpix & (np.linalg.norm(P[:, :2] - p[:2], axis=1) < R) & (P[:, 2] < p[2] + 0.02)
        if not m.any(): return None
        v, c = np.unique(own[m], return_counts=True)
        if os.environ.get("PICK", "top") == "count":
            cand = [(n, name(r)) for r, n in zip(v, c) if name(r) not in excl]
        else:   # the highest object under the hand (an object on a shelf / stove beats the furniture), >= 20 points
            cand = [(float(np.percentile(P[m & (own == r), 2], 90)), name(r)) for r, n in zip(v, c) if name(r) not in excl and n >= 20]
        return max(cand)[1] if cand else None
    gt = GT[type_key(stem)]
    c = u[:, 6] > 0; g = np.array([c[t:t + K].all() for t in range(len(c))])
    closes = [t for t in range(len(g)) if g[t] and (t == 0 or not g[t - 1])]
    row = dict(stem=stem, success=j["success"], targets=gt["targets"], dests=gt["destinations"], qwen_ok=D1[stem]["roles_ok"])
    if closes:
        t = closes[0]; row["tgt"] = under(eef[t])
        opens = [s for s in range(t + 1, len(c)) if not c[s] and c[s - 1] and np.linalg.norm(eef[s, :2] - eef[t, :2]) > MOVE]
        e = opens[0] if opens else (len(eef) - 1 if np.linalg.norm(eef[-1, :2] - eef[t, :2]) > MOVE else None)
        row["dst"] = under(eef[e], excl=(row["tgt"],)) if e is not None else None
    rows.append(row)
json.dump(rows, open(S + "intent/intent_under_rows.json", "w"), indent=1)
def rate(rr, k, key): return f'{sum(r.get(k) in r[key] for r in rr)}/{len(rr)}'
for lab, rr in (("all", rows), ("success", [r for r in rows if r["success"]]), ("failed", [r for r in rows if not r["success"]])):
    print(f"{lab:8s} target {rate(rr,'tgt','targets'):7s} dest {rate(rr,'dst','dests'):7s} both {sum(r.get('tgt') in r['targets'] and r.get('dst') in r['dests'] for r in rr)}/{len(rr)}")
qw = [r for r in rows if not r["qwen_ok"]]
print("qwen-wrong states", len(qw), "intent target right", sum(r.get("tgt") in r["targets"] for r in qw), "both right", sum(r.get("tgt") in r["targets"] and r.get("dst") in r["dests"] for r in qw))
for r in rows:
    if r["success"] and not (r.get("tgt") in r["targets"] and r.get("dst") in r["dests"]): print("MISS(success)", r["stem"], r.get("tgt"), r["targets"], r.get("dst"), r["dests"])
