#!/usr/bin/env python
"""Videos only (not a preregistered analysis): dev T1-grasp, 5 conditions side by side for one hidden state.
Reads results/k42/grasp_video/<cond>/<lab>/state<k>_demo.npz (--record) and grasp/dev/points.json (the pointed pixel)."""
import json, sys
import numpy as np, cv2, imageio
R = "results/k42"
CONDS = [("gt", "GT handle"), ("molmo", "Molmo point"), ("qwen3b", "Qwen-3B point"), ("dino", "DINO box centre"), ("random", "random point")]
lab, k = sys.argv[1], int(sys.argv[2])
P = {(r["mug_in"], r["state"]): r for r in json.load(open(f"{R}/grasp/dev/points.json"))["rows"]}[(lab, k)]
vids, labels = [], []
import os
for c, name in CONDS:
    if not os.path.exists(f"{R}/grasp_video/{c}/{lab}/state{k}_demo.npz"):   # no 3D point / failed run
        ph_ = np.full((440, 384, 3), 255, np.uint8)
        cv2.putText(ph_, name + ": no run", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        vids.append([ph_]); continue
    d = np.load(f"{R}/grasp_video/{c}/{lab}/state{k}_demo.npz")
    fr = list(d["image"]) + [d["final_image"]]
    ph = json.load(open(f"{R}/grasp_video/{c}/{lab}/state{k}.json"))["summary"]["phases"]
    ok = ph.get("door_open_predicate", False); err = ph.get("bar0_err_m")
    pt = None if c == "gt" else P["points"][c]
    out = []
    for im in fr:
        im = cv2.resize(np.ascontiguousarray(im), (384, 384), interpolation=cv2.INTER_NEAREST)
        if pt:
            cv2.circle(im, (int(pt[0] * 1.5), int(pt[1] * 1.5)), 6, (255, 0, 0), 2)
        bar = np.full((56, 384, 3), 255, np.uint8)
        cv2.putText(bar, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        txt = ("door OPEN" if ok else "door NOT open") + ("" if err is None else f"  3D err {err*100:.1f} cm")
        cv2.putText(bar, txt, (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 0) if ok else (200, 0, 0), 1)
        out.append(np.concatenate([bar, im], 0))
    vids.append(out)
T = max(len(v) for v in vids)
frames = [np.concatenate([v[min(t, len(v) - 1)] for v in vids], 1) for t in range(T)]
fn = f"{R}/grasp_video/dev_{lab}_state{k}.mp4"
imageio.mimsave(fn, frames, fps=20, macro_block_size=1)
print(fn, T, "frames")
