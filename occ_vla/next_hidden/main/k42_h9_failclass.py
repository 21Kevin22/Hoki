"""(42) add. 9, descriptive only (Kevin 2026-12-04, item 1 / 4-A): why did the 24 H-GT runs end without env done?
Tracks the yellow mug in the agentview half of each h9 H-GT video (HSV threshold), relative to its position right after
the hand-over. A = mug never moved (< 8 px); B = moved but not near the plate at the end; C = near the plate (x > 100) at
the end but env done false. Runs where the mug is out of view at the end were checked by eye (upper 8, 18: still in the
microwave, hidden by the arm/door) and stay in A. Prints one line per failed run + counts."""
import json, glob, collections
import cv2, numpy as np


def track(p):
    cap = cv2.VideoCapture(p); A, W = [], []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        y = (h[..., 0] > 15) & (h[..., 0] < 35) & (h[..., 1] > 120) & (h[..., 2] > 80)
        a = y[:, :224]; ys, xs = np.nonzero(a); ok5 = a.sum() >= 5
        A.append((a.sum(), xs.mean() if ok5 else np.nan, ys.mean() if ok5 else np.nan)); W.append(y[:, 224:].mean())
    return np.array(A), np.array(W)


cnt = collections.Counter()
for f in sorted(glob.glob("results/k42/h9/H/gt/*/*_ho.json")):
    d = json.load(open(f))
    if d["success"]:
        continue
    A, W = track(f"results/k42/h9_video/gt/{d['label']}/state{d['state']}_ho.mp4")
    x = A[:, 1]; x0 = np.nanmedian(x[5:60]); dmax = np.nanmax(np.abs(x - x0))
    xend = np.nanmedian(x[-20:]) if np.isfinite(x[-20:]).any() else np.nan
    c = "A" if dmax < 8 else ("C" if np.isfinite(xend) and xend > 100 else "B")
    cnt[c] += 1
    print(d["label"], d["state"], c, f"maxmove={dmax:.1f}px", f"x_end={xend:.0f}", f"wrist_sees_mug={np.mean(W > .05):.2f}")
print(dict(cnt))
