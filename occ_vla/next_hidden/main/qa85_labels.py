"""PREREG (85) §2.3 check 3: one training image per task (the first train-split std state of each of the 40 plain-LIBERO tasks)
with its YOLO polygons and class names drawn -> <out>/qa85_<k>.png sheets of 8 (CPU, .venv_yolo has cv2).
  python main/qa85_labels.py <data dir> <out dir>"""
import glob, os, sys
import json
import cv2, numpy as np
d, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
names = json.load(open(os.path.join(d, "data85.json")))["classes"]   # same order as data.yaml names
pick = {}
for p in sorted(glob.glob(os.path.join(d, "images", "train", "SL_STD_*.png"))):
    t = os.path.basename(p).rsplit("_ep", 1)[0]
    pick.setdefault(t, p)
tiles = []
for t, p in sorted(pick.items()):
    im = cv2.imread(p); im = cv2.resize(im, (512, 512))
    for l in open(p.replace("/images/", "/labels/").replace(".png", ".txt")):
        v = l.split()
        if not v:
            continue
        c = int(v[0]); pts = (np.array(v[1:], float).reshape(-1, 2) * 512).astype(np.int32)
        col = tuple(int(x) for x in np.random.default_rng(c).integers(60, 255, 3))
        cv2.polylines(im, [pts], True, col, 2); cv2.putText(im, names[c], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    cv2.putText(im, t, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    tiles.append(im)
for k in range(0, len(tiles), 8):
    g = tiles[k:k + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[k:k + 8]))
    cv2.imwrite(os.path.join(out, f"qa85_{k // 8}.png"), np.vstack([np.hstack(g[:4]), np.hstack(g[4:])]))
print(len(tiles), "tasks")
