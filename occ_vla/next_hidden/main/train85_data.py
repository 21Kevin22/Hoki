"""PREREG (85) = train73_data.py with two additions (everything else unchanged):
  (a) --merge <merge85.json>: a class name listed there with merge=true (same .obj md5 as the plain object) becomes its base name
      (e.g. wine_bottle_obstacle -> wine_bottle). Without --merge: the (73) names.
  (b) several --frames dirs (the (71) SafeLIBERO training renders and the train85 plain-LIBERO renders); --exclude <prefix> drops
      stems starting with it (L-out: SL_STD_10_).
Original (73) docstring:
PREREG (73) = train71_data.py with ONE change: bodies outside rgt59.WS are KEPT (the WS filter dropped the goal_2 / goal_3
stoves, body x = -0.51, while they are visible in the image). Everything else as PREREG (71): YOLO segmentation labels from the step-20 renders of the TRAINING states (render59_step20.py default + --seg).
Ground-truth segmentation is used here only (training data); the role code never reads it.
Per state: element segmentation -> root body per pixel; drop rgt59.classify robot / table bodies and bodies outside rgt59.WS;
one mask per remaining root body (>= MIN_PX pixels); class name = body name without '_main' and a trailing '_<digits>'.
Split: state index ep % 10 == 9 -> val, else train. Polygon = the largest outer contour of the mask (cv2), normalised by 256.
Usage (.venv_yolo, CPU): python main/train73_data.py --frames main/step20_71/train71 --out main/yolo73/data"""
import argparse, glob, json, os, re, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rgt59 import classify

MIN_PX, SIDE = 20, 256


def cls_name(body):
    return re.sub(r"_\d+$", "", str(body).rsplit("_main", 1)[0])


MERGE = {}


def objects(seg_path):
    S = np.load(seg_path)
    seg, groot, names, bxpos = S["seg"], S["geom_root_id"], S["body_name"], S["body_xpos"]
    pix_root = np.where(seg >= 0, groot[np.clip(seg, 0, len(groot) - 1)], -1)
    out = []
    for r in sorted(int(x) for x in np.unique(pix_root) if x >= 0):
        if classify(str(names[r]), r):          # PREREG (73): no WS filter
            continue
        mk = pix_root == r
        if mk.sum() >= MIN_PX:
            c = cls_name(names[r])
            out.append((MERGE.get(c, c), mk))
    return out


def polygon(mk):
    cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    return c if len(c) >= 3 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--merge", default=""); ap.add_argument("--exclude", default="")
    a = ap.parse_args()
    if a.merge:
        MERGE.update({e["cls"]: e["base"] for e in json.load(open(a.merge)) if e["merge"]})
    segs = sorted(p for f in a.frames for p in glob.glob(os.path.join(f, "SL_*_seg.npz"))
                  if not (a.exclude and os.path.basename(p).startswith(a.exclude)))
    items = [(p, objects(p)) for p in segs]
    classes = sorted({c for _, ob in items for c, _ in ob})
    cid = {c: i for i, c in enumerate(classes)}
    n = dict(train=0, val=0); per_cls = {c: 0 for c in classes}; skipped = 0
    for sp in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", sp), exist_ok=True); os.makedirs(os.path.join(a.out, "labels", sp), exist_ok=True)
    for p, ob in items:
        stem = os.path.basename(p)[:-len("_seg.npz")]
        sp = "val" if int(stem.rsplit("_ep", 1)[1]) % 10 == 9 else "train"
        lines = []
        for c, mk in ob:
            poly = polygon(mk)
            if poly is None:
                skipped += 1; continue
            lines.append(f"{cid[c]} " + " ".join(f"{x / SIDE:.5f} {y / SIDE:.5f}" for x, y in poly))
            per_cls[c] += 1
        dst = os.path.join(a.out, "images", sp, stem + ".png")
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(p[:-len("_seg.npz")] + ".png"), dst)
        open(os.path.join(a.out, "labels", sp, stem + ".txt"), "w").write("\n".join(lines) + "\n")
        n[sp] += 1
    yaml = (f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))
    open(os.path.join(a.out, "data.yaml"), "w").write(yaml)
    stems = [os.path.basename(p)[:-len("_seg.npz")] for p, _ in items]
    assert len(stems) == len(set(stems)), "duplicate stems across --frames dirs"
    val_per_cls = {c: 0 for c in classes}
    for p, ob in items:
        if int(os.path.basename(p)[:-len("_seg.npz")].rsplit("_ep", 1)[1]) % 10 == 9:
            for c, _ in ob:
                val_per_cls[c] += 1
    json.dump(dict(classes=classes, n_images=n, instances_per_class=per_cls, val_instances_per_class=val_per_cls,
                   skipped_polygons=skipped, min_px=MIN_PX, frames=a.frames, merge=a.merge, exclude=a.exclude,
                   merged=MERGE, n_std=sum(s.startswith("SL_STD_") for s in stems), n_sl=sum(not s.startswith("SL_STD_") for s in stems)),
              open(os.path.join(a.out, "data85.json"), "w"), indent=1)
    print(json.dumps(dict(n_images=n, n_classes=len(classes), skipped=skipped)))


if __name__ == "__main__":
    main()
