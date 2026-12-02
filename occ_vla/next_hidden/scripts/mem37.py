#!/usr/bin/env python
"""(37) method 1 "覚える" (memory, no learning): image object detector on the history clip.

Rule (PREREG_main.md (37) addendum, 注意 2):
  answer = the drawer whose FIXED interior rectangle (agentview image, one per drawer)
  contains the centre of a bowl-sized (width <= MAX_W) 'bowl' detection with score >= THRESH
  in ANY hold-open frame;
  if several drawers fire, the one with the highest detection score; if none -> 'none'.

Stages:
  detect : run Grounding DINO on the hold-open frames, cache all raw detections (box_threshold 0.05)
  fit    : (dev only) derive the rectangles from detections in the opened drawer on dev clips
  score  : apply the FIXED rectangles + threshold (constants below), print accuracy/confusion,
           save an overlay image.
--split defaults to dev; eval is refused unless --split eval is given explicitly.

Run on Hinton CPU:  source /home/ubuntu/slocal1/third_party/stowsafe_env.sh
                    python scripts/mem37.py detect ; python scripts/mem37.py fit ; python scripts/mem37.py score
"""
import argparse, glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D37 = os.path.join(ROOT, "results", "drawer37")
OUT = os.path.join(D37, "mem37")
MODEL_ID = "IDEA-Research/grounding-dino-base"
MODEL_REV = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
TEXT = "a bowl."
HOLD_OPEN = [12, 13, 14, 15]          # 28-frame clip: closed 0-3, opening 4-11, hold-open 12-15, closing 16-23, closed 24-27
RAW_BOX_THRESHOLD = 0.05              # cache everything above this; the decision threshold is THRESH
LABELS = ["top", "middle", "bottom", "none"]

# ---- FIXED settings (decided on dev only; filled in after `fit`) ----
# rectangles in agentview pixels (x0, y0, x1, y1) of the 256x256 flipped policy view
# A detection "is in" a drawer if its box CENTRE lies in that drawer's rectangle and the box is bowl-sized
# (width <= MAX_W px; Grounding DINO also fires on the whole cabinet/drawer front with ~110-150 px boxes).
RECTS = {"top": (175, 125, 215, 148), "middle": (175, 148, 215, 167), "bottom": (175, 167, 215, 190)}
MAX_W = 70
THRESH = 0.07


def clips(split):
    if split == "eval" and not ARGS.split_eval_ok:
        sys.exit("refusing eval")
    fs = sorted(glob.glob(os.path.join(D37, "history", f"{split}_*.npz")),
                key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0]))
    return fs


def detect(split):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    torch.set_num_threads(16)
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID, revision=MODEL_REV).eval()
    res = []
    for f in clips(split):
        d = np.load(f)
        rec = dict(clip=os.path.basename(f), location=str(d["location"]), opened=str(d["opened_drawer"]), frames={})
        for t in HOLD_OPEN:
            img = Image.fromarray(d["agent"][t])
            inp = proc(images=img, text=TEXT, return_tensors="pt")
            with torch.no_grad():
                out = model(**inp)
            r = proc.post_process_grounded_object_detection(
                out, inp.input_ids, box_threshold=RAW_BOX_THRESHOLD, text_threshold=RAW_BOX_THRESHOLD,
                target_sizes=[img.size[::-1]])[0]
            rec["frames"][t] = [dict(box=[round(float(v), 1) for v in b], score=round(float(s), 4))
                                for b, s in zip(r["boxes"], r["scores"])]
        res.append(rec)
        print(rec["clip"], rec["location"], {t: len(v) for t, v in rec["frames"].items()}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"dets_{split}.json"), "w"), indent=1)


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def inside(c, r):
    return r[0] <= c[0] <= r[2] and r[1] <= c[1] <= r[3]


def predict(rec, rects, thr):
    best, best_s = "none", -1
    for t, dets in rec["frames"].items():
        for det in dets:
            if det["score"] < thr:
                continue
            if det["box"][2] - det["box"][0] > MAX_W:
                continue
            c = centre(det["box"])
            for k, r in rects.items():
                if inside(c, r) and det["score"] > best_s:
                    best, best_s = k, det["score"]
    return best


def report(dets, rects, thr, tag):
    conf = np.zeros((4, 4), int)
    preds = []
    for rec in dets:
        p = predict(rec, rects, thr)
        preds.append(p)
        conf[LABELS.index(rec["location"]), LABELS.index(p)] += 1
    acc = np.trace(conf) / conf.sum()
    print(f"[{tag}] thr={thr} acc={acc:.3f} ({np.trace(conf)}/{conf.sum()})")
    print("rows=true, cols=pred", LABELS)
    for i, l in enumerate(LABELS):
        print(f"  {l:7s}", conf[i].tolist())
    return acc, conf, preds


def fit(split):
    assert split == "dev", "fit only on dev"
    dets = json.load(open(os.path.join(OUT, "dets_dev.json")))
    # per drawer: centres of the top-scoring detection in clips where the bowl is IN the opened drawer
    # (location == opened), restricted to detections NOT on the cabinet top (exclude ones whose centre is
    # in the top 30% of where the cabinet-top bowl is: handled by taking the detection closest to the
    # per-drawer median after a first pass).
    cents = {k: [] for k in LABELS[:3]}
    for rec in dets:
        if rec["location"] == "none":
            continue
        for t, ds in rec["frames"].items():
            for det in ds:
                if det["score"] >= 0.3:
                    cents[rec["location"]].append(centre(det["box"]) + (det["score"],))
    for k, v in cents.items():
        v = np.array(v)
        print(k, len(v), "x range", v[:, 0].min(), v[:, 0].max(), "y range", v[:, 1].min(), v[:, 1].max())
    json.dump({k: np.array(v).tolist() for k, v in cents.items()}, open(os.path.join(OUT, "centres_dev.json"), "w"))


def overlay(split, rects):
    from PIL import Image, ImageDraw
    fs = clips(split)
    tiles = []
    pick = {}
    for f in fs:
        d = np.load(f)
        loc = str(d["location"])
        if loc != "none" and loc not in pick:
            pick[loc] = d["agent"][13]
    for loc in ["top", "middle", "bottom"]:
        im = Image.fromarray(pick[loc]).resize((512, 512))
        dr = ImageDraw.Draw(im)
        for k, r in rects.items():
            col = dict(top=(255, 0, 0), middle=(0, 255, 0), bottom=(0, 128, 255))[k]
            dr.rectangle([v * 2 for v in r], outline=col, width=3)
            dr.text((r[0] * 2 + 4, r[1] * 2 + 2), k, fill=col)
        dr.text((6, 6), f"dev, bowl in {loc}, hold-open frame 13", fill=(255, 255, 0))
        tiles.append(np.asarray(im))
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"overlay_rects_{split}.png")
    Image.fromarray(np.concatenate(tiles, 1)).save(p)
    print("saved", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["detect", "fit", "score", "sweep"])
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ARGS = ap.parse_args()
    ARGS.split_eval_ok = ARGS.split == "eval"
    if ARGS.stage == "detect":
        detect(ARGS.split)
    elif ARGS.stage == "fit":
        fit(ARGS.split)
    else:
        assert RECTS is not None and THRESH is not None, "fix RECTS/THRESH on dev first"
        if ARGS.stage == "sweep":
            assert ARGS.split == "dev"
            dets = json.load(open(os.path.join(OUT, "dets_dev.json")))
            for thr in [0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.15, 0.2]:
                report(dets, RECTS, thr, "dev sweep")
        else:
            dets = json.load(open(os.path.join(OUT, f"dets_{ARGS.split}.json")))
            acc, conf, preds = report(dets, RECTS, THRESH, ARGS.split)
            json.dump(dict(acc=acc, conf=conf.tolist(), labels=LABELS, preds=preds,
                           clips=[r["clip"] for r in dets], rects=RECTS, max_w=MAX_W, thresh=THRESH,
                           model=MODEL_ID, revision=MODEL_REV, text=TEXT, hold_open=HOLD_OPEN),
                      open(os.path.join(OUT, f"score_{ARGS.split}.json"), "w"), indent=1)
            overlay("dev", RECTS)
