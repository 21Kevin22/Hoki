#!/usr/bin/env python
"""PREREG (42) addendum 6 + 7: Grounding DINO (tiny). --task T3 (default): presence check on the opened frames (front
camera only). --task T1 (add. 7 item 4 (b)): handle baseline on the closed hidden images.

"present" = the highest DINO score among boxes for "a yellow and white mug." whose CENTRE lies inside the fixed rectangle
of the opened microwave (256 px image coordinates, after the [::-1, ::-1] flip) is >= threshold.
Rectangles and threshold are set on dev only, written to <root>/dino_config.json, and appended to PREREG_main.md
before test scoring. dev: --calib prints every item's best in-rectangle score and the accuracy for each candidate
threshold. add. 7 item 3: the threshold maximises dev BALANCED accuracy (ties -> the lower one); the score is also
used threshold-free (AUROC, in k42_analyze.py). test: --split test --final.
T1: for "microwave handle." the highest-scoring box whose centre lies inside the target microwave's body pixels (front
element segmentation, extras npz; never given to a VLM) -> its centre is the point (same distance/hit metrics as k42_vlm).

Run on dlsta GPU 3 (Kevin 2026-12-04):
  CUDA_VISIBLE_DEVICES=3 ~/slocal1/third_party/.venv_qwen37/bin/python main/k42_dino.py --split dev --calib
"""
import argparse, hashlib, json, os
import numpy as np
from PIL import Image

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODEL_REV = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
TEXT = "a yellow and white mug."
TEXT_T1 = "microwave handle."
SRC = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/k42")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--task", default="T3", choices=["T1", "T1nomask", "T3"])
    a = ap.parse_args()
    if a.task in ("T1", "T1nomask"):
        return run_t1(a)
    cfg = json.load(open(f"{a.root}/dino_config.json"))      # {"rect": {"upper": [x1,y1,x2,y2], "lower": [...]}, "threshold": t}
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    if a.split == "test":
        # scored ONCE with the dev-fixed config: its hash must be in PREREG_main.md, no overwrite
        if a.calib or not a.final or cfg.get("threshold") is None:
            raise SystemExit("test is scored once with the fixed dev config (threshold set): --split test --final")
        if h not in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PREREG_main.md")).read():
            raise SystemExit(f"dino config hash {h} is not in PREREG_main.md: append it before test scoring")
        if os.path.exists(f"{a.root}/dino/test/scores.json"):
            raise SystemExit("test already scored; not overwriting")
    print("dino config hash", h, flush=True)
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID, revision=MODEL_REV).to("cuda:0").eval()
    items = [i for i in json.load(open(f"{a.root}/items_{a.split}.json"))["items"] if i["test"] == "T3"]
    rows = []
    for it in items:
        img = Image.open(it["images"]["agentview"]).convert("RGB")
        inp = proc(images=img, text=TEXT, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.0, text_threshold=0.0,
                                                          target_sizes=[img.size[::-1]])[0]
        x1, y1, x2, y2 = cfg["rect"][it["opened"]]
        best, best_box = 0.0, None
        for s, b in zip(res["scores"].tolist(), res["boxes"].tolist()):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y2 and s > best:
                best, best_box = s, b
        rows.append(dict(id=it["id"], opened=it["opened"], truth=it["truth"], score=best, box=best_box))
    thr = cfg.get("threshold")
    summ = {}
    if a.calib:
        cands = sorted(set([0.0] + [round(r["score"], 4) for r in rows]))
        def bal(t):
            pos = [r for r in rows if r["truth"]]; neg = [r for r in rows if not r["truth"]]
            return (np.mean([r["score"] >= t for r in pos]) + np.mean([r["score"] < t for r in neg])) / 2
        accs = [(bal(t), t) for t in cands]
        best_acc = max(x[0] for x in accs)
        summ["calib"] = dict(best_bal_acc=best_acc, threshold=min(t for acc, t in accs if acc == best_acc),
                             scores_present=sorted(r["score"] for r in rows if r["truth"]),
                             scores_absent=sorted(r["score"] for r in rows if not r["truth"]))
    if thr is not None:
        for r in rows:
            r["answer"] = r["score"] >= thr; r["correct"] = r["answer"] == r["truth"]
        summ["T3"] = dict(threshold=thr,
                          present=f"{sum(r['correct'] for r in rows if r['truth'])}/{sum(r['truth'] for r in rows)}",
                          absent=f"{sum(r['correct'] for r in rows if not r['truth'])}/{sum(not r['truth'] for r in rows)}")
    os.makedirs(f"{a.root}/dino/{a.split}", exist_ok=True)
    json.dump(dict(summary=summ, config=cfg, config_hash=h, rows=rows, model=MODEL_ID, rev=MODEL_REV),
              open(f"{a.root}/dino/{a.split}/{'calib' if a.calib else 'scores'}.json", "w"), indent=1)
    print(json.dumps(summ), flush=True)


def run_t1(a):
    """add. 7 item 4 (b): no tunable setting (no threshold); dev and test run the same way, test once (no overwrite)."""
    import torch, sys
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from k42_vlm import point_metrics
    nomask = a.task == "T1nomask"    # add. 8 item 3 (b): no body pixels; the two best boxes, higher one = upper
    fn = f"{a.root}/dino/{a.split}/t1_handle{'_nomask' if nomask else ''}.json"
    if a.split == "test" and os.path.exists(fn):
        raise SystemExit("test T1 already scored; not overwriting")
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID, revision=MODEL_REV).to("cuda:0").eval()
    rows = []
    for it in [i for i in json.load(open(f"{a.root}/items_{a.split}.json"))["items"] if i["test"] == "T1"]:
        img = Image.open(it["images"]["agentview"]).convert("RGB")
        inp = proc(images=img, text=TEXT_T1, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.0, text_threshold=0.0,
                                                          target_sizes=[img.size[::-1]])[0]
        best, pt = -1.0, None
        cand = sorted(zip(res["scores"].tolist(), res["boxes"].tolist()), key=lambda x: -x[0])
        if nomask:
            two = []
            for sc, b in cand:          # best two boxes whose centres are > 10 px apart (no duplicates of one handle)
                c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                if all(np.hypot(c[0] - d[0], c[1] - d[1]) > 10 for _, d in two):
                    two.append((sc, c))
                if len(two) == 2:
                    break
            if len(two) == 2:
                two.sort(key=lambda x: x[1][1])          # smaller y = higher in the image = upper
                best, pt = two[0 if it["target"] == "upper" else 1]
        else:
            body = np.load(it["extras"])[f"mw_{it['target']}"]
            for sc, b in cand:
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                xi, yi = int(round(cx)), int(round(cy))
                if 0 <= xi < SRC and 0 <= yi < SRC and body[yi, xi] and sc > best:
                    best, pt = sc, (cx, cy)
        mask = np.load(it["handles"])[it["target"]]
        rows.append(dict(id=it["id"], test="T1", target=it["target"], mug_in=it["mug_in"], state=it["state"],
                         mug_mw=it.get("mug_mw"), handle_px=it["handle_px"], score=best if pt else None,
                         point_256=list(pt) if pt else None, parse=("dino_box" if pt else ("fewer_than_2_boxes" if nomask else "no_box_in_body")),
                         **point_metrics(pt, mask)))
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    json.dump(dict(rows=rows, text=TEXT_T1, model=MODEL_ID, rev=MODEL_REV), open(fn, "w"), indent=1, default=float)
    print(json.dumps({tg: dict(n=sum(r["target"] == tg for r in rows), hit2=sum(bool(r["hit2"]) for r in rows if r["target"] == tg))
                      for tg in ["upper", "lower"]}), flush=True)


if __name__ == "__main__":
    main()
