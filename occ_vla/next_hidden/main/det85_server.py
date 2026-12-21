"""PREREG (85) stage 1: plan (1) detector server (detector M, .venv_yolo). Same predict call as roles71.stage_infer / infer85.py:
the frame is written to a png and predicted from that file (imgsz 256, conf 0.05 saved, retina masks), so the input path is the
one the gates used. Request dict(op="det", png=<bytes>, name=<stem>[, masks=True]) -> dict(cls=[...], conf=[...], xyxy=[...], weights_md5).
  CUDA_VISIBLE_DEVICES=<g> .venv_yolo/bin/python main/det85_server.py --weights main/yolo85/M/weights/best.pt --port 6085 --tmp <dir>"""
import argparse, hashlib, os, sys

import numpy as np
from multiprocessing.connection import Listener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roles71 as R

ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--port", type=int, default=6085)
ap.add_argument("--tmp", required=True)
a = ap.parse_args(); os.makedirs(a.tmp, exist_ok=True)
from ultralytics import YOLO
model = YOLO(a.weights); names = model.names
wmd5 = hashlib.md5(open(a.weights, "rb").read()).hexdigest()
print("det85 ready", wmd5, flush=True)
with Listener(("127.0.0.1", a.port), authkey=b"d85") as L:
    while True:
        c = L.accept()
        try:
            q = c.recv()
            p = os.path.join(a.tmp, os.path.basename(q.get("name", "frame")) + ".png")
            open(p, "wb").write(q["png"])
            r = model.predict(p, imgsz=R.SIDE, conf=0.05, retina_masks=True, verbose=False, device=0)[0]
            out = dict(cls=[names[int(k)] for k in r.boxes.cls.cpu().numpy()], conf=[float(x) for x in r.boxes.conf.cpu().numpy()],
                       xyxy=r.boxes.xyxy.cpu().numpy().tolist(), weights_md5=wmd5)
            if q.get("masks"):     # PREREG (85) suppl. 2: the masks too (bool, SIDE x SIDE, packed as roles71.stage_infer saves them)
                n = len(r.boxes)
                out["masks"] = [np.packbits(m.ravel()) for m in r.masks.data.cpu().numpy().astype(bool)] if n else []
            c.send(out)
        except Exception as e:
            c.send(dict(error=repr(e)[:300]))
        finally:
            c.close()
