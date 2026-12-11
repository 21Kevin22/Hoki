"""PREREG (59) 追記 4 (adam, third_party/.venv_sam2): SAM 2.1 hiera-large point prompts at the d1i_59.py points pixels on the
step-20 front RGB. Target: multimask_output=False (key <stem>|tgt|<n>|single). Destination: multimask_output=True, all 3 masks
(keys <stem>|dst|<n>|0..2; d1i_59.py score picks the largest with area <= 25 %). n = grasp number (long tasks: 2).
Usage: python main/roles59_intent.py --points results/k59/d1i_points.json --frames main/step20_59/dev16_rule7 \
           --out results/k59/d1i_masks.npz"""
import argparse, hashlib, json, os

import numpy as np

SAM_CKPT = os.path.expanduser("~/local/sam2_ckpt/sam2.1_hiera_large.pt")
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True); ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(build_sam2(SAM_CFG, SAM_CKPT, device="cuda"))
    J = json.load(open(a.points)); M = {}
    for s, r in J.items():
        rgb = np.array(Image.open(os.path.join(a.frames, s + ".png")).convert("RGB"))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred.set_image(rgb)
            for k, multi in (("tgt", False), ("dst", True)):
                for n, pt in enumerate(r.get(k) or []):      # one point per grasp (long: 2nd target after placing)
                    if not pt:
                        continue
                    y, x = pt["px"]
                    mk, sc, _ = pred.predict(point_coords=np.array([[x, y]], float), point_labels=np.array([1]),
                                             multimask_output=multi)
                    if multi:
                        for i in range(len(mk)):
                            M[f"{s}|{k}|{n}|{i}"] = np.asarray(mk[i] > 0, bool)
                    else:
                        M[f"{s}|{k}|{n}|single"] = np.asarray(mk[0] > 0, bool)
        print(s, flush=True)
    M["sam_ckpt_md5"] = np.array(hashlib.md5(open(SAM_CKPT, "rb").read()).hexdigest())
    np.savez_compressed(a.out, **M)
    print("done", len(J))
