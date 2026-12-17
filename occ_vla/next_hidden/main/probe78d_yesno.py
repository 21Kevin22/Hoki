"""(78) draft, probe only (no policy, not counted). Kevin 2026-12-17 "yes/no で入れ物ごとに聞く確かめも回してください":
score each container separately (no multiple choice): p(yes) for "Is the {o} inside {container}?", frozen Qwen2.5-VL-3B.
Objects: 8 + "item" (object-free reference for PMI-style normalisation). Cues: none / warm_ctx / store_ctx (as probe78c).
Images: orig (front + wrist), fronts (microwaves front, cabinet front); containers closed; states main77 idx 0,15,30.
p(yes) = P(yes)/(P(yes)+P(no)) of the first generated token, raw logits (K.Qwen.first_token_probs, case variants summed).
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/probe78d_yesno.py"""
import json, pathlib, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

OBJS = ["chocolate pudding box", "white mug", "butter", "wine bottle", "alphabet soup can", "black bowl", "ketchup bottle", "cream cheese box", "item"]
CONT = {"mw_up": "the upper microwave", "mw_lo": "the lower microwave", "dr_top": "the top drawer of the cabinet",
        "dr_mid": "the middle drawer of the cabinet", "dr_bot": "the bottom drawer of the cabinet"}
IDX = [0, 15, 30]; SEEDS = [952000, 952100, 952200]
CUES = {"none": lambda o: f'The robot is told: "pick up the {o}". The {o} is not visible. ',
        "warm_ctx": lambda o: f'The robot is told: "pick up the {o}". The {o} was just heated up and was left where it was heated. It is not visible. ',
        "store_ctx": lambda o: f'The robot is told: "pick up the {o}". The {o} was put away for storage. It is not visible. '}
PRE = {"orig": "The first image is from the front camera. The second image is from the robot's wrist camera. ",
       "fronts": "Both images show the same table. "}
d0 = HERE / "main" / "runs" / "states76_main77_img"; d1 = HERE / "main" / "runs" / "render78_fronts"
fit = lambda p: Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC).resize((K.SIDE, K.SIDE), Image.BICUBIC)
IMGS = {"orig": [[fit(d0 / f"{s}_agentview.png"), fit(d0 / f"{s}_robot0_eye_in_hand.png")] for s in SEEDS],
        "fronts": [[fit(d1 / f"{i}_mwfront.png"), fit(d1 / f"{i}_cabfront.png")] for i in IDX]}
q = K.Qwen("3b"); out = {}
for view in IMGS:
    for cue in CUES:
        key = f"{view}/{cue}"; out[key] = {}
        for o in OBJS:
            r = {}
            for c, cn in CONT.items():
                text = PRE[view] + CUES[cue](o) + f"Is the {o} inside {cn}? Answer yes or no."
                ps, ms = [], []
                for ims in IMGS[view]:
                    pr = q.first_token_probs(ims, text, ["yes", "no"]); z = pr["yes"] + pr["no"]
                    ps.append(pr["yes"] / z); ms.append(z)
                r[c] = round(float(np.mean(ps)), 4); r[c + "_mass"] = round(float(np.mean(ms)), 3)
            out[key][o] = r
            print("3b", key, o, {c: r[c] for c in CONT}, flush=True)
json.dump(out, open(HERE / "results" / "probe78d_yesno_3b.json", "w"), indent=1)
