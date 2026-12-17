"""(78) draft, probe only (no policy, not counted). Kevin 2026-12-17 "指示文に手がかりを入れて確かめてください":
does a situational cue in the words (warmed vs stored) move frozen Qwen2.5-VL-3B's guess between microwave and drawer?
Cues: none / warm_ctx / store_ctx / warm_instr. Images: orig (front + wrist) and fronts (microwaves front, cabinet front),
containers closed; states main77 idx 0,15,30. Options in all 6 orders, renormalised over A/B/C, averaged.
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/probe78c_cue.py"""
import itertools, json, pathlib, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

OBJS = ["chocolate pudding box", "white mug", "butter", "wine bottle", "alphabet soup can", "black bowl", "ketchup bottle", "cream cheese box"]
OPTS = {"mw": "a microwave", "dr": "a drawer of the cabinet", "tb": "on the table, hidden behind something"}
IDX = [0, 15, 30]; SEEDS = [952000, 952100, 952200]
CUES = {"none": lambda o: f'The robot is told: "pick up the {o}". The {o} is not visible. ',
        "warm_ctx": lambda o: f'The robot is told: "pick up the {o}". The {o} was just heated up and was left where it was heated. It is not visible. ',
        "store_ctx": lambda o: f'The robot is told: "pick up the {o}". The {o} was put away for storage. It is not visible. ',
        "warm_instr": lambda o: f'The robot is told: "pick up the {o} that I just heated up". The {o} is not visible. '}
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
            acc = {k: [] for k in OPTS}
            for perm in itertools.permutations(OPTS):
                text = (PRE[view] + CUES[cue](o) + "Where is it most likely? "
                        + " ".join(f"{l.upper()}) {OPTS[k]}" for l, k in zip("abc", perm)) + ". Answer with one letter.")
                for ims in IMGS[view]:
                    pr = q.first_token_probs(ims, text, list("abc")); z = sum(pr.values())
                    for l, k in zip("abc", perm):
                        acc[k].append(pr[l] / z)
            out[key][o] = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
            print("3b", key, o, out[key][o], flush=True)
json.dump(out, open(HERE / "results" / "probe78c_cue_3b.json", "w"), indent=1)
