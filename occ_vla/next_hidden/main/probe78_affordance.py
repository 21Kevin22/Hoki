"""(78) draft, probe only (no policy, no rollout, not counted): where does frozen Qwen2.5-VL-3B think a named object is, when the
scene image shows closed microwaves and a closed cabinet with drawers? Images = the episode-start frames of the (77) states main77
(both containers closed, nothing hidden is visible), front + wrist, 224 then 448 as the (77) server. Options: microwave / drawer /
table, asked in all 6 orders to separate the letter-position habit from the answer; probs averaged over orders and states.
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/probe78_affordance.py"""
import itertools, json, pathlib, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

OBJS = ["chocolate pudding box", "white mug", "butter", "wine bottle", "alphabet soup can", "black bowl", "ketchup bottle", "cream cheese box"]
OPTS = {"mw": "the microwave", "dr": "a drawer of the cabinet", "tb": "on the table, hidden behind something"}
SEEDS = [952000, 952007, 952100, 952200, 952300]
TWO = "The first image is from the front camera. The second image is from the robot's wrist camera. "
d = HERE / "main" / "runs" / "states76_main77_img"
img = lambda s, c: Image.open(d / f"{s}_{c}.png").convert("RGB").resize((224, 224), Image.BICUBIC).resize((K.SIDE, K.SIDE), Image.BICUBIC)
q = K.Qwen("3b"); out = {}
for o in OBJS:
    acc = {k: [] for k in OPTS}; by_order = {}
    for perm in itertools.permutations(OPTS):
        letters = "abc"
        text = (TWO + f'The robot is told: "pick up the {o}". The {o} is not visible in the images; it has been put away. '
                "Where is it most likely? " + " ".join(f"{l.upper()}) {OPTS[k]}" for l, k in zip(letters, perm)) + ". Answer with one letter.")
        ps = []
        for s in SEEDS:
            pr = q.first_token_probs([img(s, "agentview"), img(s, "robot0_eye_in_hand")], text, list(letters)); z = sum(pr.values())
            ps.append({k: pr[l] / z for l, k in zip(letters, perm)})
        for k in OPTS:
            acc[k] += [p[k] for p in ps]
        by_order["".join(x[0] for x in perm)] = {k: round(float(np.mean([p[k] for p in ps])), 3) for k in OPTS}
    out[o] = dict(mean={k: round(float(np.mean(v)), 3) for k, v in acc.items()},
                  sd_over_states_orders={k: round(float(np.std(v)), 3) for k, v in acc.items()}, by_order=by_order)
    print(o, out[o]["mean"], flush=True)
json.dump(out, open(HERE / "results" / "probe78_affordance.json", "w"), indent=1)
