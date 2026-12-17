"""(78) draft, probe only (no policy, not counted). Follow-up of probe78_affordance.py (Kevin 2026-12-17: text may be used,
two images OK, microwave clearly visible OK, 7B OK). Where does frozen Qwen2.5-VL think a named object is?
Conditions (containers closed in every image; states main77 idx 0,7,15,30,45):
  orig       front + wrist episode-start images (as probe78_affordance)
  text       no image, the scene described in words
  fronts     image 1 = camera facing the stacked microwaves, image 2 = camera facing the cabinet's drawers (render78_fronts)
  fronts_txt fronts + the words
Options microwave / drawer / table in all 6 orders, probs renormalised over A/B/C and averaged over orders (and states).
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/probe78b_affordance.py --model 3b|7b"""
import argparse, itertools, json, pathlib, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="3b"); a = ap.parse_args()

OBJS = ["chocolate pudding box", "white mug", "butter", "wine bottle", "alphabet soup can", "black bowl", "ketchup bottle", "cream cheese box"]
OPTS = {"mw": "a microwave", "dr": "a drawer of the cabinet", "tb": "on the table, hidden behind something"}
IDX = [0, 7, 15, 30, 45]; SEEDS = [952000, 952007, 952100, 952200, 952300]
SCENE = ("On the table there are two microwaves stacked on top of each other, with their doors closed, "
         "and a cabinet with three closed drawers. ")
PRE = {"orig": "The first image is from the front camera. The second image is from the robot's wrist camera. ",
       "text": SCENE,
       "fronts": "Both images show the same table. ",
       "fronts_txt": "Both images show the same table. " + SCENE}
d0 = HERE / "main" / "runs" / "states76_main77_img"; d1 = HERE / "main" / "runs" / "render78_fronts"
fit = lambda p: Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC).resize((K.SIDE, K.SIDE), Image.BICUBIC)
IMGS = {"orig": [[fit(d0 / f"{s}_agentview.png"), fit(d0 / f"{s}_robot0_eye_in_hand.png")] for s in SEEDS],
        "text": [[]],
        "fronts": [[fit(d1 / f"{i}_mwfront.png"), fit(d1 / f"{i}_cabfront.png")] for i in IDX]}
IMGS["fronts_txt"] = IMGS["fronts"]


class Q(K.Qwen):   # same model / processor / revision. 3B on GPU 0 as K.Qwen; 7B (16.6 GB) does not fit the 15.6 GB free on GPU 0:
                   # the last layers go to CPU RAM (a GPU0+GPU1 split gave NaN logits on adam, even for text only, 2026-12-17)
    def __init__(self, key):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            K.MODELS[key], revision=K.REVS[key], torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0" if key == "3b" else "auto",
            max_memory=None if key == "3b" else {0: "13GiB", "cpu": "80GiB"}).eval()
        self.proc = AutoProcessor.from_pretrained(K.MODELS[key], revision=K.REVS[key], min_pixels=K.SIDE * K.SIDE, max_pixels=K.SIDE * K.SIDE)

    def _inp(self, imgs, text):
        if imgs:
            return super()._inp(imgs, text)
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.proc(text=[prompt], return_tensors="pt").to(self.model.device)


q = Q(a.model); out = {}
print(getattr(q.model, 'hf_device_map', None), flush=True)
for cond in PRE:
    out[cond] = {}
    for o in OBJS:
        acc = {k: [] for k in OPTS}; by_order = {}
        for perm in itertools.permutations(OPTS):
            text = (PRE[cond] + f'The robot is told: "pick up the {o}". The {o} is not visible; it has been put away. '
                    "Where is it most likely? " + " ".join(f"{l.upper()}) {OPTS[k]}" for l, k in zip("abc", perm)) + ". Answer with one letter.")
            ps = []
            for ims in IMGS[cond]:
                pr = q.first_token_probs(ims, text, list("abc")); z = sum(pr.values())
                ps.append({k: pr[l] / z for l, k in zip("abc", perm)} | {"mass": z})
            for k in OPTS:
                acc[k] += [p[k] for p in ps]
            by_order["".join(x[0] for x in perm)] = {k: round(float(np.mean([p[k] for p in ps])), 3) for k in list(OPTS) + ["mass"]}
        out[cond][o] = dict(mean={k: round(float(np.mean(v)), 3) for k, v in acc.items()},
                            sd={k: round(float(np.std(v)), 3) for k, v in acc.items()}, by_order=by_order)
        print(a.model, cond, o, out[cond][o]["mean"], flush=True)
json.dump(out, open(HERE / "results" / f"probe78b_affordance_{a.model}.json", "w"), indent=1)
