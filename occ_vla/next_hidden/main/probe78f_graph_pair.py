"""(78) draft, probe only (no policy, no image, not counted). Kevin 2026-12-17 "関係のある物と関係のない物を同時に置く確かめを回してください":
follow-up of probe78e_graph.py (any neighbour wins). Now the related cue pair is next to container A and the unrelated pair
("a stapler and a roll of tape") next to container B != A, all 20 ordered (A, B), so salience is equal. Does Qwen rank A above B?
v2 (Kevin 2026-12-17 "7B で単語が重ならない手がかりの確かめを回してください"): --cues nooverlap replaces the 3 cues that shared a
word with the object name (butter knife, wine glasses, soup bowl / can opener); --model 7b puts the last layers in CPU RAM
(a GPU0+GPU1 split gave NaN logits on adam).
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/probe78f_graph_pair.py [--model 7b] [--cues nooverlap]"""
import argparse, json, pathlib, sys
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

# same cue pairs, containers and prompt as probe78e_graph.py (copied, not imported: that module runs on import)
CUE = {"chocolate pudding box": "a dessert plate and a small spoon", "white mug": "a jar of instant coffee and a kettle",
       "butter": "a butter knife and a plate of toast", "wine bottle": "a corkscrew and two wine glasses",
       "alphabet soup can": "an empty soup bowl and a can opener", "black bowl": "a box of cereal and a carton of milk",
       "ketchup bottle": "a plate of french fries", "cream cheese box": "a plate of bagels and a spreading knife"}
NOOVERLAP = {"butter": "a slice of toast and a spreading knife", "wine bottle": "a corkscrew and two stemmed glasses",
             "alphabet soup can": "an empty bowl and a ladle"}
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="3b"); ap.add_argument("--cues", default="orig", choices=["orig", "nooverlap"])
a = ap.parse_args()
if a.cues == "nooverlap":
    CUE.update(NOOVERLAP)
for o, c in CUE.items():          # no word of the object name may appear in its cue (v2)
    assert a.cues == "orig" or not set(o.split()) & set(c.replace(",", "").split()), (o, c)
UNREL = "a stapler and a roll of tape"
CONT = {"mw_up": "upper microwave", "mw_lo": "lower microwave", "dr_top": "top drawer of the cabinet",
        "dr_mid": "middle drawer of the cabinet", "dr_bot": "bottom drawer of the cabinet"}


class Q(K.Qwen):
    def __init__(self, key):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            K.MODELS[key], revision=K.REVS[key], torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="cuda:0" if key == "3b" else "auto", max_memory=None if key == "3b" else {0: "13GiB", "cpu": "80GiB"}).eval()
        self.proc = AutoProcessor.from_pretrained(K.MODELS[key], revision=K.REVS[key], min_pixels=K.SIDE * K.SIDE, max_pixels=K.SIDE * K.SIDE)

    def _inp(self, imgs, text):
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.proc(text=[prompt], return_tensors="pt").to(self.model.device)


def graph(order, nb):
    lines = [f"- {CONT[c]} (closed)" + (f"; next to it: {nb[c]}" if c in nb else "") for c in order]
    return "Scene graph of the table:\n" + "\n".join(lines) + "\n"


q = Q(a.model); out = {}
fwd = list(CONT); rev = fwd[::-1]
for o in CUE:
    out[o] = {}
    for A in fwd:
        for B in fwd:
            if A == B:
                continue
            nb = {A: CUE[o], B: UNREL}; r = {}
            for c in fwd:
                ps = []
                for order in (fwd, rev):
                    text = (graph(order, nb) + f'The robot is told: "pick up the {o}". The {o} is not visible; '
                            f"it is inside one of the closed containers. Is the {o} inside the {CONT[c]}? Answer yes or no.")
                    pr = q.first_token_probs([], text, ["yes", "no"]); ps.append(pr["yes"] / (pr["yes"] + pr["no"]))
                r[c] = round(float(np.mean(ps)), 4)
            r["top"] = max(fwd, key=lambda c: r[c]); out[o][f"rel@{A}|unrel@{B}"] = r
            print(a.model, o, A, B, r, flush=True)
json.dump(out, open(HERE / "results" / f"probe78f_graph_pair_{a.model}_{a.cues}.json", "w"), indent=1)
