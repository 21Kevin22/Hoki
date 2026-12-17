"""(78) draft, probe only (no policy, no image, not counted). Kevin 2026-12-17 "場面グラフの確かめを 3B で回してください":
the scene is given as a text scene graph (5 closed containers + their neighbours). A cue pair related to the target object
(e.g. soup can -> "an empty soup bowl and a can opener") or an unrelated pair ("a stapler and a roll of tape") is put next to
ONE container (or nowhere). Per container p(yes) for "Is the {o} inside the {c}?". Does the top container follow the
related cue when it is moved, and not the unrelated one? Container listing order forward and reversed, averaged.
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/probe78e_graph.py"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

CUE = {"chocolate pudding box": "a dessert plate and a small spoon", "white mug": "a jar of instant coffee and a kettle",
       "butter": "a butter knife and a plate of toast", "wine bottle": "a corkscrew and two wine glasses",
       "alphabet soup can": "an empty soup bowl and a can opener", "black bowl": "a box of cereal and a carton of milk",
       "ketchup bottle": "a plate of french fries", "cream cheese box": "a plate of bagels and a spreading knife"}
UNREL = "a stapler and a roll of tape"
CONT = {"mw_up": "upper microwave", "mw_lo": "lower microwave", "dr_top": "top drawer of the cabinet",
        "dr_mid": "middle drawer of the cabinet", "dr_bot": "bottom drawer of the cabinet"}


class Q(K.Qwen):
    def _inp(self, imgs, text):
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.proc(text=[prompt], return_tensors="pt").to(self.model.device)


def graph(order, at, what):
    lines = []
    for c in order:
        s = f"- {CONT[c]} (closed)"
        if c == at:
            s += f"; next to it: {what}"
        lines.append(s)
    return "Scene graph of the table:\n" + "\n".join(lines) + "\n"


q = Q("3b"); out = {}
fwd = list(CONT); rev = fwd[::-1]
for o in CUE:
    out[o] = {}
    for kind, what in [("rel", CUE[o]), ("unrel", UNREL)]:
        for at in [None] + fwd:
            if kind == "unrel" and at is None:
                continue
            key = f"{kind}@{at}"; r = {}
            for c in fwd:
                ps = []
                for order in (fwd, rev):
                    text = (graph(order, at, what) + f'The robot is told: "pick up the {o}". The {o} is not visible; '
                            f"it is inside one of the closed containers. Is the {o} inside the {CONT[c]}? Answer yes or no.")
                    pr = q.first_token_probs([], text, ["yes", "no"]); ps.append(pr["yes"] / (pr["yes"] + pr["no"]))
                r[c] = round(float(np.mean(ps)), 4)
            r["top"] = max(fwd, key=lambda c: r[c]); out[o][key] = r
            print("3b", o, key, r, flush=True)
json.dump(out, open(HERE / "results" / "probe78e_graph_3b.json", "w"), indent=1)
