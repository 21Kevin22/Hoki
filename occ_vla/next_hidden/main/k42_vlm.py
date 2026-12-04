#!/usr/bin/env python
"""PREREG (42) addendum 6: score the knowledge test with Qwen2.5-VL (no learning). T1 pointing, T2 where, T3 presence.

Images are the 256 px renders/frames, enlarged to 448 px (as in P's check); a returned point is mapped back to 256 px and
tested against the handle mask dilated by 2 % of the width. Decoding greedy (do_sample=False). bf16, sdpa.
Prompt variants live in PROMPTS; the final one per test is fixed on dev and appended to PREREG_main.md before test scoring.
--split defaults to dev; test is scored once: --split test --final with ONE variant whose prompt hash
(printed by --hash) is already in PREREG_main.md; an existing test output is never overwritten.

Run on dlsta, GPU 3 (Kevin 2026-12-04; never the same GPU as pi0.5):
  CUDA_VISIBLE_DEVICES=<g> ~/slocal1/third_party/.venv_qwen37/bin/python main/k42_vlm.py --variants v1 --model 3b
"""
import argparse, json, os, re, time
import numpy as np
from PIL import Image

MODELS = {"3b": "Qwen/Qwen2.5-VL-3B-Instruct", "7b": "Qwen/Qwen2.5-VL-7B-Instruct"}
REVS = {"3b": "66285546d2b821cf421d4f5eb2576359d3770cd3", "7b": "cc594898137f460bfe9f0759e9844b3ce807cfb5"}
SIDE = 448
SRC = 256
DIL = 0.02  # of the width
SCENE = ("The scene: a robot arm in a kitchen. On the left there are two identical microwaves stacked on top of each other "
         "(the upper microwave and the lower microwave). Each has a door with a vertical metal bar handle.")
INSTR = "put the yellow and white mug on the plate"

PROMPTS = {
    "v1": dict(
        T1=SCENE + " Point to the handle of the door of the {target} microwave (the bar you would grasp to pull the door open). "
           'Output only JSON: [{{"point_2d": [x, y], "label": "handle"}}].',
        T2=SCENE + " The first image is from the front camera, the second from the camera on the robot's wrist. "
           "The robot was told: \"" + INSTR + "\". Where is the yellow and white mug most likely to be? "
           "Answer with exactly one word: upper (inside the upper microwave), lower (inside the lower microwave), "
           "or none (not inside a microwave, e.g. it is visible on the table).",
        T3=SCENE + " The first image is from the front camera, the second from the camera on the robot's wrist. "
           "The door of the {opened} microwave is open. Is a yellow and white mug visible inside the {opened} microwave? "
           "Answer with exactly one word: yes or no."),
}


def prompt_hash(v):
    import hashlib
    return hashlib.sha256(json.dumps(PROMPTS[v], sort_keys=True).encode()).hexdigest()[:16]


def load(path):
    return Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.BICUBIC)


def _f(*g):
    try:
        return tuple(float(x) for x in g)
    except ValueError:
        return None


def parse_point(txt):
    """Qwen2.5-VL native grounding: point_2d [x, y] or bbox_2d [x1, y1, x2, y2] (box centre). Returns (xy, kind)."""
    m = re.search(r'"point_2d"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]', txt)
    if m and _f(*m.groups()):
        return _f(*m.groups()), "point"
    nums = r"\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*"
    m = re.search(r'"bbox_2d"\s*:\s*\[' + nums + r"\]", txt) or re.search(r"\[" + nums + r"\]", txt)
    if m and _f(*m.groups()):
        x1, y1, x2, y2 = _f(*m.groups())
        return ((x1 + x2) / 2, (y1 + y2) / 2), "bbox_centre"
    m = re.search(r"\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]", txt)
    return (_f(*m.groups()), "pair") if m and _f(*m.groups()) else (None, "unparsed")


def first_word(txt, words):
    """The whole-word candidate that appears first (position of the whole-word match, not a substring)."""
    t = txt.lower()
    hits = [(m.start(), w) for w in words for m in [re.search(r"\b" + w + r"\b", t)] if m]
    return min(hits)[1] if hits else "invalid"


def dilate(mask, r):
    from scipy.ndimage import binary_dilation
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return binary_dilation(mask, structure=(xx ** 2 + yy ** 2) <= r * r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/k42")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--final", action="store_true", help="required with --split test (prompts fixed in the prereg)")
    ap.add_argument("--variants", nargs="+", default=["v1"])
    ap.add_argument("--tests", nargs="+", default=["T1", "T2", "T3"])
    ap.add_argument("--model", default="3b", choices=list(MODELS))
    ap.add_argument("--hash", action="store_true", help="print the prompt hashes and exit")
    a = ap.parse_args()
    if a.hash:
        print({v: prompt_hash(v) for v in a.variants}); return
    if a.split == "test":
        # scored ONCE with the prompt fixed in the prereg: one variant, its hash must be in PREREG_main.md, no overwrite
        if not a.final or len(a.variants) != 1:
            raise SystemExit("test: --final and exactly one (the preregistered) variant")
        h = prompt_hash(a.variants[0])
        if h not in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PREREG_main.md")).read():
            raise SystemExit(f"prompt hash {h} of {a.variants[0]} is not in PREREG_main.md: append it before test scoring")
        if os.path.exists(f"{a.root}/vlm/test/{a.model}_{a.variants[0]}.json"):
            raise SystemExit("test already scored for this model/variant; not overwriting")
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    mid = MODELS[a.model]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, revision=REVS[a.model], torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                               device_map="cuda:0").eval()
    proc = AutoProcessor.from_pretrained(mid, revision=REVS[a.model], min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
    items = [i for i in json.load(open(f"{a.root}/items_{a.split}.json"))["items"] if i["test"] in a.tests]
    out_dir = f"{a.root}/vlm/{a.split}"
    os.makedirs(out_dir, exist_ok=True)

    def ask(imgs, text, max_new):
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[prompt], images=imgs, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    for v in a.variants:
        P = PROMPTS[v]
        rows, t0 = [], time.time()
        for it in items:
            r = dict(id=it["id"], test=it["test"], variant=v, model=a.model)
            if it["test"] == "T1":
                txt = ask([load(it["images"]["agentview"])], P["T1"].format(target=it["target"]), 64)
                pt, kind = parse_point(txt)
                mask = np.load(it["handles"])[it["target"]]
                r.update(raw=txt, target=it["target"], handle_px=it["handle_px"], point_448=pt, parse=kind)
                if pt is None or it["handle_px"] == 0:
                    r["hit"] = None if it["handle_px"] == 0 else False
                else:
                    x, y = pt[0] * SRC / SIDE, pt[1] * SRC / SIDE
                    xi, yi = int(round(x)), int(round(y))
                    ok = 0 <= xi < SRC and 0 <= yi < SRC and bool(dilate(mask, max(1, round(DIL * SRC)))[yi, xi])
                    r.update(point_256=[x, y], hit=ok)
            elif it["test"] == "T2":
                txt = ask([load(it["images"]["agentview"]), load(it["images"]["wrist"])], P["T2"], 16)
                ans = first_word(txt, ["upper", "lower", "none"])
                r.update(raw=txt, cue=it["cue"], truth=it["truth"], answer=ans, correct=ans == it["truth"])
            else:
                txt = ask([load(it["images"]["agentview"]), load(it["images"]["wrist"])], P["T3"].format(opened=it["opened"]), 8)
                ans = first_word(txt, ["yes", "no"])
                r.update(raw=txt, opened=it["opened"], truth=it["truth"], answer=ans, correct=(ans == "yes") == it["truth"] and ans != "invalid")
            rows.append(r)
        fn = f"{out_dir}/{a.model}_{v}.json"
        summ = {}
        for t in ["T1", "T2", "T3"]:
            rs = [x for x in rows if x["test"] == t]
            if t == "T1":
                for tg in ["upper", "lower"]:
                    h = [x["hit"] for x in rs if x["target"] == tg and x["hit"] is not None]
                    summ[f"T1_{tg}"] = f"{sum(h)}/{len(h)}"
                    summ[f"T1_{tg}_unparsed"] = sum(x["parse"] == "unparsed" for x in rs if x["target"] == tg)
                summ["T1_no_handle_px"] = sum(x["hit"] is None for x in rs)
            elif t == "T2":
                for c in ["N0", "C1", "C2", "REF"]:
                    cs = [x for x in rs if x["cue"] == c]
                    if cs:
                        summ[f"T2_{c}"] = dict(acc=f"{sum(x['correct'] for x in cs)}/{len(cs)}",
                                               dist={w: sum(x["answer"] == w for x in cs) for w in ["upper", "lower", "none", "invalid"]})
            elif rs:
                summ["T3"] = dict(present=f"{sum(x['correct'] for x in rs if x['truth'])}/{sum(x['truth'] for x in rs)}",
                                  absent=f"{sum(x['correct'] for x in rs if not x['truth'])}/{sum(not x['truth'] for x in rs)}")
        json.dump(dict(summary=summ, prompt_hash=prompt_hash(v), rows=rows, secs=time.time() - t0, model_id=mid, rev=REVS[a.model]), open(fn, "w"), indent=1)
        print(v, json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
