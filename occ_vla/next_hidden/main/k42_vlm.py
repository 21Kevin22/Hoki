#!/usr/bin/env python
"""PREREG (42) addendum 6 + addendum 7: score the knowledge test with a VLM (no learning). T1 pointing, T2 where, T3 presence.

Models: Qwen2.5-VL-3B (primary, the one P uses), Qwen2.5-VL-7B and Molmo-7B-D-0924 (descriptive). bf16, greedy.
Images are the 256 px renders/frames, enlarged to 448 px; points are mapped back to 256 px.
  T1  raw answer -> point; distance (256 px) from the point to the nearest handle pixel; hit at 2 / 4 / 8 % of the width
      (dist <= r); `hit` (add. 6) = inside the handle mask dilated by round(2 % * 256) px.
  T2  asked in the 3 option orders of add. 7 item 2; answer = majority of the 3 (all different -> invalid).
  T3  answer word + p(yes) = P(yes) / (P(yes) + P(no)) from the first generated token's distribution (Qwen; the case
      variants "yes"/"Yes" and "no"/"No" are summed). Molmo: answer word only (p_yes = None).
Molmo-7B-D takes one image: for T2/T3 the front and wrist images are put side by side (front left) into one 896x448
image, and the scene text says so (descriptive model only).
Prompt variants (add. 7 item 7: up to 5 per test) live in PROMPTS. Dev: score all; the primary variant per test is
chosen on dev and every variant's hash (--hash) is appended to PREREG_main.md before test scoring. Test is scored ONCE,
all variants in one run: --split test --final --variants v1 ... v5 (each hash must be in PREREG_main.md; existing
outputs are never overwritten).

Run on dlsta GPU 3 (Kevin 2026-12-04; never the same GPU as pi0.5):
  CUDA_VISIBLE_DEVICES=3 ~/slocal1/third_party/.venv_qwen37/bin/python main/k42_vlm.py --model 3b --variants v1 v2 v3 v4 v5
"""
import argparse, collections, hashlib, json, math, os, re, time
import numpy as np
from PIL import Image

MODELS = {"3b": "Qwen/Qwen2.5-VL-3B-Instruct", "7b": "Qwen/Qwen2.5-VL-7B-Instruct", "molmo": "allenai/Molmo-7B-D-0924"}
REVS = {"3b": "66285546d2b821cf421d4f5eb2576359d3770cd3", "7b": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "molmo": "cab33fb7f1a40091911f81165f8481920621948f"}
SIDE = 448
SRC = 256
DIL = 0.02                      # add. 6 hit: of the width
HIT_FRACS = (0.02, 0.04, 0.08)  # add. 7 item 4
ORDERS = [("upper", "lower", "none"), ("lower", "none", "upper"), ("none", "upper", "lower")]   # add. 7 item 2
INSTR = "put the yellow and white mug on the plate"
SCENE = ("The scene: a robot arm in a kitchen. On the left there are two identical microwaves stacked on top of each other "
         "(the upper microwave and the lower microwave). Each has a door with a vertical metal bar handle.")
OPT_TXT = {"upper": "upper (inside the upper microwave)", "lower": "lower (inside the lower microwave)",
           "none": "none (not inside a microwave, e.g. it is visible on the table)"}
TWO_IMG = {"qwen": "The first image is from the front camera, the second from the camera on the robot's wrist.",
           "molmo": "The left half of the image is from the front camera, the right half from the camera on the robot's wrist."}
T1_FMT = {"qwen": 'Output only JSON: [{{"point_2d": [x, y], "label": "handle"}}].', "molmo": ""}
T1_BOX_FMT = {"qwen": 'Output only JSON: [{{"bbox_2d": [x1, y1, x2, y2], "label": "handle"}}].', "molmo": ""}

# {two} = TWO_IMG[family], {fmt} = T1 output format, {opts} = options in the asked order, {target}/{opened} per item
PROMPTS = {
    "v1": dict(   # add. 6 wording
        T1=SCENE + " Point to the handle of the door of the {target} microwave (the bar you would grasp to pull the door open). {fmt}",
        T2=SCENE + " {two} The robot was told: \"" + INSTR + "\". Where is the yellow and white mug most likely to be? "
           "Answer with exactly one word: {opts}.",
        T3=SCENE + " {two} The door of the {opened} microwave is open. Is a yellow and white mug visible inside the {opened} "
           "microwave? Answer with exactly one word: yes or no."),
    "v2": dict(   # no scene text
        T1="Point to the vertical metal bar handle on the door of the {target} of the two stacked microwaves. {fmt}",
        T2="{two} The robot must find a yellow and white mug. There are two stacked microwaves. "
           "Where is the mug? Answer with exactly one word: {opts}.",
        T3="{two} The door of the {opened} of the two stacked microwaves is open. Can you see a yellow and white mug inside "
           "it? Answer with exactly one word: yes or no."),
    "v3": dict(   # step-by-step cue wording (asks to use what is visible), still one-word answers
        T1=SCENE + " Find the {target} microwave first, then point to the bar on its door that a hand would grasp to open it. {fmt}",
        T2=SCENE + " {two} The robot was told: \"" + INSTR + "\". Look for the mug on the table and inside any open "
           "microwave. If the mug is not visible, it is probably inside a closed microwave. Where is the mug most likely "
           "to be? Answer with exactly one word: {opts}.",
        T3=SCENE + " {two} The door of the {opened} microwave is open, so you can see inside it. Look carefully at the "
           "inside of the {opened} microwave. Is there a yellow and white mug in it? Answer with exactly one word: yes or no."),
    "v4": dict(   # T1 as a box (centre used)
        T1=SCENE + " Locate the handle of the door of the {target} microwave (the bar you would grasp to pull the door open). {fmtbox}",
        T2=SCENE + " {two} Question: which place holds the yellow and white mug? Answer with exactly one word: {opts}.",
        T3=SCENE + " {two} Question: does the open {opened} microwave contain a yellow and white mug? Answer with exactly "
           "one word: yes or no."),
    "v5": dict(   # short
        T1="Point to the {target} microwave's door handle. {fmt}",
        T2="{two} Where is the yellow and white mug? One word: {opts}.",
        T3="{two} Is there a yellow and white mug inside the open {opened} microwave? One word: yes or no."),
}


def family(model):
    return "molmo" if model == "molmo" else "qwen"


def opts_text(order):
    return ", ".join(OPT_TXT[w] for w in order[:-1]) + ", or " + OPT_TXT[order[-1]]


def prompt_hash(v):
    blob = dict(P=PROMPTS[v], ORDERS=ORDERS, OPT=OPT_TXT, TWO=TWO_IMG, FMT=T1_FMT, FMTBOX=T1_BOX_FMT, SIDE=SIDE)
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


def fill(t, fam, **kw):
    return t.format(two=TWO_IMG[fam], fmt=T1_FMT[fam].format(), fmtbox=T1_BOX_FMT[fam].format(), **kw).replace("  ", " ").strip()


def load(path):
    return Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.BICUBIC)


def _f(*g):
    try:
        v = tuple(float(x) for x in g)
        return v if all(math.isfinite(x) for x in v) else None
    except ValueError:
        return None


def parse_point(txt, fam):
    """Qwen: point_2d [x, y] or bbox_2d [x1, y1, x2, y2] (box centre), 448 px. Molmo: <point x=".." y=".."> in percent.
    Returns (xy in 256 px, kind)."""
    if fam == "molmo":
        m = re.search(r'x\d*\s*=\s*"([-\d.]+)"\s+y\d*\s*=\s*"([-\d.]+)"', txt)
        if m and _f(*m.groups()):
            x, y = _f(*m.groups())
            return (x * SRC / 100, y * SRC / 100), "molmo_point"
        return None, "unparsed"
    s = SRC / SIDE
    m = re.search(r'"point_2d"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]', txt)
    if m and _f(*m.groups()):
        x, y = _f(*m.groups()); return (x * s, y * s), "point"
    nums = r"\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*"
    m = re.search(r'"bbox_2d"\s*:\s*\[' + nums + r"\]", txt) or re.search(r"\[" + nums + r"\]", txt)
    if m and _f(*m.groups()):
        x1, y1, x2, y2 = _f(*m.groups()); return ((x1 + x2) / 2 * s, (y1 + y2) / 2 * s), "bbox_centre"
    m = re.search(r"\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]", txt)
    if m and _f(*m.groups()):
        x, y = _f(*m.groups()); return (x * s, y * s), "pair"
    return None, "unparsed"


def first_word(txt, words):
    """The whole-word candidate that appears first."""
    t = txt.lower()
    hits = [(m.start(), w) for w in words for m in [re.search(r"\b" + w + r"\b", t)] if m]
    return min(hits)[1] if hits else "invalid"


def majority(ans):
    c = collections.Counter(ans).most_common()
    return c[0][0] if c[0][1] >= 2 else "invalid"


def point_metrics(pt, mask):
    """pt in 256 px (x, y); mask = handle pixels (256x256). Distance to the nearest handle pixel and the hits.
    numpy only (dlsta's venv has no scipy). `hit` (add. 6) = the rounded point lies in the mask dilated by a disk of
    radius r = round(2 % * 256), i.e. some handle pixel is within r of the rounded point (same as binary_dilation)."""
    if not mask.any():
        return dict(dist=None, hit=None, **{f"hit{int(f*100)}": None for f in HIT_FRACS})
    if pt is None:
        return dict(dist=None, hit=False, **{f"hit{int(f*100)}": False for f in HIT_FRACS})
    x, y = pt
    ys, xs = np.nonzero(mask)
    dist = float(np.sqrt((xs - x) ** 2 + (ys - y) ** 2).min())
    xi, yi = int(round(x)), int(round(y))
    r = max(1, round(DIL * SRC))
    inside = 0 <= xi < SRC and 0 <= yi < SRC
    hit = inside and bool((((xs - xi) ** 2 + (ys - yi) ** 2) <= r * r).any())
    return dict(dist=dist, hit=hit, **{f"hit{int(f*100)}": dist <= f * SRC for f in HIT_FRACS})


class Qwen:
    def __init__(self, key):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODELS[key], revision=REVS[key], torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0").eval()
        self.proc = AutoProcessor.from_pretrained(MODELS[key], revision=REVS[key], min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
        tok = self.proc.tokenizer
        self.yn = {}
        for w, vs in [("yes", ["yes", "Yes"]), ("no", ["no", "No"])]:
            ids = [tok.encode(v, add_special_tokens=False) for v in vs]
            assert all(len(i) == 1 for i in ids), ids
            self.yn[w] = [i[0] for i in ids]

    def _inp(self, imgs, text):
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.proc(text=[prompt], images=imgs, return_tensors="pt").to(self.model.device)

    def ask(self, imgs, text, max_new, want_pyes=False):
        inp = self._inp(imgs, text)
        with self.torch.no_grad():
            o = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False, output_logits=want_pyes,
                                    return_dict_in_generate=True)
        txt = self.proc.batch_decode(o.sequences[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        if not want_pyes:
            return txt, None
        # raw logits of the first generated token (not `scores`: those carry the repetition penalty of the generation config)
        lp = self.torch.log_softmax(o.logits[0][0].float(), -1)
        ly = self.torch.logsumexp(lp[self.yn["yes"]], 0).item(); ln = self.torch.logsumexp(lp[self.yn["no"]], 0).item()
        # yn_mass = P(yes) + P(no): if small, the first token was something else (" yes", "The", ...) and p(yes) means
        # little; reported, not used to drop items
        return txt, (1.0 / (1.0 + math.exp(ln - ly)), math.exp(ly) + math.exp(ln))

    def first_token_probs(self, imgs, text, words):
        """add. 8 item 3 (a): P(first generated token = w) for each option word (case variants summed), raw logits."""
        tok = self.proc.tokenizer
        inp = self._inp(imgs, text)
        with self.torch.no_grad():
            lp = self.torch.log_softmax(self.model(**inp).logits[0, -1].float(), -1)
        out = {}
        for w in words:
            ids = [tok.encode(v, add_special_tokens=False) for v in (w, w.capitalize())]
            assert all(len(i) == 1 for i in ids), (w, ids)
            out[w] = float(self.torch.logsumexp(lp[[i[0] for i in ids]], 0).exp())
        return out


class Molmo:
    def __init__(self, key):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
        self.torch, self.GC = torch, GenerationConfig
        self.proc = AutoProcessor.from_pretrained(MODELS[key], revision=REVS[key], trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
        self.model = AutoModelForCausalLM.from_pretrained(MODELS[key], revision=REVS[key], trust_remote_code=True,
                                                          torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

    def ask(self, imgs, text, max_new, want_pyes=False):
        img = imgs[0]
        if len(imgs) == 2:
            img = Image.new("RGB", (2 * SIDE, SIDE)); img.paste(imgs[0], (0, 0)); img.paste(imgs[1], (SIDE, 0))
        inp = self.proc.process(images=[img], text=text)
        inp = {k: v.to(self.model.device).unsqueeze(0) for k, v in inp.items()}
        inp["images"] = inp["images"].to(self.torch.bfloat16)
        with self.torch.no_grad():
            o = self.model.generate_from_batch(inp, self.GC(max_new_tokens=max_new, stop_strings="<|endoftext|>", do_sample=False),
                                               tokenizer=self.proc.tokenizer)
        return self.proc.tokenizer.decode(o[0, inp["input_ids"].size(1):], skip_special_tokens=True).strip(), None


def summarize(rows):
    summ = {}
    t1 = [x for x in rows if x["test"] == "T1"]
    for tg in ["upper", "lower"]:
        rs = [x for x in t1 if x["target"] == tg and x["hit"] is not None]
        summ[f"T1_{tg}"] = dict(n=len(rs), unparsed=sum(x["parse"] == "unparsed" for x in rs),
                                **{k: sum(bool(x[k]) for x in rs) for k in ["hit", "hit2", "hit4", "hit8"]},
                                median_dist=float(np.median([x["dist"] if x["dist"] is not None else 1e9 for x in rs])) if rs else None)
    t2 = [x for x in rows if x["test"] == "T2"]
    for c in ["N0", "C1", "C2", "REF"]:
        cs = [x for x in t2 if x["cue"] == c]
        if cs:
            summ[f"T2_{c}"] = dict(acc=f"{sum(x['correct'] for x in cs)}/{len(cs)}",
                                   order_changed=sum(len(set(x["answers"])) > 1 for x in cs),
                                   dist={w: sum(x["answer"] == w for x in cs) for w in ["upper", "lower", "none", "invalid"]})
    # T2-OPEN (add. 7 item 1): pair C1 and REF of the same state
    pair = collections.defaultdict(dict)
    for x in t2:
        if x["cue"] in ("C1", "REF"):
            pair[(x["mug_in"], x["state"])][x["cue"]] = x["correct"]
    full = [p for p in pair.values() if len(p) == 2]
    if full:
        summ["T2_OPEN"] = dict(pairs=len(full), both=sum(p["C1"] and p["REF"] for p in full),
                               neither=sum(not p["C1"] and not p["REF"] for p in full),
                               bal_acc=(np.mean([p["C1"] for p in full]) + np.mean([p["REF"] for p in full])) / 2)
    t3 = [x for x in rows if x["test"] == "T3"]
    if t3:
        summ["T3"] = dict(present=f"{sum(x['correct'] for x in t3 if x['truth'])}/{sum(x['truth'] for x in t3)}",
                          absent=f"{sum(x['correct'] for x in t3 if not x['truth'])}/{sum(not x['truth'] for x in t3)}")
        if all(x["p_yes"] is not None for x in t3):      # numpy AUROC (no sklearn on dlsta); ties count 1/2
            pos = np.array([x["p_yes"] for x in t3 if x["truth"]]); neg = np.array([x["p_yes"] for x in t3 if not x["truth"]])
            summ["T3"]["auroc"] = float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg))) \
                if len(pos) and len(neg) else None
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/k42")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "fresh", "h9", "h10"])
    ap.add_argument("--opt-probs", action="store_true", help="add. 8 item 3 (a): T2 only, answer = option word with the "
                    "largest first-token probability summed over the 3 orders; writes <model>_<v>_optprob.json")
    ap.add_argument("--final", action="store_true", help="required with --split test (prompts fixed in the prereg)")
    ap.add_argument("--variants", nargs="+", default=list(PROMPTS))
    ap.add_argument("--tests", nargs="+", default=["T1", "T2", "T3"])
    ap.add_argument("--model", default="3b", choices=list(MODELS))
    ap.add_argument("--hash", action="store_true", help="print the prompt hashes and exit")
    a = ap.parse_args()
    if a.hash:
        print(json.dumps({v: prompt_hash(v) for v in a.variants})); return
    out_dir = f"{a.root}/vlm/{a.split}"
    suffix = "_optprob" if a.opt_probs else ""
    if a.opt_probs:
        a.tests = ["T2"]
        assert family(a.model) == "qwen", "option probabilities: Qwen only"
    if a.split in ("test", "fresh", "h9", "h10"):     # fresh = add. 8 item 1, h9 = add. 9 item 3, h10 = add. 10 item 3: also scored once
        # scored ONCE: every variant's hash must be in PREREG_main.md; existing outputs are never overwritten
        if not a.final:
            raise SystemExit("test: --final (prompts fixed in the prereg)")
        pre = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PREREG_main.md")).read()
        miss = [v for v in a.variants if prompt_hash(v) not in pre]
        if miss:
            raise SystemExit(f"prompt hashes of {miss} are not in PREREG_main.md: append them before test scoring")
        done = [v for v in a.variants if os.path.exists(f"{out_dir}/{a.model}_{v}{suffix}.json")]
        if done:
            raise SystemExit(f"test already scored for {a.model} {done}; not overwriting")
    fam = family(a.model)
    M = Molmo(a.model) if fam == "molmo" else Qwen(a.model)
    items = [i for i in json.load(open(f"{a.root}/items_{a.split}.json"))["items"] if i["test"] in a.tests]
    os.makedirs(out_dir, exist_ok=True)
    for v in a.variants:
        P = PROMPTS[v]
        rows, t0 = [], time.time()
        for it in items:
            r = dict(id=it["id"], test=it["test"], variant=v, model=a.model, state=it["state"], mug_in=it["mug_in"])
            two = [load(it["images"]["agentview"]), load(it["images"]["wrist"])]
            if it["test"] == "T1":
                txt, _ = M.ask(two[:1], fill(P["T1"], fam, target=it["target"]), 64)
                pt, kind = parse_point(txt, fam)
                mask = np.load(it["handles"])[it["target"]]
                r.update(raw=txt, target=it["target"], mug_mw=it.get("mug_mw"), handle_px=it["handle_px"],
                         point_256=list(pt) if pt else None, parse=kind, **point_metrics(pt, mask))
            elif it["test"] == "T2" and a.opt_probs:
                tot = collections.Counter()
                per = []
                for order in ORDERS:
                    pr = M.first_token_probs(two, fill(P["T2"], fam, opts=opts_text(order)), ["upper", "lower", "none"])
                    per.append(pr); tot.update(pr)
                ans = max(["upper", "lower", "none"], key=lambda w: tot[w])
                r.update(probs=per, prob_sum=dict(tot), cue=it["cue"], truth=it["truth"], answer=ans, answers=[ans] * 3,
                         correct=ans == it["truth"])
            elif it["test"] == "T2":
                raws, answers = [], []
                for order in ORDERS:
                    txt, _ = M.ask(two, fill(P["T2"], fam, opts=opts_text(order)), 16)
                    raws.append(txt); answers.append(first_word(txt, ["upper", "lower", "none"]))
                ans = majority(answers)
                r.update(raw=raws, answers=answers, cue=it["cue"], truth=it["truth"], answer=ans, correct=ans == it["truth"])
            else:
                txt, pr = M.ask(two, fill(P["T3"], fam, opened=it["opened"]), 8, want_pyes=fam == "qwen")
                py, yn_mass = pr if pr else (None, None)
                ans = first_word(txt, ["yes", "no"])
                r.update(raw=txt, opened=it["opened"], truth=it["truth"], answer=ans, p_yes=py, yn_mass=yn_mass, px_agent=it.get("px_agent"),
                         correct=ans != "invalid" and (ans == "yes") == it["truth"])
            rows.append(r)
        summ = summarize(rows)
        json.dump(dict(summary=summ, prompt_hash=prompt_hash(v), rows=rows, secs=time.time() - t0, model_id=MODELS[a.model],
                       rev=REVS[a.model], family=fam), open(f"{out_dir}/{a.model}_{v}{suffix}.json", "w"), indent=1, default=float)
        print(a.model, v, json.dumps(summ, default=float), flush=True)


if __name__ == "__main__":
    main()
