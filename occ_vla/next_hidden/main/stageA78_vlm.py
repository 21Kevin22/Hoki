"""(78) stage A (analysis), VLM part. Draft v3 drafts/PREREG_78_split_hidden_draft.md. NOT frozen yet.
Kevin 2026-12-17 "その表で固定して準備に進んでください": cue table frozen in main/stim78_cues.json (md5 72da78c2...).
No robot, no policy: rendered images + frozen VLM only.

Parts (one record per question, appended to a jsonl so a stopped run resumes):
  pres  : yes/no per container, presentations text / fronts (render78_fronts idx 0,15,30) / orig (main77 seeds 952000,952100,952200),
          no cue. Preface "The {o} is not visible; it is inside one of the closed containers." (no "put away").
  mc    : descriptive 3-way microwave / drawer / table top, 6 orders, same presentations, preface "The {o} is not visible."
          Plural names (spoons, scissors, ...) use "are" / "they are".
          (a table option cannot follow the "inside a container" preface, so mc keeps probe78b's wording).
  graph : text scene graph, related pair next to A and unrelated "a stapler and a pile of folders" next to B != A (20 ordered pairs),
          cue versions non (no shared word) / ovl (one shared word), container orders fwd / rev, p(yes) for all 5 containers.
          New 20 objects only (LIBERO 8 have no frozen cues; their graph results are in probe78f).
Object sets: libero (8 + "item", smoke / descriptive), new (the frozen 20 + "item"). --set new needs STAGEA78_GO=1, i.e. only after
Kevin approves and stage A is frozen in PREREG_main.md (do not look at the new 20 before that).
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/stageA78_vlm.py --model 3b --set libero [--parts pres,mc] [--limit N]"""
import argparse, hashlib, itertools, json, os, pathlib, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

CUES_PATH = HERE / "main" / "stim78_cues.json"
CUES_MD5 = "72da78c2244de9d28d1805ab503e7544"
LIBERO = ["chocolate pudding box", "white mug", "butter", "wine bottle", "alphabet soup can", "black bowl", "ketchup bottle", "cream cheese box"]
CONT = {"mw_up": "upper microwave", "mw_lo": "lower microwave", "dr_top": "top drawer of the cabinet",
        "dr_mid": "middle drawer of the cabinet", "dr_bot": "bottom drawer of the cabinet"}
SCENE = ("On the table there are two microwaves stacked on top of each other (an upper one and a lower one) "
         "and a cabinet with three drawers (top, middle, bottom). All doors and drawers are closed. ")
PRE = {"text": SCENE,
       "fronts": "Both images show the same table: the first shows two stacked microwaves, the second a cabinet with three drawers. ",
       "orig": "The first image is from the front camera. The second image is from the robot's wrist camera. "}
MC_OPT = {"microwave": "in a microwave", "drawer": "in a drawer of the cabinet", "table": "on the table top"}
IDX = [0, 15, 30]; SEEDS = [952000, 952100, 952200]
PLURAL = {"spoons", "scissors", "batteries", "chopsticks", "measuring cups"}   # plural names take "are" / "they are"
V = lambda o, cap=False: ("Are" if cap else "are") if o in PLURAL else ("Is" if cap else "is")
IT = lambda o: "they are" if o in PLURAL else "it is"


def load_cues():
    raw = CUES_PATH.read_bytes()
    assert hashlib.md5(raw).hexdigest() == CUES_MD5, "stim78_cues.json changed after freezing"
    return json.loads(raw)


def images():
    d0 = HERE / "main" / "runs" / "states76_main77_img"; d1 = HERE / "main" / "runs" / "render78_fronts"
    fit = lambda p: Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC).resize((K.SIDE, K.SIDE), Image.BICUBIC)
    return {"text": [[]],
            "fronts": [[fit(d1 / f"{i}_mwfront.png"), fit(d1 / f"{i}_cabfront.png")] for i in IDX],
            "orig": [[fit(d0 / f"{s}_agentview.png"), fit(d0 / f"{s}_robot0_eye_in_hand.png")] for s in SEEDS]}


class Q(K.Qwen):
    """3B on cuda:0; 7B on GPU 0 with the last layers in CPU RAM (a GPU0+GPU1 split gave NaN logits on adam)."""
    def __init__(self, key):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            K.MODELS[key], revision=K.REVS[key], torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="cuda:0" if key == "3b" else "auto", max_memory=None if key == "3b" else {0: "13GiB", "cpu": "80GiB"}).eval()
        self.proc = AutoProcessor.from_pretrained(K.MODELS[key], revision=K.REVS[key], min_pixels=K.SIDE * K.SIDE, max_pixels=K.SIDE * K.SIDE)

    def _inp(self, imgs, text):
        if imgs:
            return super()._inp(imgs, text)
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.proc(text=[prompt], return_tensors="pt").to(self.model.device)


def jobs(objs, cues, parts):
    """Yield (key, imgs_ref, text, options). key is unique and stable, used for resuming."""
    for o in objs:
        for view in PRE:
            for k in range(1 if view == "text" else 3):
                if "pres" in parts:
                    for c, cn in CONT.items():
                        text = PRE[view] + f"The {o} {V(o)} not visible; {IT(o)} inside one of the closed containers. {V(o, True)} the {o} inside the {cn}? Answer yes or no."
                        yield ("pres", o, view, k, c), (view, k), text, ["yes", "no"]
                if "mc" in parts:
                    for perm in itertools.permutations(MC_OPT):
                        L = "ABC"; lines = " ".join(f"({L[i]}) {MC_OPT[p]}" for i, p in enumerate(perm))
                        text = PRE[view] + f"The {o} {V(o)} not visible. Where {V(o)} the {o} most likely? {lines} Answer with the letter."
                        yield ("mc", o, view, k, "".join(p[0] for p in perm)), (view, k), text, list("abc")  # lower: a/A summed, as probe78b/c
        if "graph" in parts and o in cues:
            fwd = list(CONT)
            for ver in ("non", "ovl"):
                for A in fwd:
                    for B in fwd:
                        if A == B:
                            continue
                        nb = {A: cues[o][ver], B: cues["__unrel__"]}
                        for oname, order in (("fwd", fwd), ("rev", fwd[::-1])):
                            g = "Scene graph of the table:\n" + "\n".join(
                                f"- {CONT[c]} (closed)" + (f"; next to it: {nb[c]}" if c in nb else "") for c in order) + "\n"
                            for c in fwd:
                                text = g + (f"The {o} {V(o)} not visible; {IT(o)} inside one of the closed containers. "
                                            f"{V(o, True)} the {o} inside the {CONT[c]}? Answer yes or no.")
                                yield ("graph", o, ver, f"{A}|{B}", oname, c), ("text", 0), text, ["yes", "no"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="3b", choices=["3b", "7b"])
    ap.add_argument("--set", default="libero", choices=["libero", "new"])
    ap.add_argument("--parts", default="pres,mc,graph")
    ap.add_argument("--limit", type=int, default=0, help="stop after N new questions (smoke test)")
    a = ap.parse_args()
    S = load_cues()
    if a.set == "new":
        assert os.environ.get("STAGEA78_GO") == "1", "new 20 objects: only after Kevin's approval and the stage A freeze"
        objs = [x["o"] for x in S["objects"]] + ["item"]
    else:
        objs = LIBERO + ["item"]
    cues = {x["o"]: {"non": x["non"], "ovl": x["ovl"]} for x in S["objects"]}; cues["__unrel__"] = S["unrelated"]
    parts = set(a.parts.split(","))
    out = HERE / "results" / f"stageA78_{a.model}_{a.set}.jsonl"
    done = set()
    if out.exists():
        done = {tuple(json.loads(l)["key"]) for l in out.open()}
    todo = [j for j in jobs(objs, cues, parts) if tuple(j[0]) not in done]
    print(f"{len(done)} done, {len(todo)} to do -> {out}", flush=True)
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        return
    IM = images(); q = Q(a.model)
    with out.open("a") as f:
        for n, (key, (view, k), text, opts) in enumerate(todo):
            pr = q.first_token_probs(IM[view][k], text, opts)
            vals = np.array([pr[x] for x in opts], dtype=float)
            assert np.all(np.isfinite(vals)), (key, pr)
            rec = {"key": list(key), "model": a.model, "probs": {x: float(pr[x]) for x in opts}}
            if opts == ["yes", "no"]:
                rec["p_yes"] = float(vals[0] / vals.sum())
            f.write(json.dumps(rec) + "\n"); f.flush()
            if n % 50 == 0:
                print(n, key, {x: round(float(pr[x]), 4) for x in opts}, flush=True)


if __name__ == "__main__":
    main()
