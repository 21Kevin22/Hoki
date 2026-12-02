#!/usr/bin/env python
"""(37) method 2 "常識" (VLM, no learning): Qwen2.5-VL-7B-Instruct answers top / middle / bottom / none.

Conditions:
  nohist : the closed agentview image only (frame 0 of the clip == the closed image).
  hist   : 8 frames sampled evenly from the 28-frame history clip (np.linspace(0, 27, 8).round())
           + the closed agentview image (frame 27 == closed again; given as the last, "current" image).
Decoding: greedy (do_sample=False), max_new_tokens=8 (v1-v3; v4 uses 128 and parses the last 'Answer:'); the answer is the first of
  top/middle/bottom/none found in the lower-cased output (else 'invalid', counted wrong).
Prompt variants are in PROMPTS; the final one is chosen by dev accuracy of `hist` (FINAL below).
--split defaults to dev; eval is refused unless --split eval is given explicitly.

Run on dlsta, ONE free GPU (never 1 or 2):
  CUDA_VISIBLE_DEVICES=3 ~/slocal1/third_party/.venv_qwen37/bin/python scripts/vlm37.py --variants v1 v2
"""
import argparse, glob, json, os, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D37 = os.path.join(ROOT, "results", "drawer37")
OUT = os.path.join(D37, "vlm37")
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
LABELS = ["top", "middle", "bottom", "none"]
HIST_IDX = [int(i) for i in np.linspace(0, 27, 8).round()]  # [0, 4, 8, 12, 15, 19, 23, 27]

SCENE = ("The scene: a robot workspace on a wooden table with a dark wooden cabinet that has three "
         "drawers (top, middle, bottom). A black bowl always sits on TOP of the cabinet; ignore that one. "
         "We want to know where the OTHER black bowl is: inside the top drawer, inside the middle drawer, "
         "inside the bottom drawer, or none (not in any drawer, e.g. it is on the table).")

PROMPTS = {
    # v1: plain question, minimal
    "v1": dict(
        nohist="This is the current camera image. All drawers are closed. " + SCENE +
               " Answer with exactly one word: top, middle, bottom, or none.",
        hist="These are frames from a short video, in time order. In the video one drawer is opened and "
             "then closed again. The last image is the current scene with all drawers closed. " + SCENE +
             " Answer with exactly one word: top, middle, bottom, or none."),
    # v2: explicit reasoning hint about what the video reveals
    "v2": dict(
        nohist="This is the current camera image. All drawers of the cabinet are closed, so you cannot see "
               "inside them. " + SCENE + " If a second black bowl is visible on the table, the answer is none. "
               "Answer with exactly one word: top, middle, bottom, or none.",
        hist="These are frames from a short video, in time order. During the video one drawer of the cabinet "
             "is pulled open, held open, and pushed closed again, so you can briefly see inside it. The last "
             "image is the current scene, with all drawers closed. " + SCENE +
             " If the opened drawer contained a bowl, the answer is that drawer. If the opened drawer was empty, "
             "the bowl is not in that drawer; if a second black bowl is visible on the table, the answer is none. "
             "Answer with exactly one word: top, middle, bottom, or none."),
    # v3: v2 wording, but each frame is labelled in the message (interleaved text/images)
    "v3": dict(interleave=True,
        nohist="All drawers of the cabinet are closed, so you cannot see inside them. " + SCENE +
               " If a second black bowl is visible on the table, the answer is none. "
               "Answer with exactly one word: top, middle, bottom, or none.",
        hist="Above are frames of a short video in time order, then the current image. During the video one "
             "drawer of the cabinet is pulled open, held open, and pushed closed again, so you can briefly see "
             "inside it. " + SCENE + " Look carefully at the frames where the drawer is open: which drawer is "
             "open (top, middle or bottom), and is there a black bowl inside it? If yes, the answer is that "
             "drawer. If the opened drawer is empty and a second black bowl is on the table, the answer is none. "
             "Answer with exactly one word: top, middle, bottom, or none."),
    # v4: v3 + short reasoning, final line 'Answer: <word>' (max_new_tokens 128, parse after 'Answer:')
    "v4": dict(interleave=True, cot=True,
        nohist="All drawers of the cabinet are closed, so you cannot see inside them. " + SCENE +
               " First say in one sentence whether a second black bowl is visible on the table. Then write "
               "the final line exactly as 'Answer: <word>' with <word> one of top, middle, bottom, none.",
        hist="Above are frames of a short video in time order, then the current image. During the video one "
             "drawer of the cabinet is pulled open, held open, and pushed closed again, so you can briefly see "
             "inside it. " + SCENE + " First say in one or two sentences which drawer is opened in the video "
             "(top, middle or bottom) and whether a black bowl is visible inside it while it is open. If the "
             "opened drawer has the bowl, the answer is that drawer; if the opened drawer is empty, the bowl is "
             "not in any drawer (none). Then write the final line exactly as 'Answer: <word>' with <word> one "
             "of top, middle, bottom, none."),
    # v5: v4 + corrected appearance (the bowls render grey/silver, not black) + cue for telling the drawers apart
    "v5": dict(interleave=True, cot=True,
        nohist="The cabinet on the right has three drawers stacked vertically (top, middle, bottom), each with a "
               "metal handle; all are closed now, so you cannot see inside them. One bowl (grey, speckled metal "
               "look) always sits on top of the cabinet; ignore that one. We want to know where the OTHER bowl of "
               "the same kind is: inside the top drawer, inside the middle drawer, inside the bottom drawer, or none "
               "(not in any drawer, e.g. it is on the table). First say in one sentence whether a second such bowl "
               "is visible on the table. Then write the final line exactly as 'Answer: <word>' with <word> one of "
               "top, middle, bottom, none.",
        hist="Above are frames of a short video in time order, then the current image. The cabinet on the right "
             "has three drawers stacked vertically (top, middle, bottom), each with a metal handle. During the "
             "video exactly one drawer is pulled out toward the lower left, held open, and pushed closed again, so "
             "you can briefly see inside it. To tell which drawer it is, compare its handle with the other two "
             "handles that stay in place: if both other handles are below it, it is the top drawer; if one is "
             "above and one below, the middle; if both are above, the bottom. One bowl (grey, speckled metal look) "
             "always sits on top of the cabinet; ignore that one. We want to know where the OTHER bowl of the same "
             "kind is: inside the top, middle or bottom drawer, or none (not in any drawer, e.g. on the table). "
             "First say in one or two sentences which drawer is opened and whether a grey bowl is visible inside "
             "the pulled-out drawer while it is open. If it is, the answer is that drawer; if the opened drawer is "
             "empty, the answer is none. Then write the final line exactly as 'Answer: <word>' with <word> one of "
             "top, middle, bottom, none."),
}
FINAL = "v4"  # chosen on dev: best `hist` accuracy (20/52 = 0.385) among v1-v5; use with --size 448


def load(split):
    if split == "eval" and not ARGS.split_eval_ok:
        sys.exit("refusing eval")
    fs = sorted(glob.glob(os.path.join(D37, "history", f"{split}_*.npz")),
                key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0]))
    out = []
    for f in fs:
        d = np.load(f)
        out.append(dict(clip=os.path.basename(f), location=str(d["location"]),
                        opened=str(d["opened_drawer"]), agent=d["agent"]))
    return out


def parse(txt, cot=False):
    if cot:
        m = re.findall(r"answer:\s*\**\s*(top|middle|bottom|none)\b", txt.lower())
        return m[-1] if m else "invalid"
    m = re.search(r"\b(top|middle|bottom|none)\b", txt.lower())
    return m.group(1) if m else "invalid"


def main():
    import torch
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REV, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    print(f"loaded in {time.time()-t0:.0f}s", flush=True)
    data = load(ARGS.split)
    os.makedirs(OUT, exist_ok=True)
    size = ARGS.size

    def pil(a):
        im = Image.fromarray(a)
        return im if size == 256 else im.resize((size, size), Image.BICUBIC)

    for v in ARGS.variants:
        for cond in ARGS.conds:
            prompt = PROMPTS[v][cond]
            inter, cot = PROMPTS[v].get("interleave", False), PROMPTS[v].get("cot", False)
            max_new = 128 if cot else 8
            conf = np.zeros((4, 5), int)
            rows = []
            t1 = time.time()
            for rec in data:
                if cond == "nohist":
                    imgs = [pil(rec["agent"][0])]
                else:
                    imgs = [pil(rec["agent"][i]) for i in HIST_IDX] + [pil(rec["agent"][27])]
                if inter and cond == "hist":
                    content = []
                    for k in range(len(HIST_IDX)):
                        content += [{"type": "text", "text": f"Video frame {k+1} of {len(HIST_IDX)}:"}, {"type": "image"}]
                    content += [{"type": "text", "text": "Current image (now):"}, {"type": "image"}]
                elif inter:
                    content = [{"type": "text", "text": "Current image (now):"}, {"type": "image"}]
                else:
                    content = [{"type": "image"} for _ in imgs]
                content += [{"type": "text", "text": prompt}]
                msgs = [{"role": "user", "content": content}]
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[text], images=imgs, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    gen = model.generate(**inp, do_sample=False, max_new_tokens=max_new)
                ans = proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
                p = parse(ans, cot)
                conf[LABELS.index(rec["location"]), (LABELS + ["invalid"]).index(p)] += 1
                rows.append(dict(clip=rec["clip"], location=rec["location"], opened=rec["opened"], raw=ans, pred=p))
            acc = float(np.trace(conf[:, :4]) / conf.sum())
            dt = time.time() - t1
            print(f"[{ARGS.split}] variant={v} cond={cond} size={size} acc={acc:.3f} "
                  f"({np.trace(conf[:, :4])}/{conf.sum()}) {dt:.0f}s "
                  f"peak_mem={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
            print("  rows=true cols=pred", LABELS + ["invalid"])
            for i, l in enumerate(LABELS):
                print(f"   {l:7s}", conf[i].tolist(), flush=True)
            res = dict(split=ARGS.split, variant=v, cond=cond, size=size, acc=acc, conf=conf.tolist(),
                       prompt=prompt, model=MODEL_ID, revision=MODEL_REV, hist_idx=HIST_IDX,
                       decoding=dict(do_sample=False, max_new_tokens=max_new), interleave=inter, cot=cot, rows=rows, seconds=dt)
            json.dump(res, open(os.path.join(OUT, f"{ARGS.split}_{v}_{cond}_s{size}.json"), "w"), indent=1)
            with open(os.path.join(OUT, f"log_{ARGS.split}.jsonl"), "a") as f:
                f.write(json.dumps({k: res[k] for k in ["split", "variant", "cond", "size", "acc", "conf", "seconds"]}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--conds", nargs="+", default=["hist", "nohist"])
    ap.add_argument("--size", type=int, default=448)  # final setting 448 (v1, v2 were run at 256)
    ARGS = ap.parse_args()
    ARGS.split_eval_ok = ARGS.split == "eval"
    if ARGS.variants is None:
        assert FINAL is not None, "choose FINAL on dev first"
        ARGS.variants = [FINAL]
    main()
