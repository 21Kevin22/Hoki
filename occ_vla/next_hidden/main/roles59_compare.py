"""PREREG (59) 追記 8 §3: privilege-free role grounding, compared OFFLINE on the dev step-20 frames (no policy).
Every method writes the same role record as roles59_offline.py, so main/d1_59.py scores it unchanged (D1 rule).
Stages (one --out dir per method):
  qwen   --model 3b|7b   (.venv_qwen37)  same prompt, decoding and pixels as roles59_offline.py stage qwen -> <out>/qwen59.json
  gdino                  (.venv_qwen37)  phrases from the instruction (parse_instruction, a fixed text rule, no simulator
                         info) -> Grounding DINO base, top-1 box per phrase -> <out>/qwen59.json (same layout, boxes in 256 px)
  molmo                  (.venv_molmo)   same phrases -> "Point to the <phrase>." -> first point -> <out>/points59.json
  sam                    (.venv_sam2)    roles59_offline.stage_sam (boxes -> SAM 2.1 masks)            -> <out>/<stem>.npz
  sampt                  (.venv_sam2)    points -> SAM 2.1 masks (multimask_output=False), else as sam -> <out>/<stem>.npz
Fixed before scoring: GDINO threshold 0.25 / text 0.25 (HF defaults); 'left'/'right' in a phrase -> among the boxes of the
bare noun (score >= 0.25) the one with the smallest / largest box-centre x; Molmo: same rule on all points it gives.
Usage (adam, in next_hidden_v59):
  python main/roles59_compare.py qwen --model 7b --frames main/step20_59/dev16_rule7 --out main/roles59/cmp_q7b
  python main/roles59_compare.py gdino --frames main/step20_59/dev16_rule7 --out main/roles59/cmp_gdino
  python main/roles59_compare.py sam  --frames main/step20_59/dev16_rule7 --out main/roles59/cmp_gdino"""
import argparse, hashlib, json, os, re, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roles59_offline as RO

QWEN = {"3b": ("Qwen/Qwen2.5-VL-3B-Instruct", None), "7b": ("Qwen/Qwen2.5-VL-7B-Instruct", None)}
GDINO = ("IDEA-Research/grounding-dino-base", None)
MOLMO = ("allenai/Molmo-7B-D-0924", "cab33fb7f1a40091911f81165f8481920621948f")
BOX_T, TEXT_T = 0.25, 0.25
SIDE = 256
CUT = r" (?:between|on|in|inside|from|next to|near|at) "


def head(np_):
    """Noun phrase without a trailing relation ('black bowl between the plate and the ramekin' -> 'black bowl')."""
    return re.split(CUT, np_.strip())[0].strip()


def parse_instruction(s):
    """LIBERO-style instruction -> dict(targets=[phrase], destinations=[phrase]). Text only, written before scoring."""
    s = s.lower().strip().rstrip(".")
    tg, ds, opened = [], [], None
    for c in re.split(r" and (?=(?:put|place|pick|open|turn) )", s):
        m = re.match(r"open the (.+)$", c)
        if m:
            opened = m.group(1); continue
        m = re.match(r"pick up the (.+)$", c)
        if m:
            tg.append(head(m.group(1))); continue
        m = re.match(r"place it (?:on top of|on|in|into|inside) the (.+)$", c)
        if m:
            ds.append(head(m.group(1))); continue
        m = re.match(r"put both the (.+?) and the (.+?) (?:on top of|on|in|into|inside) the (.+)$", c)
        if m:
            tg += [head(m.group(1)), head(m.group(2))]; ds.append(head(m.group(3))); continue
        m = re.match(r"put the (.+?) (?:on top of|to the right of|to the left of|on|in|into|inside) the (.+)$", c)
        if m:
            tg.append(head(m.group(1))); ds.append(head(m.group(2))); continue
        m = re.match(r"put the (.+?) inside$", c)
        if m and opened:
            tg.append(head(m.group(1))); ds.append(opened); continue
    uniq = lambda L: list(dict.fromkeys(L))
    return dict(targets=uniq(tg), destinations=uniq(ds))


def side_of(phrase):
    w = phrase.split()
    if w and w[0] in ("left", "right"):
        return w[0], " ".join(w[1:])
    return None, phrase


def pick(cands, side):
    """cands: [(score, (x, y) centre, payload)] -> payload of the top score, or of the left-/right-most if side is set."""
    if not cands:
        return None
    if side:
        c = sorted(cands, key=lambda t: t[1][0])
        return (c[0] if side == "left" else c[-1])[2]
    return max(cands, key=lambda t: t[0])[2]


def stage_qwen(a):
    RO.QWEN = QWEN[a.model][0]
    RO.stage_qwen(a)


def stage_gdino(a):
    import torch, transformers
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from huggingface_hub import snapshot_download
    path = snapshot_download(GDINO[0])
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to("cuda:0").eval()
    res, t0 = {}, time.time()
    for stem in RO.frames(a.frames):
        instr = str(np.load(stem + ".npz")["instruction"])
        ph = parse_instruction(instr)
        img = Image.open(stem + ".png").convert("RGB")
        out = dict(targets=[], destinations=[], reordered=0)
        det = {}
        for k in ("targets", "destinations"):
            for p in ph[k]:
                side, noun = side_of(p)
                inp = proc(images=img, text=noun + ".", return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    o = model(**inp)
                r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=BOX_T, text_threshold=TEXT_T,
                                                                target_sizes=[img.size[::-1]])[0]
                cands = [(s, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), [float(v) for v in b])
                         for s, b in zip(r["scores"].tolist(), r["boxes"].tolist())]
                b = pick(cands, side)
                det[p] = dict(n=len(cands), best=max([c[0] for c in cands], default=None))
                if b is not None:
                    out[k].append(dict(name=p, box=[min(max(v, 0.0), SIDE) for v in b]))
        parsed = out if (out["targets"] or out["destinations"]) else None
        res[os.path.basename(stem)] = dict(instruction=instr, phrases=ph, raw=json.dumps(det), parsed=parsed)
        print(os.path.basename(stem), ph, {k: len(v) for k, v in out.items() if k != "reordered"}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(model=GDINO[0], snapshot=os.path.basename(path), transformers=transformers.__version__, torch=torch.__version__,
                   threshold=BOX_T, text_threshold=TEXT_T, parser_md5=hashlib.md5(open(__file__, "rb").read()).hexdigest(),
                   seconds=round(time.time() - t0, 1), results=res), open(os.path.join(a.out, "qwen59.json"), "w"), indent=1)
    print("done", len(res), "no box", sum(v["parsed"] is None for v in res.values()), flush=True)


def stage_molmo(a):
    import torch, transformers
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
    proc = AutoProcessor.from_pretrained(MOLMO[0], revision=MOLMO[1], trust_remote_code=True, torch_dtype=torch.bfloat16,
                                         device_map="cuda:0")
    model = AutoModelForCausalLM.from_pretrained(MOLMO[0], revision=MOLMO[1], trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                 device_map="cuda:0").eval()
    res, t0 = {}, time.time()
    for stem in RO.frames(a.frames):
        instr = str(np.load(stem + ".npz")["instruction"])
        ph = parse_instruction(instr)
        img = Image.open(stem + ".png").convert("RGB")
        out, raws = dict(targets=[], destinations=[]), {}
        for k in ("targets", "destinations"):
            for p in ph[k]:
                side, noun = side_of(p)
                inp = proc.process(images=[img], text=f"Point to the {noun}.")
                inp = {kk: v.to(model.device).unsqueeze(0) for kk, v in inp.items()}
                inp["images"] = inp["images"].to(torch.bfloat16)
                with torch.no_grad():
                    o = model.generate_from_batch(inp, GenerationConfig(max_new_tokens=200, stop_strings="<|endoftext|>",
                                                                        do_sample=False), tokenizer=proc.tokenizer)
                txt = proc.tokenizer.decode(o[0, inp["input_ids"].size(1):], skip_special_tokens=True).strip()
                raws[p] = txt
                pts = [(float(x) * SIDE / 100, float(y) * SIDE / 100)
                       for x, y in re.findall(r'x\d*\s*=\s*"([-\d.]+)"\s+y\d*\s*=\s*"([-\d.]+)"', txt)]
                pts = [q for q in pts if 0 <= q[0] <= SIDE and 0 <= q[1] <= SIDE]
                q = pick([(-i, q, q) for i, q in enumerate(pts)], side)    # no score: first point, or left/right-most
                if q is not None:
                    out[k].append(dict(name=p, point=list(q)))
        res[os.path.basename(stem)] = dict(instruction=instr, phrases=ph, raw=raws,
                                           parsed=out if (out["targets"] or out["destinations"]) else None)
        print(os.path.basename(stem), {k: len(v) for k, v in out.items()}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(model=MOLMO[0], revision=MOLMO[1], transformers=transformers.__version__, torch=torch.__version__,
                   parser_md5=hashlib.md5(open(__file__, "rb").read()).hexdigest(), seconds=round(time.time() - t0, 1),
                   results=res), open(os.path.join(a.out, "points59.json"), "w"), indent=1)
    print("done", len(res), "no point", sum(v["parsed"] is None for v in res.values()), flush=True)


def stage_sampt(a):
    import torch
    from PIL import Image
    import sam2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from roles59_io import save_record
    J = json.load(open(os.path.join(a.out, "points59.json")))
    ck_md5 = hashlib.md5(open(RO.SAM_CKPT, "rb").read()).hexdigest()
    model = build_sam2(RO.SAM_CFG, RO.SAM_CKPT, device="cuda")
    pred, gen = SAM2ImagePredictor(model), SAM2AutomaticMaskGenerator(model)
    meta = dict(sam_ckpt_md5=ck_md5, sam_version=getattr(sam2, "__version__", "1.1.0"), torch=torch.__version__)
    log = {}
    for stem in RO.frames(a.frames):
        s = os.path.basename(stem)
        q = J["results"].get(s)
        rgb = np.array(Image.open(stem + ".png").convert("RGB"))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            auto = [np.asarray(x["segmentation"], bool) for x in gen.generate(rgb)]
            P = q and q["parsed"]
            tg, ds = [], []
            if P:
                pred.set_image(rgb)
                for key, L in (("targets", tg), ("destinations", ds)):
                    for it in P[key]:
                        mk, _, _ = pred.predict(point_coords=np.array([it["point"]], float), point_labels=np.array([1]),
                                                multimask_output=False)
                        L.append(np.asarray(mk[0] > 0, bool))
        status = "ok" if P and tg and ds else ("parse_fail" if not P else "empty_roles")
        save_record(os.path.join(a.out, s + ".npz"), status, rgb.shape[:2], targets=tg, dests=ds, auto=auto,
                    qwen_raw=json.dumps(q["raw"]) if q else "", **meta)
        log[s] = dict(status=status, n_targets=len(tg), n_dests=len(ds), n_auto=len(auto))
        print(s, log[s], flush=True)
    json.dump(dict(meta, results=log), open(os.path.join(a.out, "sam59.json"), "w"), indent=1)
    print("done", len(log), "not ok", sum(v["status"] != "ok" for v in log.values()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("qwen", "gdino", "molmo", "sam", "sampt", "parse"))
    ap.add_argument("--frames", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--model", default="3b", choices=tuple(QWEN)); ap.add_argument("--prompt-file", default="")
    a = ap.parse_args()
    if a.stage == "parse":
        for stem in RO.frames(a.frames):
            print(os.path.basename(stem), parse_instruction(str(np.load(stem + ".npz")["instruction"])))
    else:
        dict(qwen=stage_qwen, gdino=stage_gdino, molmo=stage_molmo, sam=RO.stage_sam, sampt=stage_sampt)[a.stage](a)
