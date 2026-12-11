"""PREREG (59) §2-§3: roles (Qwen2.5-VL-3B) and masks (SAM 2.1 hiera-large), once per state, BEFORE the runs (adam).
Input: the step-20 renders of render59_step20.py (<dir>/<stem>.png front RGB raw[::-1], <stem>.npz with the instruction).
  stage qwen  (third_party/.venv_qwen37): C7 settings -- fp16, greedy, sdpa, min_pixels = max_pixels = 256*256 (Qwen answers in
              its 280x280 input space -> x 256/280), max_new_tokens 300. Writes <out>/qwen59.json (raw + parsed + versions).
  stage sam   (third_party/.venv_sam2): each parsed box -> SAM2ImagePredictor(box, multimask_output=False); the automatic
              generator (SAM2AutomaticMaskGenerator, default values) -> every mask. Writes <out>/<stem>.npz (roles59_io record).
The obstacle filtering (§3 steps 1-5) and the boxes (§4) are done by cqbgr at run time (and by the D1 scorer), not here.
Usage: python main/roles59_offline.py qwen --frames main/step20_59/dev16_rule7 --out main/roles59/dev16_rule7 [--prompt-file f]
       python main/roles59_offline.py sam  --frames main/step20_59/dev16_rule7 --out main/roles59/dev16_rule7"""
import argparse, glob, hashlib, json, os, re, sys, time

import numpy as np

QWEN = "Qwen/Qwen2.5-VL-3B-Instruct"
SAM_CKPT = os.path.expanduser("~/local/sam2_ckpt/sam2.1_hiera_large.pt")
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
PROMPT0 = ("You see a robot workspace. The instruction is: '{instruction}'. List every object the robot must pick up and every "
           "place where it must put them. Answer ONLY with JSON: {\"targets\": [{\"name\": str, \"box\": [x1, y1, x2, y2]}], "
           "\"destinations\": [{\"name\": str, \"box\": [x1, y1, x2, y2]}]}. Boxes are in pixels of this image. If the place is "
           "a region next to an object (for example 'to the right of the plate'), give the box of that object. If an object "
           "or place cannot be found, omit it.")
QWEN_SIDE, SIDE = 280, 256
SCALE = SIDE / QWEN_SIDE


def parse(text):
    """PREREG (59) §2: JSON {"targets": [{"name", "box"}], "destinations": [...]} -> boxes x 256/280, range-checked.
    Any box that is not 4 numbers or is out of [0, 256] after rescaling -> the whole answer is unreadable (None).
    A box given as (x2, y2, x1, y1) is reordered (not a reason to reject; counted in 'reordered')."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(j, dict):
        return None
    out = dict(targets=[], destinations=[], reordered=0)
    for k in ("targets", "destinations"):
        L = j.get(k, [])
        if not isinstance(L, list):
            return None
        for it in L:
            b = it.get("box") if isinstance(it, dict) else None
            if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b)):
                return None
            b = [float(v) * SCALE for v in b]
            if not all(0 <= v <= SIDE for v in b):
                return None
            x1, y1, x2, y2 = b
            if x1 > x2 or y1 > y2:
                out["reordered"] += 1
            out[k].append(dict(name=str(it.get("name", "")), box=[min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]))
    return out


def frames(d):
    return sorted(p[:-4] for p in glob.glob(os.path.join(d, "SL_*.png")))


def stage_qwen(a):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from huggingface_hub import snapshot_download
    import transformers
    prompt = open(a.prompt_file).read().strip() if a.prompt_file else PROMPT0
    path = snapshot_download(QWEN)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16,
                                                               attn_implementation="sdpa").to("cuda").eval()
    proc = AutoProcessor.from_pretrained(path, min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
    res, t0 = {}, time.time()
    for stem in frames(a.frames):
        instr = str(np.load(stem + ".npz")["instruction"])
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": prompt.replace("{instruction}", instr)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[Image.open(stem + ".png").convert("RGB")], return_tensors="pt").to("cuda")
        with torch.no_grad():
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=300)
        raw = proc.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        res[os.path.basename(stem)] = dict(instruction=instr, raw=raw, parsed=parse(raw))
        print(os.path.basename(stem), "ok" if res[os.path.basename(stem)]["parsed"] else "UNPARSED", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(model=QWEN, snapshot=os.path.basename(path), transformers=transformers.__version__, torch=torch.__version__,
                   prompt=prompt, prompt_md5=hashlib.md5(prompt.encode()).hexdigest(), decoding="greedy, max_new_tokens=300",
                   dtype="float16", attn="sdpa", pixels=f"{SIDE}x{SIDE} (Qwen space {QWEN_SIDE})",
                   seconds=round(time.time() - t0, 1), results=res), open(os.path.join(a.out, "qwen59.json"), "w"), indent=1)
    print("done", len(res), "unparsed", sum(v["parsed"] is None for v in res.values()), flush=True)


def stage_sam(a):
    import torch
    from PIL import Image
    import sam2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from roles59_io import save_record
    J = json.load(open(os.path.join(a.out, "qwen59.json")))
    ck_md5 = hashlib.md5(open(SAM_CKPT, "rb").read()).hexdigest()
    model = build_sam2(SAM_CFG, SAM_CKPT, device="cuda")
    pred, gen = SAM2ImagePredictor(model), SAM2AutomaticMaskGenerator(model)
    meta = dict(sam_ckpt_md5=ck_md5, sam_version=getattr(sam2, "__version__", "1.1.0"), torch=torch.__version__)
    log = {}
    for stem in frames(a.frames):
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
                        mk, _, _ = pred.predict(box=np.array(it["box"], float), multimask_output=False)
                        L.append(np.asarray(mk[0] > 0, bool))
        status = "ok" if P and tg and ds else ("parse_fail" if not P else "empty_roles")
        save_record(os.path.join(a.out, s + ".npz"), status, rgb.shape[:2], targets=tg, dests=ds, auto=auto,
                    qwen_raw=q["raw"] if q else "", **meta)
        log[s] = dict(status=status, n_targets=len(tg), n_dests=len(ds), n_auto=len(auto))
        print(s, log[s], flush=True)
    json.dump(dict(meta, results=log), open(os.path.join(a.out, "sam59.json"), "w"), indent=1)
    print("done", len(log), "not ok", sum(v["status"] != "ok" for v in log.values()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("qwen", "sam")); ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-file", default="")
    a = ap.parse_args()
    (stage_qwen if a.stage == "qwen" else stage_sam)(a)
