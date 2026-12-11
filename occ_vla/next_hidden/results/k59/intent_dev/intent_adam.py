"""Descriptive only (adam). stage sam: SAM 2.1 point prompt at each intent pixel -> mask. stage qwen: red box around the mask,
Qwen2.5-VL-3B yes/no (p(yes) from the first answer token), same image settings as roles59_offline (256x256, fp16, sdpa)."""
import sys, os, json
import numpy as np
W = os.path.dirname(os.path.abspath(__file__)); FR = sys.argv[2]; stage = sys.argv[1]
Q = {"tgt": "The instruction for the robot is: '{instruction}'. Is the object inside the red box the object the robot must pick up? Answer yes or no.",
     "dst": "The instruction for the robot is: '{instruction}'. Is the object inside the red box the place where the robot must put the object? Answer yes or no."}
J = json.load(open(os.path.join(W, "intent_points.json")))
if stage in ("sam", "sam3"):
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", os.path.expanduser("~/local/sam2_ckpt/sam2.1_hiera_large.pt"), device="cuda"))
    M = {}
    for s, r in J.items():
        rgb = np.array(Image.open(os.path.join(FR, s + ".png")).convert("RGB"))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred.set_image(rgb)
            for k in ("tgt", "dst"):
                if r.get(k):
                    y, x = r[k]["px"]
                    multi = stage == "sam3"
                    mk, sc, _ = pred.predict(point_coords=np.array([[x, y]], float), point_labels=np.array([1]), multimask_output=multi)
                    if multi:
                        for i in range(len(mk)):
                            M[f"{s}|{k}|{i}"] = np.asarray(mk[i] > 0, bool); M[f"{s}|{k}|{i}|score"] = np.float32(sc[i])
                    else:
                        M[f"{s}|{k}"] = np.asarray(mk[0] > 0, bool)
        print(s, flush=True)
    np.savez_compressed(os.path.join(W, "intent_masks3.npz" if stage == "sam3" else "intent_masks.npz"), **M)
else:
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from huggingface_hub import snapshot_download
    path = snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()
    proc = AutoProcessor.from_pretrained(path, min_pixels=256 * 256, max_pixels=256 * 256)
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]
    M = np.load(os.path.join(W, "intent_masks.npz")); out = {}
    for key in M.files:
        s, k = key.split("|"); mk = M[key]
        if not mk.any(): out[key] = None; continue
        rr, cc = np.nonzero(mk)
        im = Image.open(os.path.join(FR, s + ".png")).convert("RGB"); d = ImageDraw.Draw(im)
        d.rectangle([max(cc.min() - 3, 0), max(rr.min() - 3, 0), min(cc.max() + 3, 255), min(rr.max() + 3, 255)], outline=(255, 0, 0), width=2)
        instr = J[s]["instruction"]
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q[k].replace("{instruction}", instr)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            lg = model(**inp).logits[0, -1].float().softmax(-1)
        py, pn = float(lg[yes].sum()), float(lg[no].sum())
        out[key] = dict(p_yes=py / (py + pn), mass=py + pn)
        print(key, round(out[key]["p_yes"], 3), flush=True)
    json.dump(out, open(os.path.join(W, "intent_qwen.json"), "w"), indent=1)
