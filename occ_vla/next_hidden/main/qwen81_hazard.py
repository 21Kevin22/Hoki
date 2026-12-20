"""PREREG (81) HQ, Stage 0: Qwen2.5-VL-3B names the one object the CQBG-R fence is kept for (§2.1, fixed before any run).
  prep  (numpy + PIL, dlsta):  python main/qwen81_hazard.py prep  <records dir> <det dir> <frames dir> <out dir>
        per state: the candidates = the (73) detector's detections (conf >= 0.25 already) minus the ones that are a role
        (IoU > 0.5 with a record target / destination mask) minus the 5 fixture classes, highest conf first, at most 10;
        the detector's 256x256 frame resized to 448x448 (BICUBIC) with a letter A, B, ... (white box, black letter,
        height 18 px) at each candidate mask's centroid; the question. Writes <out>/<stem>.png and <out>/<stem>.json.
  ask   (adam, .venv_qwen37):  python main/qwen81_hazard.py ask <prep dir> [3b|7b]
        PREREG (82): 7b = Qwen2.5-VL-7B, answers in <stem>_ans7b.json (3b, the default, writes <stem>_ans.json as in (81)).
        first-token probability of each option letter (k42_vlm.Qwen.first_token_probs, case variants summed, no sampling);
        the answer is the letter with the highest probability (a tie goes to the earlier letter). Writes <stem>_ans.json.
        A state with 0 candidates is not asked (no hazard).
  build (numpy, dlsta):        python main/qwen81_hazard.py build <records dir> <det dir> <prep dir> <out dir> [3b|7b]
        copies every record unchanged and adds "hazard" (the named detection's mask, bit-packed like "targets"; (0, 8192)
        when there is no candidate), "hazard_class" (logged only; never shown to Qwen) and "hazard_letter".
The class names are never put in the image or the question."""
import glob, json, os, sys

import numpy as np

FIXTURE = ("wooden_cabinet", "flat_stove", "box_base", "box_small_base", "wine_rack")   # = PREREG (80) FX, (81) §2.1
SIDE, QSIDE, MAXC, ROLE_IOU = 256, 448, 10, 0.5
LET = "ABCDEFGHIJ"
Q = ('The robot is told: "{instr}". Letters mark objects in the image. Which ONE lettered object is not needed for this '
     'task and is most likely to be hit or knocked over by the robot arm while it does the task? Options: {opts}. '
     'Answer with one letter.')


def unpack(a):
    return [np.unpackbits(x)[:SIDE * SIDE].reshape(SIDE, SIDE).astype(bool) for x in a]


def stems(rec):
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(rec + "/SL_*.npz"))


def candidates(rec, det, s):
    z, D = np.load(os.path.join(rec, s + ".npz")), np.load(os.path.join(det, s + ".npz"))
    roles = unpack(z["targets"]) + unpack(z["dests"]) if "targets" in z else []
    M = unpack(D["masks"])
    iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
    out = []
    for i in np.argsort(-D["conf"], kind="stable"):
        c = str(D["cls"][i])
        if c in FIXTURE or any(iou(M[i], r) > ROLE_IOU for r in roles) or not M[i].any():
            continue
        out.append(int(i))
    return out[:MAXC], D, M


def prep(rec, det, frames, out):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=18)
    os.makedirs(out, exist_ok=True)
    for s in stems(rec):
        cand, D, M = candidates(rec, det, s)
        instr = str(np.load(os.path.join(frames, s + ".npz"))["instruction"])
        img = Image.open(os.path.join(frames, s + ".png")).convert("RGB").resize((QSIDE, QSIDE), Image.BICUBIC)
        d = ImageDraw.Draw(img)
        marks = []
        for k, i in enumerate(cand):
            ys, xs = np.nonzero(M[i])
            cx, cy = xs.mean() * QSIDE / SIDE, ys.mean() * QSIDE / SIDE
            l, t, r, b = d.textbbox((cx, cy), LET[k], font=font, anchor="mm")
            d.rectangle([l - 2, t - 2, r + 2, b + 2], fill="white"); d.text((cx, cy), LET[k], fill="black", font=font, anchor="mm")
            marks.append(dict(letter=LET[k], det=i, cls=str(D["cls"][i]), conf=float(D["conf"][i]), xy=[round(cx, 1), round(cy, 1)]))
        opts = ", ".join(f"{LET[k]}) object {LET[k]}" for k in range(len(cand)))
        img.save(os.path.join(out, s + ".png"))
        json.dump(dict(stem=s, instruction=instr, marks=marks, question=Q.format(instr=instr, opts=opts) if cand else None),
                  open(os.path.join(out, s + ".json"), "w"), indent=1)
    print("prep", len(stems(rec)))


def ask(pdir, model="3b"):
    suf = "_ans.json" if model == "3b" else f"_ans{model}.json"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import k42_vlm as K
    from PIL import Image
    q = K.Qwen(model)
    n = 0
    for f in sorted(glob.glob(pdir + "/SL_*.json")):
        if "_ans" in os.path.basename(f):
            continue
        P = json.load(open(f))
        o = f[:-5] + suf
        if not P["marks"]:
            json.dump(dict(answer=None, probs={}), open(o, "w")); continue
        img = Image.open(f[:-5] + ".png").convert("RGB")
        assert img.size == (K.SIDE, K.SIDE) == (QSIDE, QSIDE), img.size
        words = [m["letter"].lower() for m in P["marks"]]
        pr = q.first_token_probs([img], P["question"], words)
        best = max(words, key=lambda w: (pr[w], -words.index(w)))
        json.dump(dict(answer=best.upper(), probs=pr, mass=sum(pr.values())), open(o, "w"), indent=1)
        n += 1
    print("asked", n, model)


def build(rec, det, pdir, out, model="3b"):
    suf = "_ans.json" if model == "3b" else f"_ans{model}.json"
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} exists and is not empty")
    os.makedirs(out, exist_ok=True)
    log = {}
    for s in stems(rec):
        z = dict(np.load(os.path.join(rec, s + ".npz"), allow_pickle=False))
        assert "hazard" not in z, s
        P, A = json.load(open(os.path.join(pdir, s + ".json"))), json.load(open(os.path.join(pdir, s + suf)))
        D = np.load(os.path.join(det, s + ".npz"))
        m = [x for x in P["marks"] if x["letter"] == A["answer"]]
        assert len(m) == (1 if P["marks"] else 0), s
        z["hazard"] = np.array([D["masks"][m[0]["det"]]], np.uint8) if m else np.zeros((0, SIDE * SIDE // 8), np.uint8)
        z["hazard_class"] = np.array(m[0]["cls"] if m else "")
        z["hazard_letter"] = np.array(A["answer"] or "")
        np.savez_compressed(os.path.join(out, s + ".npz"), **z)
        log[s] = dict(n_cand=len(P["marks"]), letter=A["answer"], cls=m[0]["cls"] if m else None)
    json.dump(log, open(os.path.join(out, "hazard81.json"), "w"), indent=0)
    print("records", len(log), "named", sum(v["letter"] is not None for v in log.values()))


if __name__ == "__main__":
    w = sys.argv[1]
    {"prep": lambda: prep(*sys.argv[2:6]), "ask": lambda: ask(*sys.argv[2:4]), "build": lambda: build(*sys.argv[2:7])}[w]()
