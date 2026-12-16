"""PREREG (76) draft, stage 0 gates 6 and 7: score the calibration images (results/q76cal_obj, results/q76cal_dest) with
frozen Qwen2.5-VL-3B (k42_vlm.Qwen, raw first-token p(yes), images resized to 448 BICUBIC as (69)).
Main input = 2 images (front, then wrist) in one question; description only = front alone and wrist alone.
Questions fixed before scoring (draft v3 "入力の決まり"):
  obj  : "Is there a chocolate pudding box visible ...?"  positive class = visible (label 1)
  dest : "Is the opened microwave empty ...?"  p(yes) = p(empty); positive class for AUROC = empty (label 0 = no mug)
Then AUROC (Mann-Whitney), 95% bootstrap interval (2,000 resamples of the scored pairs, seed 0), tau = argmax Youden J.
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/cal76_score.py --kind obj
"""
import argparse, glob, json, pathlib, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

TWO = "The first image is from the front camera. The second image is from the robot's wrist camera. "
Q = {"obj": ("Is there a chocolate pudding box visible in {where}? Answer yes or no.", "either image", "the image"),
     "dest": ("The robot has opened a microwave door. Is the opened microwave empty, with nothing inside it? Answer yes or no.", None, None)}


def question(kind, two):
    t, w2, w1 = Q[kind]
    t = t.format(where=w2 if two else w1) if w2 else t
    return (TWO + t) if two else t


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def youden(pos, neg):
    best = (-1, None)
    for t in sorted(set(pos) | set(neg)):
        j = np.mean(np.asarray(pos) >= t) - np.mean(np.asarray(neg) >= t)
        if j > best[0]:
            best = (j, t)
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", required=True, choices=["obj", "dest"]); ap.add_argument("--model", default="3b")
    # (76) gate 7 redo, Kevin 2026-12-16: dest decided on the wrist image alone, new states -> --dir q76cal_dest2 --gate-key wrist
    ap.add_argument("--dir", default=None); ap.add_argument("--gate-key", default="both", choices=["both", "wrist"])
    a = ap.parse_args()
    d = HERE / "results" / (a.dir or f"q76cal_{a.kind}")
    rows = [json.loads(l) for f in sorted(glob.glob(str(d / "labels_*.jsonl"))) for l in open(f)]
    rows = [r for r in rows if "files" in r]
    outf = d / f"scores_{a.model}.jsonl"; assert not outf.exists(), "never overwritten"
    q = K.Qwen(a.model)
    load = lambda f: Image.open(d / "png" / f).convert("RGB").resize((K.SIDE, K.SIDE), Image.BICUBIC)
    with open(outf, "w") as fo:
        for r in rows:
            fr, wr = load(r["files"][0]), load(r["files"][1])
            out = dict(r)
            for key, imgs, two in (("both", [fr, wr], True), ("front", [fr], False), ("wrist", [wr], False)):
                txt, (p, mass) = q.ask(imgs, question(a.kind, two), 4, want_pyes=True)
                out[f"p_{key}"], out[f"mass_{key}"], out[f"ans_{key}"] = p, mass, txt
            fo.write(json.dumps(out) + "\n"); fo.flush()
    rows = [json.loads(l) for l in open(outf)]
    sc = [r for r in rows if r["label"] is not None]
    # positive class: obj -> visible (label 1); dest -> empty (label 0)
    is_pos = (lambda r: r["label"] == 1) if a.kind == "obj" else (lambda r: r["label"] == 0)
    rng = np.random.default_rng(0); summ = dict(kind=a.kind, model=a.model, n=len(rows), n_scored=len(sc),
                                                n_unscored=len(rows) - len(sc), questions={k: question(a.kind, k == "both") for k in ("both", "front")})
    for key in ("both", "front", "wrist"):
        pos = [r[f"p_{key}"] for r in sc if is_pos(r)]; neg = [r[f"p_{key}"] for r in sc if not is_pos(r)]
        bs = []
        for _ in range(2000):
            pb = rng.choice(pos, len(pos)); nb = rng.choice(neg, len(neg)); bs.append(auroc(pb, nb))
        j, tau = youden(pos, neg)
        summ[key] = dict(n_pos=len(pos), n_neg=len(neg), auroc=round(auroc(pos, neg), 4), ci95=[round(float(np.percentile(bs, 2.5)), 4),
                         round(float(np.percentile(bs, 97.5)), 4)], youden_j=round(float(j), 4), tau=tau,
                         acc_at_tau=round(float((np.sum(np.asarray(pos) >= tau) + np.sum(np.asarray(neg) < tau)) / len(sc)), 4))
    g = summ[a.gate_key]; summ["gate_key"] = a.gate_key
    summ["gate_pass"] = g["auroc"] >= 0.8 and g["ci95"][0] >= 0.7
    if a.kind == "obj":   # per hiding place (description)
        for w in ("top", "middle"):
            s_ = [r for r in sc if r["drawer"] == w]
            pos = [r["p_both"] for r in s_ if r["label"] == 1]; neg = [r["p_both"] for r in s_ if r["label"] == 0]
            if pos and neg:
                summ[f"both_{w}"] = dict(n_pos=len(pos), n_neg=len(neg), auroc=round(auroc(pos, neg), 4))
    json.dump(summ, open(d / f"summary_{a.model}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
