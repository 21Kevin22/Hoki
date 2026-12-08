#!/usr/bin/env python
"""PREREG (45): Qwen2.5-VL-3B p(yes) for "is the target visible" on the frames from main/vis45_frames.py.
No learning. Same scoring as (42) T3 (main/k42_vlm.py Qwen.ask: raw first-token logits, yes/Yes and no/No summed,
image enlarged to 448 px). Frames used: episodes with excluded_replay False, frames with n_clear >= 20.

  dev     (tasks 0-4): all 3 prompts  -> choose the prompt with the highest AUROC (main/vis45_analyze.py)
  confirm (tasks 5-9): ONE prompt, once; the choice must already be written in PREREG_main.md as
          "(45) 確認用の問い: <key>"; existing output is never overwritten.

Run on a GPU without pi0.5 (adam GPU 2 when free), the .venv_qwen37 copy:
  CUDA_VISIBLE_DEVICES=2 ~/slocal1/third_party/.venv_qwen37/bin/python main/vis45_qwen.py --split dev
"""
import argparse, json, os, pathlib, re, sys, time
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

PROMPTS = {"p1": "Is the {o} visible in this image? Answer yes or no.",
           "p2": "Can you see the {o} in this image? Answer yes or no.",
           "p3": "Is any part of the {o} visible in this image? Answer yes or no."}
SPLITS = {"dev": range(0, 5), "confirm": range(5, 10)}
MIN_DEN = 20


def obj_name(target):                          # BDDL name minus "_1", "_" -> " "
    return re.sub(r"_\d+$", "", target).replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--prompt", default="", help="confirm only: the prompt key chosen on dev")
    ap.add_argument("--frames", default=str(HERE / "results" / "vis45" / "frames"))
    ap.add_argument("--out", default=str(HERE / "results" / "vis45"))
    ap.add_argument("--limit", type=int, default=0, help="smoke: stop after this many frames (output name gets _smoke)")
    a = ap.parse_args()
    if a.split == "confirm":
        assert a.prompt in PROMPTS, "confirm needs --prompt"
        pre = (HERE / "PREREG_main.md").read_text()
        assert f"(45) 確認用の問い: {a.prompt}" in pre, "write the dev choice into PREREG_main.md first"
        keys = [a.prompt]
    else:
        assert not a.prompt; keys = list(PROMPTS)
    out = pathlib.Path(a.out) / f"qwen_{a.split}{'_smoke' if a.limit else ''}.jsonl"
    assert a.limit or not out.exists(), f"{out} exists: never overwritten"
    items = []
    for t in SPLITS[a.split]:
        d = pathlib.Path(a.frames) / f"task{t}"
        assert (d / "done").exists(), f"frames for task {t} not finished"
        for f in sorted(d.glob("ep??.json")):
            J = json.load(open(f))
            if J["excluded_replay"]:
                continue
            for r in J["frames"]:
                if r["n_clear"] >= MIN_DEN:
                    items.append((t, J["ep"], J["target"], d / r["file"], r))
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} frames x {len(keys)} prompts", flush=True)
    q = K.Qwen("3b")
    t0 = time.time()
    with open(out, "w") as fo:
        for i, (t, ep, target, fn, r) in enumerate(items):
            img = Image.open(fn).convert("RGB").resize((K.SIDE, K.SIDE), Image.BICUBIC)
            for k in keys:
                txt, (p, mass) = q.ask([img], PROMPTS[k].format(o=obj_name(target)), 4, want_pyes=True)
                fo.write(json.dumps(dict(task=t, ep=ep, target=target, file=fn.name, prompt=k, p_yes=p, yn_mass=mass,
                                         answer=txt, v=r["n_now"] / r["n_clear"], n_now=r["n_now"], n_clear=r["n_clear"],
                                         n_clear_rob=r["n_clear_rob"], n_clear_occ=r["n_clear_occ"])) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    (pathlib.Path(a.out) / f"qwen_{a.split}{'_smoke' if a.limit else ''}.done").write_text("ok\n")


if __name__ == "__main__":
    main()
