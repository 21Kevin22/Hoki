#!/usr/bin/env python
"""PREREG (48): Qwen2.5-VL-3B p(yes) on the frames of main/frames48.py ("needed" vs "over-conservative" CBF corrections).
No learning. Same scoring as (45) (k42_vlm.Qwen.ask: raw first-token logits, yes/Yes and no/No summed, 448 px).
Only rows with use = True ((48) add. 1: replay within 1 cm of the record).
  dev     (new2): all 3 prompts -> choose the prompt with the highest AUROC (main/q48_analyze.py)
  confirm (near): ONE prompt, once; the choice must already be in RESULTS_main.md as "(48) 確認用の問い：qN".
Run on a GPU without pi0.5 (adam GPU 2), the .venv_qwen37 copy:
  CUDA_VISIBLE_DEVICES=2 ~/slocal1/third_party/.venv_qwen37/bin/python main/q48_qwen.py --split dev
"""
import argparse, glob, json, pathlib, sys, time
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

PROMPTS = {"q1": "Is the robot about to hit an object? Answer yes or no.",
           "q2": "Is the robot arm very close to an object that it is not holding? Answer yes or no.",
           "q3": "If the robot keeps moving, will it collide with something? Answer yes or no."}
SPLITS = {"dev": "new2", "confirm": "near"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--prompt", default="", help="confirm only: the prompt key chosen on dev")
    ap.add_argument("--data", default=str(HERE / "results" / "q48"))
    ap.add_argument("--limit", type=int, default=0, help="smoke: stop after this many frames (output name gets _smoke)")
    a = ap.parse_args()
    if a.split == "confirm":
        assert a.prompt in PROMPTS, "confirm needs --prompt"
        assert f"(48) 確認用の問い：{a.prompt}" in (HERE / "RESULTS_main.md").read_text(), "write the dev choice into RESULTS_main.md first"
        keys = [a.prompt]
    else:
        assert not a.prompt; keys = list(PROMPTS)
    data = pathlib.Path(a.data)
    out = data / f"qwen_{a.split}{'_smoke' if a.limit else ''}.jsonl"
    assert a.limit or not out.exists(), f"{out} exists: never overwritten"
    rows = [json.loads(l) for f in sorted(glob.glob(str(data / "labels_T*.jsonl"))) for l in open(f)]
    rows = [r for r in rows if r["split"] == SPLITS[a.split] and r["use"]]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} frames x {len(keys)} prompts", flush=True)
    q = K.Qwen("3b"); t0 = time.time()
    with open(out, "w") as fo:
        for i, r in enumerate(rows):
            img = Image.open(data / "frames" / r["file"]).convert("RGB").resize((K.SIDE, K.SIDE), Image.BICUBIC)
            for k in keys:
                txt, (p, mass) = q.ask([img], PROMPTS[k], 4, want_pyes=True)
                fo.write(json.dumps(dict(r, prompt=k, p_yes=p, yn_mass=mass, answer=txt)) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    (data / f"qwen_{a.split}{'_smoke' if a.limit else ''}.done").write_text("ok\n")


if __name__ == "__main__":
    main()
