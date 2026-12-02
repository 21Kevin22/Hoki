"""PREREG (40) measurement 2 (descriptive only): flow-matching loss on the 41 held-out successful demos (heldout41) split
by the scripted expert's phase, for step 0 (released pi05_libero) and main35 LoRA checkpoints.
Same frames/transform/noise scheme as main/val35.py except STRIDE = 1 (every kept frame with a full 10-step chunk, so the
single kept open:pinch / open:release frame of each demo is included). Frame t of state<k>_demo.npz is the observation
before action t, which is traj action t+1 (traj has one extra leading settle step; verified actions identical), so the
phase of demo frame t = state<k>_traj.npz phases[t+1]. A chunk is labelled by the phase of its first frame.
Also reported per phase: fraction of frames whose normalised (quantile, pi05_libero stats) action chunk leaves [-1, 1].
Usage (dlsta, openpi venv, from third_party/openpi):
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
    .venv/bin/python <this> --steps 0 7699"""
import argparse, dataclasses, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp
from openpi.models import model as _model
from openpi.training import config as _config
import val35
from val35 import NH, CK35, H, keep_idx, make_transform, batches, eval_ckpt
from train35 import build, CKPT

GROUP = {"settle": "approach", "open:pre": "approach", "open:insert": "approach", "open:pinch": "pinch",
         "open:arc": "pull_arc", "open:release": "release", "open:retreat": "retreat", "open:around_door": "around_door",
         "take:up": "reach_in", "take:cross": "reach_in", "take:pre": "reach_in", "take:insert": "reach_in",
         "take:pinch": "grasp", "take:lift": "grasp", "take:slide_out": "slide_out"}
ORDER = ["approach", "pinch", "pull_arc", "release", "retreat", "around_door", "reach_in", "grasp", "slide_out", "place"]


def group(ph):
    return "place" if ph.startswith("place:") else GROUP[ph]


def load_frames(ids):
    rows, meta = [], []
    for k in ids:
        z = np.load(NH / "results" / "demo35" / f"state{k}_demo.npz"); assert bool(z["success"])
        tr = np.load(NH / "results" / "demo35" / f"state{k}_traj.npz")
        assert len(tr["actions"]) == len(z["actions"]) + 1 and np.array_equal(tr["actions"][1:], z["actions"])
        keep = keep_idx(z["actions"]); n = len(keep)
        img, wr, st = z["image"][keep], z["wrist_image"][keep], z["state"][keep].astype(np.float32)
        act = np.clip(z["actions"][keep], -1, 1).astype(np.float32)
        for t in range(0, n - H + 1):
            rows.append(dict(image=img[t], wrist_image=wr[t], state=st[t], actions=act[t:t + H]))
            meta.append((k, str(tr["phases"][keep[t] + 1])))
    return rows, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--out", default=str(NH / "results" / "val40_phase.json")); a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    todo = [s for s in a.steps if str(s) not in res]
    print("todo", todo, flush=True)
    if not todo:
        sys.exit(0)
    ids = [int(x) for x in open(NH / "results" / "demo35" / "heldout41.txt").read().strip().split(",")]
    cfg_lora = build("val40", 1, 1, 1, repo="occvla/microwave35_mix")
    cfg_base = dataclasses.replace(cfg_lora, model=_config.get_config("pi05_libero").model)
    tf = make_transform(cfg_lora)
    rows, meta = load_frames(ids)
    bs = batches(rows, tf)
    norm_out = np.concatenate([np.abs(np.asarray(act[:n])).max(axis=(1, 2)) > 1.0 for _, act, n in bs])
    groups = np.array([group(p) for _, p in meta]); phases = np.array([p for _, p in meta])
    print(len(ids), "demos", len(rows), "frames", {g: int((groups == g).sum()) for g in ORDER}, flush=True)
    for s in todo:
        t0 = time.time()
        if s == 0:
            params = _model.restore_params(f"{CKPT}/params", dtype=jnp.bfloat16); model = cfg_base.model.load(params)
        else:
            params = _model.restore_params(str(CK35 / str(s) / "params")); model = cfg_lora.model.load(params)
        del params
        l = eval_ckpt(model, bs); del model
        r = dict(mean=float(l.mean()), n_frames=int(len(l)), sec=0.0, group={}, phase={})
        for g in ORDER:
            m = groups == g
            if m.any():
                r["group"][g] = dict(n=int(m.sum()), mean=float(l[m].mean()), median=float(np.median(l[m])),
                                     frac_norm_out=float(norm_out[m].mean()))
        for p in sorted(set(phases)):
            m = phases == p
            r["phase"][p] = dict(n=int(m.sum()), mean=float(l[m].mean()))
        r["sec"] = round(time.time() - t0, 1); res[str(s)] = r
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"step {s}: mean {r['mean']:.5f} ({r['sec']}s)", flush=True)
    steps = sorted(res, key=int)
    print(f"{'group':>12} {'n':>6} " + " ".join(f"{s:>9}" for s in steps) + "  normout")
    for g in ORDER:
        if g in res[steps[0]]["group"]:
            print(f"{g:>12} {res[steps[0]]['group'][g]['n']:>6} " + " ".join(f"{res[s]['group'][g]['mean']:9.5f}" for s in steps)
                  + f"  {res[steps[0]]['group'][g]['frac_norm_out']:.3f}")
