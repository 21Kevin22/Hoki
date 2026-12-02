"""PREREG (35) 過学習の確認 (descriptive only, never used for training decisions): flow-matching loss of saved checkpoints
on the 50 training demos (selected50) and the 41 held-out successful demos (heldout41), same frames (every 4th frame where
a full 10-step action chunk exists, after the same no-op removal + [-1, 1] clip as build_repeat0_mp.py) and the SAME noise
and time samples for every checkpoint (rng = fold_in(KEY, batch index), fixed batch order and size).
Inputs go through openpi's own training transform pipeline (data_loader.transform_dataset: repack -> data_transforms ->
Normalize(quantile) -> model_transforms) with dataset-shaped rows (images as float CHW in [0,1] like LeRobot gives).
Step 0 = released pi05_libero (non-LoRA model, all params bf16 as frozen in training); later steps = main35 LoRA checkpoints.
Re-runnable: steps already present in the output json are skipped.
Usage (dlsta, openpi venv, from third_party/openpi):
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
    .venv/bin/python <this> --steps 0 1500 3000 4500"""
import argparse, dataclasses, json, os, pathlib, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp
from flax import nnx
from openpi.models import model as _model
from openpi.training import config as _config
from openpi import transforms as _transforms
from train35 import build, CKPT

NH = pathlib.Path("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden")
CK35 = NH / "checkpoints35" / "pi05_libero_microwave35_lora" / "main35"
PROMPT = "take the yellow and white mug out of the microwave and put it on the plate"
H, STRIDE, BATCH, SEED = 10, 4, 16, 35


def keep_idx(acts):   # identical to scripts/build_repeat0_mp.py
    keep, prev = [], None
    for t, a in enumerate(acts):
        if np.abs(a[:6]).max() < 1e-4 and (prev is None or a[6] == prev):
            continue
        keep.append(t); prev = a[6]
    return keep


def chw01(img):   # what LeRobot hands the transforms: PNG -> float32 CHW / 255 (LiberoInputs converts back to uint8)
    return np.ascontiguousarray(np.transpose(img, (2, 0, 1))).astype(np.float32) / np.float32(255)


def load_frames(ids):
    rows, meta = [], []
    for k in ids:
        z = np.load(NH / "results" / "demo35" / f"state{k}_demo.npz"); assert bool(z["success"])
        keep = keep_idx(z["actions"]); n = len(keep)
        img, wr, st = z["image"][keep], z["wrist_image"][keep], z["state"][keep].astype(np.float32)
        act = np.clip(z["actions"][keep], -1, 1).astype(np.float32)
        for t in range(0, n - H + 1, STRIDE):
            rows.append(dict(image=img[t], wrist_image=wr[t], state=st[t], actions=act[t:t + H]))
            meta.append(k)
    return rows, meta


def make_transform(cfg):
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    return _transforms.compose([*dc.repack_transforms.inputs, *dc.data_transforms.inputs,
                                _transforms.Normalize(dc.norm_stats, use_quantiles=dc.use_quantile_norm),
                                *dc.model_transforms.inputs])


def batches(rows, tf):
    out = []
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]; nreal = len(chunk)
        chunk = chunk + [chunk[-1]] * (BATCH - nreal)   # pad to a constant shape; padded entries dropped
        items = [tf(dict(image=chw01(r["image"]), wrist_image=chw01(r["wrist_image"]), state=r["state"],
                         actions=r["actions"], prompt=PROMPT)) for r in chunk]
        b = jax.tree.map(lambda *x: np.stack([np.asarray(v) for v in x]), *items)
        out.append((_model.Observation.from_dict(b), b["actions"], nreal))
    return out


def eval_ckpt(model, bs):
    @nnx.jit
    def f(m, rng, obs, act):
        return jnp.mean(m.compute_loss(rng, obs, act, train=False), axis=-1)
    key = jax.random.key(SEED); losses = []
    for j, (obs, act, nreal) in enumerate(bs):
        losses.append(np.asarray(f(model, jax.random.fold_in(key, j), obs, act))[:nreal])
    return np.concatenate(losses)


def summarize(l, meta):
    per = {}
    for v, k in zip(l, meta):
        per.setdefault(str(k), []).append(float(v))
    return dict(mean=float(np.mean(l)), n_frames=int(len(l)), per_demo={k: float(np.mean(v)) for k, v in per.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--out", default=str(NH / "results" / "val35.json")); a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    todo = [s for s in a.steps if str(s) not in res]
    print("todo", todo, flush=True)
    if not todo:
        sys.exit(0)
    rd = lambda f: [int(x) for x in open(NH / "results" / "demo35" / f).read().strip().split(",")]
    cfg_lora = build("val35", 1, 1, 1, repo="occvla/microwave35_mix")
    cfg_base = dataclasses.replace(cfg_lora, model=_config.get_config("pi05_libero").model)
    assert cfg_base.model.action_horizon == H and cfg_lora.model.action_horizon == H
    tf = make_transform(cfg_lora)   # data transforms do not depend on LoRA (same tokenizer / lengths)
    sets = {}
    for name, f in (("train50", "selected50.txt"), ("held41", "heldout41.txt")):
        ids = rd(f); rows, meta = load_frames(ids)
        sets[name] = (batches(rows, tf), meta)
        print(name, len(ids), "demos", len(rows), "frames", flush=True)
    for s in todo:
        t0 = time.time()
        if s == 0:
            params = _model.restore_params(f"{CKPT}/params", dtype=jnp.bfloat16); model = cfg_base.model.load(params)
        else:
            params = _model.restore_params(str(CK35 / str(s) / "params"))   # saved dtypes (frozen bf16, LoRA fp32)
            model = cfg_lora.model.load(params)
        del params
        r = {name: summarize(eval_ckpt(model, bs), meta) for name, (bs, meta) in sets.items()}
        r["sec"] = round(time.time() - t0, 1); res[str(s)] = r
        del model
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"step {s}: train50 {r['train50']['mean']:.5f}  held41 {r['held41']['mean']:.5f}  ({r['sec']}s)", flush=True)
    print(f"{'step':>6} {'train50':>9} {'held41':>9}")
    for s in sorted(res, key=int):
        print(f"{s:>6} {res[s]['train50']['mean']:9.5f} {res[s]['held41']['mean']:9.5f}")
