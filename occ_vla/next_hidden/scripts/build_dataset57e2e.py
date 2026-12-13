"""PREREG (57) add. 2 (FT57): copy of build_dataset56.py, run with --dst .../occvla/cheese57e2e_mix. Only change: each demo npz is
loaded into memory once per written episode (dict(np.load(...))) and demo episodes are written by --workers
processes in parallel; build_dataset56.py re-decompressed the whole image array for every frame (z["image"][t]
inside the per-frame loop), which made one demo episode take minutes. Output is identical.
--- build_dataset56.py docstring ---
PREREG (56): one LeRobot v2.0 dataset `occvla/cheese56_mix` = the cheese-retrieval demos (50 top + 50 middle, seed order,
each REPEAT times) + a random subset of whole LIBERO training episodes (seed 0) until the LIBERO frames reach the demo frames.
Same construction as (35) build_dataset35.py + build_mix35.py, done in one step: LIBERO parquet tables are copied (episode_index /
index renumbered, images not re-encoded); demo episodes are written in the same schema (PNG image structs, 8-d state, 7-d actions,
10 fps) after the same no-op removal and [-1, 1] clip. The next 5 top + 5 middle successful demos (seed order) are the held-out 10
(not written; listed in meta/occvla_split.json for the loss check).
Usage (dlsta, openpi venv): python build_dataset56.py --demos DIR [DIR ...] --dst ~/slocal1/lerobot/occvla/cheese56_mix"""
import argparse, glob, io, json, multiprocessing as mp, os, pathlib, re, shutil
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from PIL import Image

SRC = pathlib.Path(os.path.expanduser("~/.cache/huggingface/lerobot/physical-intelligence/libero"))
N_TRAIN, N_HELD = 50, 5


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return b.getvalue()


SCHEMA = None


def write_demo(job):
    """(57) one demo episode -> one parquet file (same rows as build_dataset56.py; the npz is decompressed once)."""
    npz, keep, ep, idx, ti, out, fps = job
    z = dict(np.load(npz)); n = len(keep)
    rows = dict(image=[{"bytes": png(z["image"][t]), "path": None} for t in keep],
                wrist_image=[{"bytes": png(z["wrist_image"][t]), "path": None} for t in keep],
                state=[z["state"][t].astype(np.float32).tolist() for t in keep],
                actions=[np.clip(z["actions"][t], -1, 1).astype(np.float32).tolist() for t in keep],
                timestamp=[float(i) / fps for i in range(n)], frame_index=list(range(n)),
                episode_index=[ep] * n, index=list(range(idx, idx + n)), task_index=[ti] * n)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pq.write_table(pa.table(rows, schema=SCHEMA), out)
    return ep


def drop_noops(acts):   # identical to build_dataset35.py
    keep, prev = [], None
    for t, a in enumerate(acts):
        if np.abs(a[:6]).max() < 1e-4 and (prev is None or a[6] == prev):
            continue
        keep.append(t); prev = a[6]
    return keep


def split(dirs):
    demos = []
    for d in dirs:
        for f in glob.glob(f"{d}/state*.json"):
            j = json.load(open(f))
            if j.get("success"):
                npz = f[:-5] + "_demo.npz"; assert os.path.exists(npz), npz
                demos.append(dict(seed=int(j["seed"]), where=j["where"], npz=npz))
    seeds = [x["seed"] for x in demos]; assert len(seeds) == len(set(seeds)), "duplicate seeds"
    out = {}
    for w in ("top", "middle"):
        s = sorted([x for x in demos if x["where"] == w], key=lambda x: x["seed"])
        assert len(s) >= N_TRAIN + N_HELD, (w, len(s))
        out[w] = dict(train=s[:N_TRAIN], held=s[N_TRAIN:N_TRAIN + N_HELD], unused=s[N_TRAIN + N_HELD:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="+", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--repeat", type=int, default=4); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sp = split(a.demos)
    info0 = json.load(open(SRC / "meta" / "info.json")); cs = info0["chunks_size"]
    tasks = [json.loads(l) for l in open(SRC / "meta" / "tasks.jsonl")]
    libero = [json.loads(l) for l in open(SRC / "meta" / "episodes.jsonl")]
    schema = pq.read_table(next((SRC / "data" / "chunk-000").glob("*.parquet"))).schema
    train = sp["top"]["train"] + sp["middle"]["train"]
    loaded = []
    for d in train:
        z = np.load(d["npz"]); assert bool(z["success"]) and str(z["where"]) == d["where"]
        loaded.append((d, z, drop_noops(z["actions"])))
    target = a.repeat * sum(len(k) for _, _, k in loaded)
    order = np.random.default_rng(0).permutation(len(libero))
    pick, tot = [], 0
    for i in order:
        if tot >= target:
            break
        pick.append(libero[i]); tot += libero[i]["length"]
    pick.sort(key=lambda e: e["episode_index"])
    summary = dict(demo_frames=target, libero_episodes=len(pick), libero_frames=tot,
                   **{f"{w}_{k}_seeds": [x["seed"] for x in sp[w][k]] for w in sp for k in ("train", "held")})
    print(json.dumps(summary))
    if a.dry:
        return
    dst = pathlib.Path(os.path.expanduser(a.dst))
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "meta").mkdir(parents=True)
    shutil.copy(SRC / "meta" / "stats.json", dst / "meta" / "stats.json")   # training uses pi05_libero norm stats
    tidx = {t["task"]: t["task_index"] for t in tasks}
    for _, z, _ in loaded:
        p = str(z["prompt"])
        if p not in tidx:
            tidx[p] = len(tasks); tasks.append({"task_index": tidx[p], "task": p})
    eps, ep, idx, log = [], 0, 0, []
    for e in pick:
        t = pq.read_table(SRC / "data" / f"chunk-{e['episode_index'] // cs:03d}" / f"episode_{e['episode_index']:06d}.parquet")
        n = t.num_rows; assert n == e["length"]
        t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", pa.array([ep] * n, pa.int64()))
        t = t.set_column(t.schema.get_field_index("index"), "index", pa.array(range(idx, idx + n), pa.int64()))
        out = dst / "data" / f"chunk-{ep // cs:03d}" / f"episode_{ep:06d}.parquet"; out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out)
        eps.append({"episode_index": ep, "tasks": e["tasks"], "length": n})
        log.append(dict(new=ep, src=e["episode_index"], frames=n, demo=False)); ep += 1; idx += n
    jobs = []
    for r in range(a.repeat):
        for d, z, keep in loaded:
            n, p = len(keep), str(z["prompt"])
            jobs.append((d["npz"], keep, ep, idx, tidx[p], str(dst / "data" / f"chunk-{ep // cs:03d}" / f"episode_{ep:06d}.parquet"), info0["fps"]))
            eps.append({"episode_index": ep, "tasks": [p], "length": n})
            log.append(dict(new=ep, seed=d["seed"], where=d["where"], repeat=r, frames=n, dropped_noops=len(z["actions"]) - n, demo=True))
            ep += 1; idx += n
    global SCHEMA
    SCHEMA = schema
    with mp.get_context("fork").Pool(a.workers) as pool:   # (57) speed-up: demo episodes are independent files; written in parallel
        for k, _ in enumerate(pool.imap_unordered(write_demo, jobs)):
            if (k + 1) % 20 == 0:
                print("demo episodes written", k + 1, "/", len(jobs), flush=True)
    info = dict(info0, total_episodes=ep, total_frames=idx, total_tasks=len(tasks), total_chunks=(ep - 1) // cs + 1,
                splits={"train": f"0:{ep}"})
    json.dump(info, open(dst / "meta" / "info.json", "w"), indent=4)
    open(dst / "meta" / "tasks.jsonl", "w").writelines(json.dumps(x) + "\n" for x in tasks)
    open(dst / "meta" / "episodes.jsonl", "w").writelines(json.dumps(x) + "\n" for x in eps)
    json.dump(log, open(dst / "meta" / "occvla_mix.json", "w"), indent=1)
    json.dump({w: {k: [dict(seed=x["seed"], npz=x["npz"]) for x in v] for k, v in sp[w].items()} for w in sp},
              open(dst / "meta" / "occvla_split.json", "w"), indent=1)
    print(json.dumps(dict(episodes=ep, frames=idx)))


if __name__ == "__main__":
    main()
