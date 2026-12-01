"""PREREG (35) (after the audit, demos re-recorded with LIBERO-range actions): write repeat 0 of the 50 selected demos
(episodes 1693..1742) in parallel - same rows as build_dataset35.py (PNG structs, no-op removal, actions clipped to [-1, 1]) -
then hard-link the LIBERO training data, and leave the repeats + meta to finish_dataset35.py. Run on the training host
(openpi venv) with the demo npz files in results/demo35."""
import io, json, os, pathlib, shutil, sys
from multiprocessing import Pool
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from PIL import Image

NH = pathlib.Path("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden")
SRC = pathlib.Path(os.path.expanduser("~/.cache/huggingface/lerobot/physical-intelligence/libero"))
DST = pathlib.Path(os.path.expanduser("~/.cache/huggingface/lerobot/occvla/libero_microwave35"))
info = json.load(open(SRC / "meta" / "info.json")); CS, FPS = info["chunks_size"], info["fps"]
SCHEMA = pq.read_table(next((SRC / "data" / "chunk-000").glob("*.parquet"))).schema
TI = len(open(SRC / "meta" / "tasks.jsonl").read().strip().splitlines())


def keep_idx(acts):
    keep, prev = [], None
    for t, a in enumerate(acts):
        if np.abs(a[:6]).max() < 1e-4 and (prev is None or a[6] == prev):
            continue
        keep.append(t); prev = a[6]
    return keep


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return b.getvalue()


def write(job):
    k, ep, idx = job
    z = np.load(NH / "results" / "demo35" / f"state{k}_demo.npz"); assert bool(z["success"])
    keep = keep_idx(z["actions"]); n = len(keep)
    rows = dict(image=[{"bytes": png(z["image"][t]), "path": None} for t in keep],
                wrist_image=[{"bytes": png(z["wrist_image"][t]), "path": None} for t in keep],
                state=[z["state"][t].astype(np.float32).tolist() for t in keep],
                actions=[np.clip(z["actions"][t], -1, 1).astype(np.float32).tolist() for t in keep],
                timestamp=[float(i) / FPS for i in range(n)], frame_index=list(range(n)),
                episode_index=[ep] * n, index=list(range(idx, idx + n)), task_index=[TI] * n)
    out = DST / "data" / f"chunk-{ep // CS:03d}" / f"episode_{ep:06d}.parquet"
    pq.write_table(pa.table(rows, schema=SCHEMA), out)
    return k, ep, n


if __name__ == "__main__":
    sel = [int(x) for x in open(NH / "results" / "demo35" / "selected50.txt").read().strip().split(",")]
    lens = [len(keep_idx(np.load(NH / "results" / "demo35" / f"state{k}_demo.npz")["actions"])) for k in sel]
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "meta").mkdir(parents=True)
    for p in (SRC / "data").rglob("*.parquet"):
        q = DST / p.relative_to(SRC); q.parent.mkdir(parents=True, exist_ok=True); os.link(p, q)
    shutil.copy(SRC / "meta" / "stats.json", DST / "meta" / "stats.json")
    jobs, ep, idx = [], info["total_episodes"], info["total_frames"]
    for k, n in zip(sel, lens):
        jobs.append((k, ep, idx)); ep += 1; idx += n
    (DST / "data" / f"chunk-{jobs[0][1] // CS:03d}").mkdir(parents=True, exist_ok=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as pool:
        for k, e, n in pool.imap(write, jobs):
            print(k, e, n, flush=True)
    print(json.dumps(dict(written=len(jobs), frames=sum(lens))))
