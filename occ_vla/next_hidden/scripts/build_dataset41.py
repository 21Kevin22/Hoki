"""PREREG (41) (copy of build_dataset35.py; (35) file unchanged). Differences: (1) no-op frames are KEPT while the
fingers are still moving (|d gripper_qpos| > 1e-4 m to the next frame), so the closing/opening of open:pinch, take:pinch,
place:release is in the data; (2) --demos takes several directories (clean + DART variants) instead of repeating one;
(3) output repo name --dst.
Original header: PREREG (35) stage 2 (runs on dlsta, openpi venv): LIBERO training data (physical-intelligence/libero, LeRobot v2.0)
+ the 50 microwave-retrieval demos -> one LeRobot v2.0 dataset `occvla/libero_microwave35`.
LIBERO parquet files are hard-linked (not copied, not re-encoded); the new episodes are written in the same schema
(PNG image structs, 8-d state, 7-d actions, 10 fps) and appended as episodes 1693.. (each demo REPEAT times, see prereg).
No-op actions (|a[:6]| < 1e-4 and the same gripper command as the previous kept action) are dropped, as in LIBERO no_noops.
Usage: python build_dataset35.py --demos DIR_WITH_state*_demo.npz --ids 0,3,... --repeat 4"""
import argparse, io, json, os, pathlib, shutil
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from PIL import Image

SRC = pathlib.Path(os.path.expanduser("~/.cache/huggingface/lerobot/physical-intelligence/libero"))
TASK = "take the yellow and white mug out of the microwave and put it on the plate"


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return b.getvalue()


FINGER_EPS = 1e-4


def drop_noops(z):
    keep, prev = [], None
    g = z["state"][:, 6:8]
    for t, a in enumerate(z["actions"]):
        moving = t + 1 < len(g) and np.abs(g[t + 1] - g[t]).max() > FINGER_EPS
        if np.abs(a[:6]).max() < 1e-4 and (prev is None or a[6] == prev) and not moving:
            continue
        keep.append(t); prev = a[6]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="+", help="one directory per variant (clean, dart1, ...)"); ap.add_argument("--ids")
    ap.add_argument("--dst", default="occvla/libero_microwave41")
    a = ap.parse_args()
    DST = pathlib.Path(os.path.expanduser(f"~/.cache/huggingface/lerobot/{a.dst}"))
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "meta").mkdir(parents=True)
    for p in (SRC / "data").rglob("*.parquet"):          # hard links: no extra disk
        q = DST / p.relative_to(SRC); q.parent.mkdir(parents=True, exist_ok=True); os.link(p, q)
    info = json.load(open(SRC / "meta" / "info.json"))
    tasks = [json.loads(l) for l in open(SRC / "meta" / "tasks.jsonl")]
    eps = [json.loads(l) for l in open(SRC / "meta" / "episodes.jsonl")]
    shutil.copy(SRC / "meta" / "stats.json", DST / "meta" / "stats.json")   # training uses pi05_libero norm stats
    ti = len(tasks); tasks.append({"task_index": ti, "task": TASK})
    schema = pq.read_table(next((SRC / "data" / "chunk-000").glob("*.parquet"))).schema
    ep, idx = info["total_episodes"], info["total_frames"]
    log = []
    for r, ddir in enumerate(a.demos):
        for k in [int(x) for x in a.ids.split(",")]:
            z = dict(np.load(f"{ddir}/state{k}_demo.npz"))   # load each array once (lazy NpzFile re-reads per access)
            assert bool(z["success"])
            keep = drop_noops(z); n = len(keep)
            rows = dict(image=[{"bytes": png(z["image"][t]), "path": None} for t in keep],
                        wrist_image=[{"bytes": png(z["wrist_image"][t]), "path": None} for t in keep],
                        state=[z["state"][t].astype(np.float32).tolist() for t in keep],
                        actions=[np.clip(z["actions"][t], -1, 1).astype(np.float32).tolist() for t in keep],
                        timestamp=[float(i) / info["fps"] for i in range(n)], frame_index=list(range(n)),
                        episode_index=[ep] * n, index=list(range(idx, idx + n)), task_index=[ti] * n)
            out = DST / "data" / f"chunk-{ep // info['chunks_size']:03d}" / f"episode_{ep:06d}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(rows, schema=schema), out)
            eps.append({"episode_index": ep, "tasks": [TASK], "length": n})
            log.append(dict(episode=ep, demo=k, variant=ddir, frames=n, dropped_noops=len(z["actions"]) - n))
            ep += 1; idx += n
    info.update(total_episodes=ep, total_frames=idx, total_tasks=len(tasks),
                total_chunks=(ep - 1) // info["chunks_size"] + 1, splits={"train": f"0:{ep}"})
    json.dump(info, open(DST / "meta" / "info.json", "w"), indent=4)
    with open(DST / "meta" / "tasks.jsonl", "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in tasks)
    with open(DST / "meta" / "episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in eps)
    json.dump(log, open(DST / "meta" / "occvla_added.json", "w"), indent=1)
    print(json.dumps(dict(total_episodes=ep, total_frames=idx, added_frames=idx - info["total_frames"] if False else sum(x["frames"] for x in log))))


if __name__ == "__main__":
    main()
