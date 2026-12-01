"""PREREG (35) stage 2, finishing step: build_dataset35.py wrote repeat 0 (episodes 1693..1742, one per selected demo, in
the selected order) but re-encoded the PNGs for every repeat (~4 min/episode). Repeats 1..3 are byte-identical apart from
episode_index / index, so they are written from the repeat-0 parquet with those two columns renumbered; then the meta files.
Run on dlsta with the openpi venv."""
import json, os, pathlib, shutil
import pyarrow as pa, pyarrow.parquet as pq
SRC = pathlib.Path(os.path.expanduser("~/.cache/huggingface/lerobot/physical-intelligence/libero"))
DST = pathlib.Path(os.path.expanduser("~/.cache/huggingface/lerobot/occvla/libero_microwave35"))
TASK = "take the yellow and white mug out of the microwave and put it on the plate"
SEL = [int(x) for x in open("/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden/results/demo35/selected50.txt").read().strip().split(",")]
info = json.load(open(SRC / "meta" / "info.json")); cs = info["chunks_size"]
tasks = [json.loads(l) for l in open(SRC / "meta" / "tasks.jsonl")]
eps = [json.loads(l) for l in open(SRC / "meta" / "episodes.jsonl")]
ti = len(tasks); tasks.append({"task_index": ti, "task": TASK})
first, n0 = info["total_episodes"], len(SEL)
path = lambda e: DST / "data" / f"chunk-{e // cs:03d}" / f"episode_{e:06d}.parquet"
base = [pq.read_table(path(first + j)) for j in range(n0)]
for j, t in enumerate(base):
    assert t.column("episode_index")[0].as_py() == first + j and t.column("task_index")[0].as_py() == ti
ep, idx, log = first, info["total_frames"], []
for r in range(4):
    for j, t in enumerate(base):
        n = t.num_rows
        if r == 0:
            assert t.column("index")[0].as_py() == idx, (j, t.column("index")[0].as_py(), idx)
        else:
            t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", pa.array([ep] * n, pa.int64()))
            t = t.set_column(t.schema.get_field_index("index"), "index", pa.array(range(idx, idx + n), pa.int64()))
            path(ep).parent.mkdir(parents=True, exist_ok=True); pq.write_table(t, path(ep))
        eps.append({"episode_index": ep, "tasks": [TASK], "length": n})
        log.append(dict(episode=ep, demo=SEL[j], repeat=r, frames=n)); ep += 1; idx += n
info.update(total_episodes=ep, total_frames=idx, total_tasks=len(tasks), total_chunks=(ep - 1) // cs + 1, splits={"train": f"0:{ep}"})
json.dump(info, open(DST / "meta" / "info.json", "w"), indent=4)
open(DST / "meta" / "tasks.jsonl", "w").writelines(json.dumps(x) + "\n" for x in tasks)
open(DST / "meta" / "episodes.jsonl", "w").writelines(json.dumps(x) + "\n" for x in eps)
json.dump(log, open(DST / "meta" / "occvla_added.json", "w"), indent=1)
print(json.dumps(dict(total_episodes=ep, total_frames=idx, added_frames=sum(x["frames"] for x in log),
                      libero_frames=info["total_frames"] - sum(x["frames"] for x in log))))
