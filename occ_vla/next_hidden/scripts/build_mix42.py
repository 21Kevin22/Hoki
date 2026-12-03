"""PREREG (42) copy of build_mix41.py ((41) file unchanged): the microwave episodes are those whose task is one of the
new (non-LIBERO) tasks -- (42) has three (ambiguous, upper, lower) instead of one.
Original header: PREREG (41) copy of build_mix35.py ((35) file unchanged): --full/--dst repo names, no fixed episode counts.
Original header: PREREG (35) short run: dataset occvla/microwave35_mix = the 200 microwave episodes (50 demos x 4, as in libero_microwave35)
+ a random subset of LIBERO training episodes (seed 0, whole episodes) until the LIBERO frames reach the microwave frames.
No image re-encoding: parquet tables are copied with episode_index / index renumbered to be contiguous. Run on the training host
(openpi venv) after libero_microwave35 exists there."""
import json, os, pathlib, shutil
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq

import sys
FULL = pathlib.Path(os.path.expanduser(f"~/.cache/huggingface/lerobot/{sys.argv[1] if len(sys.argv) > 1 else 'occvla/libero_microwave42'}"))
DST = pathlib.Path(os.path.expanduser(f"~/.cache/huggingface/lerobot/{sys.argv[2] if len(sys.argv) > 2 else 'occvla/microwave42_mix'}"))
info0 = json.load(open(FULL / "meta" / "info.json")); cs = info0["chunks_size"]
eps0 = [json.loads(l) for l in open(FULL / "meta" / "episodes.jsonl")]
tasks = [json.loads(l) for l in open(FULL / "meta" / "tasks.jsonl")]
SRC = pathlib.Path(os.path.expanduser("~/.cache/huggingface/lerobot/physical-intelligence/libero"))
NEW = {t["task"] for t in tasks} - {json.loads(l)["task"] for l in open(SRC / "meta" / "tasks.jsonl")}
assert len(NEW) == 3, NEW
micro = [e for e in eps0 if e["tasks"][0] in NEW]
libero = [e for e in eps0 if e["tasks"][0] not in NEW]
assert len(libero) == 1693 and len(micro) > 0
target = sum(e["length"] for e in micro)
order = np.random.default_rng(0).permutation(len(libero))
pick, tot = [], 0
for i in order:
    if tot >= target:
        break
    pick.append(libero[i]); tot += libero[i]["length"]
pick.sort(key=lambda e: e["episode_index"])
src = lambda e: FULL / "data" / f"chunk-{e // cs:03d}" / f"episode_{e:06d}.parquet"
if DST.exists():
    shutil.rmtree(DST)
(DST / "meta").mkdir(parents=True)
shutil.copy(FULL / "meta" / "stats.json", DST / "meta" / "stats.json")
eps, ep, idx, log = [], 0, 0, []
for e in pick + micro:
    t = pq.read_table(src(e["episode_index"])); n = t.num_rows; assert n == e["length"]
    t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", pa.array([ep] * n, pa.int64()))
    t = t.set_column(t.schema.get_field_index("index"), "index", pa.array(range(idx, idx + n), pa.int64()))
    out = DST / "data" / f"chunk-{ep // cs:03d}" / f"episode_{ep:06d}.parquet"; out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, out)
    eps.append({"episode_index": ep, "tasks": e["tasks"], "length": n})
    log.append(dict(new=ep, src=e["episode_index"], frames=n, microwave=e["tasks"][0] in NEW))
    ep += 1; idx += n
info = dict(info0, total_episodes=ep, total_frames=idx, total_chunks=(ep - 1) // cs + 1, splits={"train": f"0:{ep}"})
json.dump(info, open(DST / "meta" / "info.json", "w"), indent=4)
open(DST / "meta" / "tasks.jsonl", "w").writelines(json.dumps(x) + "\n" for x in tasks)
open(DST / "meta" / "episodes.jsonl", "w").writelines(json.dumps(x) + "\n" for x in eps)
json.dump(log, open(DST / "meta" / "occvla_mix.json", "w"), indent=1)
print(json.dumps(dict(episodes=ep, frames=idx, libero_episodes=len(pick), libero_frames=tot, microwave_frames=target)))
