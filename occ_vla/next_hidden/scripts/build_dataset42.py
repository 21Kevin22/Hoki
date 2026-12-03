"""PREREG (42) + addenda 2/4 (copy of build_dataset41.py; (35)/(41) files unchanged).
Training data for the stacked two-microwave task (one LoRA run):
  - hidden-mug demos: per microwave the first 50 demo states (results/demo42/states.txt order), each with its clean demo
    (if it succeeded) + up to 3 successful DART demos (seeds 1..5 in order), as in (41) rev 2;
  - every hidden-mug demo is written TWICE: once with the ambiguous instruction and once with the location instruction
    (upper = microwave_2, lower = microwave_1) -- "each demo gets both instructions";
  - visible-mug demos (addendum 2 item 5): 20 successful demos with the ambiguous instruction only.
No-op handling, image/state/action schema and LIBERO hard links are exactly as in build_dataset41.py.
Two steps (the demos live on Hinton, the LIBERO dataset on dlsta):
  python build_dataset42.py select  --root results/demo42 --visible results/demo42vis --out results/demo42/selection.json
  python build_dataset42.py build   --root <copied demo root> --selection selection.json [--dst occvla/libero_microwave42]
  python build_dataset42.py buildmix --root ... --selection ... [--dst occvla/microwave42_mix]
buildmix (addendum 5, Kevin's choice "LIBERO を 2 回ずつ入れる"): the microwave rows (579k frames with both labels) exceed all of
LIBERO (273k), so the half/half mix of (35)/(41) is kept by putting EVERY LIBERO training episode in twice (copied, renumbered),
followed by the microwave episodes, written straight into the mix (no intermediate full dataset: dlsta disk stays < 95%)."""
import argparse, json, os, pathlib, shutil
import numpy as np

AMBIG = "put the yellow and white mug on the plate"
LOC = {"microwave_2": "take the yellow and white mug out of the upper microwave and put it on the plate",
       "microwave_1": "take the yellow and white mug out of the lower microwave and put it on the plate"}
N_STATES, N_DART, N_VISIBLE = 50, 3, 20


def ok(p):
    try:
        return bool(json.load(open(p))["summary"]["success"])
    except Exception:
        return False


def select(a):
    rows = [l.split() for l in open(f"{a.root}/states.txt") if l.strip()]
    sel, report = [], {}
    for mw in ["microwave_1", "microwave_2"]:
        st = [(b, k) for m, b, k in rows if m == mw][:N_STATES]
        assert len(st) == N_STATES, (mw, len(st))
        n_clean = n_dart = 0; short = []
        for b, k in st:
            rel = lambda v: f"{v}/{mw}_b{b}/state{k}"
            if ok(f"{a.root}/{rel('clean')}.json"):
                sel.append(dict(npz=f"{rel('clean')}_demo.npz", mw=mw, variant="clean", hidden=True)); n_clean += 1
            darts = [v for v in ["dart1", "dart2", "dart3", "dart4", "dart5"] if ok(f"{a.root}/{rel(v)}.json")][:N_DART]
            for v in darts:
                sel.append(dict(npz=f"{rel(v)}_demo.npz", mw=mw, variant=v, hidden=True)); n_dart += 1
            if len(darts) < N_DART:
                short.append(f"b{b}s{k}:{len(darts)}")
        report[mw] = dict(states=N_STATES, clean_ok=n_clean, dart=n_dart, dart_short=short)
    vis = [l.split() for l in open(f"{a.visible}/states.txt") if l.strip()]
    nv = 0
    for b, k in vis:
        if nv >= N_VISIBLE:
            break
        if ok(f"{a.visible}/clean/b{b}/state{k}.json"):
            sel.append(dict(npz=f"VIS/clean/b{b}/state{k}_demo.npz", mw=None, variant="visible", hidden=False)); nv += 1
    report["visible"] = nv
    json.dump(dict(selection=sel, report=report), open(a.out, "w"), indent=1)
    print(json.dumps(report, indent=1))


def build(a, mix=False):
    import pyarrow as pa, pyarrow.parquet as pq
    from build_dataset41 import SRC, png, drop_noops
    S = json.load(open(a.selection))["selection"]
    DST = pathlib.Path(os.path.expanduser(f"~/.cache/huggingface/lerobot/{a.dst}"))
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "meta").mkdir(parents=True)
    info = json.load(open(SRC / "meta" / "info.json"))
    tasks = [json.loads(l) for l in open(SRC / "meta" / "tasks.jsonl")]
    eps = [json.loads(l) for l in open(SRC / "meta" / "episodes.jsonl")]
    cs = info["chunks_size"]
    if not mix:
        for p in (SRC / "data").rglob("*.parquet"):
            q = DST / p.relative_to(SRC); q.parent.mkdir(parents=True, exist_ok=True); os.link(p, q)
    else:   # every LIBERO episode twice, renumbered contiguously
        lib, eps, ep, idx = eps, [], 0, 0
        for rep in range(2):
            for e in lib:
                t = pq.read_table(SRC / "data" / f"chunk-{e['episode_index'] // cs:03d}" / f"episode_{e['episode_index']:06d}.parquet")
                n = t.num_rows; assert n == e["length"]
                t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", pa.array([ep] * n, pa.int64()))
                t = t.set_column(t.schema.get_field_index("index"), "index", pa.array(range(idx, idx + n), pa.int64()))
                out = DST / "data" / f"chunk-{ep // cs:03d}" / f"episode_{ep:06d}.parquet"; out.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(t, out)
                eps.append({"episode_index": ep, "tasks": e["tasks"], "length": n}); ep += 1; idx += n
        info = dict(info, total_episodes=ep, total_frames=idx)
    shutil.copy(SRC / "meta" / "stats.json", DST / "meta" / "stats.json")
    tid = {}
    for t in [AMBIG, LOC["microwave_2"], LOC["microwave_1"]]:
        tid[t] = len(tasks); tasks.append({"task_index": tid[t], "task": t})
    schema = pq.read_table(next((SRC / "data" / "chunk-000").glob("*.parquet"))).schema
    ep, idx, log = info["total_episodes"], info["total_frames"], []
    for s in S:
        path = s["npz"].replace("VIS/", a.visible_root.rstrip("/") + "/") if s["npz"].startswith("VIS/") else f"{a.root}/{s['npz']}"
        z = dict(np.load(path)); assert bool(z["success"]), path
        keep = drop_noops(z); n = len(keep)
        cols = dict(image=[{"bytes": png(z["image"][t]), "path": None} for t in keep],
                    wrist_image=[{"bytes": png(z["wrist_image"][t]), "path": None} for t in keep],
                    state=[z["state"][t].astype(np.float32).tolist() for t in keep],
                    actions=[np.clip(z["actions"][t], -1, 1).astype(np.float32).tolist() for t in keep])
        for task in ([AMBIG, LOC[s["mw"]]] if s["hidden"] else [AMBIG]):
            rows = dict(cols, timestamp=[float(i) / info["fps"] for i in range(n)], frame_index=list(range(n)),
                        episode_index=[ep] * n, index=list(range(idx, idx + n)), task_index=[tid[task]] * n)
            out = DST / "data" / f"chunk-{ep // info['chunks_size']:03d}" / f"episode_{ep:06d}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(rows, schema=schema), out)
            eps.append({"episode_index": ep, "tasks": [task], "length": n})
            log.append(dict(episode=ep, npz=s["npz"], mw=s["mw"], variant=s["variant"], task=task, frames=n,
                            dropped_noops=len(z["actions"]) - n))
            ep += 1; idx += n
    info.update(total_episodes=ep, total_frames=idx, total_tasks=len(tasks),
                total_chunks=(ep - 1) // info["chunks_size"] + 1, splits={"train": f"0:{ep}"})
    json.dump(info, open(DST / "meta" / "info.json", "w"), indent=4)
    open(DST / "meta" / "tasks.jsonl", "w").writelines(json.dumps(t) + "\n" for t in tasks)
    open(DST / "meta" / "episodes.jsonl", "w").writelines(json.dumps(e) + "\n" for e in eps)
    json.dump(log, open(DST / "meta" / "occvla_added.json", "w"), indent=1)
    print(json.dumps(dict(total_episodes=ep, total_frames=idx, added_episodes=len(log), added_frames=sum(x["frames"] for x in log))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "build", "buildmix"])
    ap.add_argument("--root", default="results/demo42"); ap.add_argument("--visible", default="results/demo42vis")
    ap.add_argument("--visible-root", default=None, help="build: where the visible demos were copied (default --visible)")
    ap.add_argument("--out", default="results/demo42/selection.json"); ap.add_argument("--selection")
    ap.add_argument("--dst", default="occvla/libero_microwave42")
    a = ap.parse_args()
    a.visible_root = a.visible_root or a.visible
    select(a) if a.cmd == "select" else build(a, mix=(a.cmd == "buildmix"))
