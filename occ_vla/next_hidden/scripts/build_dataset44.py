"""PREREG (42) add. 12 rev 1 note 10: training data for main44 (build_dataset42.py / build_dataset41.py unchanged).
main44 mix = occvla/microwave42_mix exactly as it is (every LIBERO training episode twice + the (42) microwave demos, as
in main42) + NEW episodes appended after it:
  1. stage-1 rewind demos  results/k42/h12/S1/<lab>/t<t>_s<seed>/state<k>_demo.npz
  2. add. 11 stage-1 demos results/k42/h11/S1/<variant>/off<o>/<lab>/state<k>_demo.npz
Per site (label, state, time point): the clean demo if env_done + the first 2 env_done DART demos in seed order.
env_done is read from each json's summary (not from .done files). ONE instruction per demo: within each source, in the order
(label, state, time point, seed/variant), demos alternate location instruction (even position) / ambiguous instruction (odd).
lower = microwave_1, upper = microwave_2. No-op dropping and the image/state/action schema are those of build_dataset41.py.
No subtask (per-phase) instructions (note 10).
  python scripts/build_dataset44.py select --out results/k42/main44_selection.json
  python scripts/build_dataset44.py build  --selection ... --base-meta <dir with microwave42_mix meta> --out <staging dir>
build writes data/chunk-*/episode_*.parquet numbered after microwave42_mix (4128 episodes, 1,125,995 frames) and the merged
meta (info.json, episodes.jsonl, tasks.jsonl unchanged, stats.json unchanged, occvla_added.json = main42's list + the new
rows); copying the staging dir on top of a copy of microwave42_mix gives occvla/microwave44_mix."""
import argparse, glob, io, json, os, pathlib, shutil
import numpy as np

AMBIG = "put the yellow and white mug on the plate"
LOC = {"lower": "take the yellow and white mug out of the lower microwave and put it on the plate",
       "upper": "take the yellow and white mug out of the upper microwave and put it on the plate"}
LABS = ("lower", "upper")
FINGER_EPS = 1e-4


def drop_noops(z):                       # == build_dataset41.drop_noops (copied: that module needs the LIBERO dataset path)
    keep, prev = [], None
    g = z["state"][:, 6:8]
    for t, a in enumerate(z["actions"]):
        moving = t + 1 < len(g) and np.abs(g[t + 1] - g[t]).max() > FINGER_EPS
        if np.abs(a[:6]).max() < 1e-4 and (prev is None or a[6] == prev) and not moving:
            continue
        keep.append(t); prev = a[6]
    return keep


def png(a):
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return b.getvalue()


def env_done(p):
    try:
        return bool(json.load(open(p))["summary"].get("env_done"))
    except Exception:
        return False


def select(a):
    sel = {"h12": [], "h11": []}
    # h12: sites = (lab, k, t); seeds 0 (clean), 1..5 (DART)
    sites = sorted({(f.split("/")[-3], int(f.split("/")[-1][5:-5]), int(f.split("/")[-2][1:].split("_s")[0]))
                    for f in glob.glob("results/k42/h12/S1/*/t*_s*/state*.json")}, key=lambda s: (LABS.index(s[0]), s[1], s[2]))
    for lab, k, t in sites:
        d = lambda s: f"results/k42/h12/S1/{lab}/t{t}_s{s}/state{k}"
        cl = [0] if env_done(d(0) + ".json") else []
        dart = [s for s in range(1, 6) if env_done(d(s) + ".json")][:2]
        sel["h12"] += [dict(npz=d(s) + "_demo.npz", lab=lab, state=k, t=t, seed=s) for s in cl + dart]
    # h11: sites = (lab, k, offset); variants clean, dart1..5
    sites = sorted({(f.split("/")[-2], int(f.split("/")[-1][5:-5]), int(f.split("/")[-3][3:]))
                    for f in glob.glob("results/k42/h11/S1/*/off*/*/state*.json")}, key=lambda s: (LABS.index(s[0]), s[1], s[2]))
    for lab, k, o in sites:
        d = lambda v: f"results/k42/h11/S1/{v}/off{o}/{lab}/state{k}"
        cl = ["clean"] if env_done(d("clean") + ".json") else []
        dart = [v for v in ["dart1", "dart2", "dart3", "dart4", "dart5"] if env_done(d(v) + ".json")][:2]
        sel["h11"] += [dict(npz=d(v) + "_demo.npz", lab=lab, state=k, t=o, seed=v) for v in cl + dart]
    for src in sel:
        for i, s in enumerate(sel[src]):
            s["task"] = LOC[s["lab"]] if i % 2 == 0 else AMBIG
    rep = {src: dict(n=len(v), loc=sum(s["task"] != AMBIG for s in v), ambig=sum(s["task"] == AMBIG for s in v),
                     by_lab={l: sum(s["lab"] == l for s in v) for l in LABS}) for src, v in sel.items()}
    json.dump(dict(selection=sel, report=rep), open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


def _length(npz):
    z = np.load(npz); assert bool(z["success"]), npz
    zz = dict(state=z["state"], actions=z["actions"])
    return len(drop_noops(zz)), len(zz["actions"])


def _write(job):
    import pyarrow as pa, pyarrow.parquet as pq
    s, ep, idx, out, cs, fps, task_index, schema_path = job
    z = dict(np.load(s["npz"])); keep = drop_noops(z); n = len(keep)
    rows = dict(image=[{"bytes": png(z["image"][t]), "path": None} for t in keep],
                wrist_image=[{"bytes": png(z["wrist_image"][t]), "path": None} for t in keep],
                state=[z["state"][t].astype(np.float32).tolist() for t in keep],
                actions=[np.clip(z["actions"][t], -1, 1).astype(np.float32).tolist() for t in keep],
                timestamp=[float(i) / fps for i in range(n)], frame_index=list(range(n)),
                episode_index=[ep] * n, index=list(range(idx, idx + n)), task_index=[task_index] * n)
    p = pathlib.Path(out) / "data" / f"chunk-{ep // cs:03d}" / f"episode_{ep:06d}.parquet"; p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows, schema=pq.read_schema(schema_path)), p)
    return ep, n


def build(a):
    """two passes so that the work can run in parallel: (1) kept lengths -> episode / frame numbers, (2) write parquet."""
    from multiprocessing import Pool
    S = json.load(open(a.selection))["selection"]
    base = pathlib.Path(a.base_meta); out = pathlib.Path(a.out)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    info = json.load(open(base / "info.json")); cs = info["chunks_size"]
    tasks = [json.loads(l) for l in open(base / "tasks.jsonl")]
    tid = {t["task"]: t["task_index"] for t in tasks}
    assert all(x in tid for x in [AMBIG, *LOC.values()])
    eps = [json.loads(l) for l in open(base / "episodes.jsonl")]
    assert len(eps) == info["total_episodes"] == 4128 and info["total_frames"] == 1125995, "base is not microwave42_mix"
    log = json.load(open(base / "occvla_added.json"))
    flat = [(src, s) for src in ("h12", "h11") for s in S[src]]
    with Pool(a.workers) as pool:
        lens = pool.map(_length, [s["npz"] for _, s in flat], chunksize=4)
    print("pass 1 done", len(lens), sum(n for n, _ in lens), flush=True)
    ep, idx, new, jobs = info["total_episodes"], info["total_frames"], [], []
    for (src, s), (n, n_all) in zip(flat, lens):
        jobs.append((s, ep, idx, str(out), cs, info["fps"], tid[s["task"]], a.schema_parquet))
        eps.append({"episode_index": ep, "tasks": [s["task"]], "length": n})
        new.append(dict(episode=ep, source=src, npz=s["npz"], lab=s["lab"], state=s["state"], t=s["t"], seed=s["seed"],
                        task=s["task"], frames=n, dropped_noops=n_all - n))
        ep += 1; idx += n
    done = 0
    with Pool(a.workers) as pool:
        for e, n in pool.imap_unordered(_write, jobs):
            assert n == eps[e]["length"], (e, n)
            done += 1
            if done % 100 == 0:
                print("written", done, flush=True)
    info.update(total_episodes=ep, total_frames=idx, total_chunks=(ep - 1) // cs + 1, splits={"train": f"0:{ep}"})
    json.dump(info, open(out / "meta" / "info.json", "w"), indent=4)
    shutil.copy(base / "tasks.jsonl", out / "meta" / "tasks.jsonl"); shutil.copy(base / "stats.json", out / "meta" / "stats.json")
    open(out / "meta" / "episodes.jsonl", "w").writelines(json.dumps(e) + "\n" for e in eps)
    json.dump(log + new, open(out / "meta" / "occvla_added.json", "w"), indent=1)
    print(json.dumps(dict(total_episodes=ep, total_frames=idx, new_episodes=len(new), new_frames=sum(x["frames"] for x in new),
                          by_source={src: sum(x["frames"] for x in new if x["source"] == src) for src in ("h12", "h11")})))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "build"])
    ap.add_argument("--out"); ap.add_argument("--selection"); ap.add_argument("--base-meta"); ap.add_argument("--schema-parquet"); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    select(a) if a.cmd == "select" else build(a)
