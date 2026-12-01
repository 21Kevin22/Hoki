"""PREREG (35) hard gate, run on Hinton before ANY (35) training launch (smoke or main). Exit code != 0 blocks the launch.
Checks (each prints PASS/FAIL):
  split      demo and eval init states share no seed and no identical state vector
  demos      the 50 selected demos exist, are in demo-state order, and their expert json says success
  dataset    on the training host: meta total_episodes / total_frames as built (1893 / 346409), 200 added episodes
  norm       norm_stats.json on the training host = the pi05_libero one used for evaluation (md5)
  gpus       requested GPUs on the training host: no foreign memory use (> 500 MiB) and no other training of ours
  hostmem    training host memory use < 80 % before launch
  prereg     (main runs only) PREREG_main.md has a line "(35) 本番: host=H gpus=G batch=B steps=S" equal to the launch arguments
Usage: python scripts/preflight35.py --host adam --gpus 0,1 --batch 32 --steps 10000 [--smoke]"""
import argparse, json, os, re, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORM_MD5 = "03d102a77c0aa343afbf7569c97bbcba"
EXPECT = {"occvla/libero_microwave35": (1893, 396105, "occvla_added.json", 200), "occvla/microwave35_mix": (965, 245309, "occvla_mix.json", 965)}   # rebuilt after the audit (LIBERO-range demos)
ok = True


def res(name, good, msg=""):
    global ok
    ok &= bool(good)
    print(f"{'PASS' if good else 'FAIL'} {name} {msg}", flush=True)


def ssh(host, cmd):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], capture_output=True, text=True, timeout=120).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True); ap.add_argument("--gpus", required=True)
    ap.add_argument("--batch", type=int, required=True); ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--repo", default="occvla/libero_microwave35")
    a = ap.parse_args()
    DS = f"~/.cache/huggingface/lerobot/{a.repo}"; NE, NF, ADDF, NADD = EXPECT[a.repo]

    d = np.load(f"{HERE}/results/init35/demo_states.npz"); e = np.load(f"{HERE}/results/init35/eval_states.npz")
    same_seed = set(d["seeds"].tolist()) & set(e["seeds"].tolist())
    same_vec = sum(np.allclose(x, y) for x in d["states"] for y in e["states"])
    res("split", not same_seed and same_vec == 0, f"demo={len(d['seeds'])} eval={len(e['seeds'])} shared_seeds={len(same_seed)} identical_states={same_vec}")

    sel = [int(x) for x in open(f"{HERE}/results/demo35/selected50.txt").read().strip().split(",")]
    succ = [json.load(open(f"{HERE}/results/demo35/state{k}.json"))["summary"]["success"] for k in sel]
    first50 = [k for k in range(len(d["seeds"])) if os.path.exists(f"{HERE}/results/demo35/state{k}.json")
               and json.load(open(f"{HERE}/results/demo35/state{k}.json"))["summary"]["success"]][:50]
    res("demos", len(sel) == 50 and all(succ) and sel == first50, f"n={len(sel)} all_success={all(succ)} first50_rule={sel == first50}")

    meta = ssh(a.host, f"cat {DS}/meta/info.json; echo; python3 -c 'import json,os;print(len(json.load(open(os.path.expanduser(\"{DS}/meta/{ADDF}\")))))'")
    try:
        info = json.loads(meta[:meta.rindex("}") + 1]); added = int(meta.strip().split()[-1])
        res("dataset", info["total_episodes"] == NE and info["total_frames"] == NF and added == NADD,
            f"episodes={info['total_episodes']} frames={info['total_frames']} added={added}")
    except Exception as ex:
        res("dataset", False, f"cannot read meta on {a.host}: {ex}")

    md5 = ssh(a.host, "md5sum ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json").split()
    res("norm", bool(md5) and md5[0] == NORM_MD5, md5[0] if md5 else "missing")

    smi = ssh(a.host, "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits; echo ---; pgrep -af 'train35[.]py --exp-name' | grep -v pgrep")
    used = {int(i): int(u) for i, u in (l.split(",") for l in smi.split("---")[0].strip().splitlines())}
    busy = [g for g in map(int, a.gpus.split(",")) if used.get(g, 10 ** 6) > 500]
    ours = smi.split("---")[1].strip()
    res("gpus", not busy and not ours, f"used={used} busy={busy} own_training={'yes' if ours else 'no'}")

    mem = ssh(a.host, "free -m | awk '/Mem:/{print int($3*100/$2)}'").strip()
    res("hostmem", mem.isdigit() and int(mem) < 80, f"{mem}%")

    if a.smoke:
        print("SKIP prereg (smoke run)")
    else:
        pre = open(f"{HERE}/PREREG_main.md").read()
        want = f"(35) 本番: host={a.host} gpus={a.gpus} batch={a.batch} steps={a.steps} repo={a.repo}"
        res("prereg", want in pre, want)
    print("PREFLIGHT", "OK" if ok else "BLOCKED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
