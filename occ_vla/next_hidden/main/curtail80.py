"""PREREG (80) 補足 2: deterministic curtailment of Stage 1 (dev). Every minute, from the finished runs only:
  condition 1 fails for certain when the largest possible final sum over the 200 plain-LIBERO pairs of
    (fix success - C0 success) is <= -10 (unfinished pair: +1 if neither ran, fix_success if only the fix ran,
    1 - C0_success if only C0 ran);
  condition 2 fails for certain when (R73 safe successes so far) - (fix safe successes so far + fix unfinished) >= 10
    on the 96 SafeLIBERO states.
A fix that fails for certain gets results/SKIP80_dev80_<fix> (its runner skips the rest). When all three fail, C0 and R73
are skipped too. Logs only names and times (results/logs/run80_curtail.log, results/logs/run80_curtail.json), never counts.
Stops when results/logs/run80_dev.exit exists. usage (in next_hidden_v80): python3 main/curtail80.py   (stdlib only)"""
import json, os, time

FIX = ("NG", "FX", "VX")
STD = [f"SL_STD_{s}_{i}_ep{j:02d}" for s in ("spatial", "object", "goal", "10") for i in range(10) for j in range(5)]
DEV = [f"SL_{s}_{i}_{L}_ep{j:02d}" for s in ("goal", "long", "object", "spatial") for i in range(4) for L in ("I", "II")
       for j in range(3)]
assert len(STD) == 200 and len(DEV) == 96
LOG = "results/logs"


def read(d, stem, safe):
    try:
        j = json.load(open(f"main/runs/{d}/{stem}.json"))
    except (OSError, ValueError):
        return None                                # not finished (or being written): unknown
    if not safe:
        return int(bool(j["success"]))
    return int(bool(j["success"]) and not bool(j["collision"]["safelibero"]["collide"]))


def cond1_fails(f):
    best = 0
    for s in STD:
        x, c = read(f"CQBGRGT_dev80_{f}", s, False), read("C0_dev80_C0", s, False)
        best += (x - c) if x is not None and c is not None else (1 if x is None and c is None else (x if c is None else 1 - c))
    return best <= -10


def cond2_fails(f):
    r = sum(v for v in (read("CQBGRGT_dev80_R73", s, True) for s in DEV) if v is not None)
    fx = [read(f"CQBGRGT_dev80_{f}", s, True) for s in DEV]
    return r - (sum(v for v in fx if v is not None) + sum(v is None for v in fx)) >= 10


def skip(tag, why, state):
    p = f"results/SKIP80_dev80_{tag}"
    if not os.path.exists(p):
        open(p, "w").write(why + "\n")
        state[tag] = dict(why=why, t=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
        json.dump(state, open(f"{LOG}/run80_curtail.json", "w"), indent=1)
        print(state[tag]["t"], "skip", tag, why, file=open(f"{LOG}/run80_curtail.log", "a"), flush=True)


state = json.load(open(f"{LOG}/run80_curtail.json")) if os.path.exists(f"{LOG}/run80_curtail.json") else {}
while not os.path.exists(f"{LOG}/run80_dev.exit"):
    for f in FIX:
        if f in state:
            continue
        if cond1_fails(f):
            skip(f, "condition 1 fails for certain", state)
        elif cond2_fails(f):
            skip(f, "condition 2 fails for certain", state)
    if all(f in state for f in FIX):
        skip("C0", "all three fixes fail for certain", state)
        skip("R73", "all three fixes fail for certain", state)
    time.sleep(60)
print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "stop (run80_dev.exit)", file=open(f"{LOG}/run80_curtail.log", "a"))
