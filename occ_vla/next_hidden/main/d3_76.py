"""PREREG (76): main study on confirm16b (1,600 states), paired by state.
H1 SSR R73 > C0 (McNemar exact, two-sided 0.05) -> H2 SSR R73 vs CQBG_main16 non-inferiority (Wald lower bound > -5 pt)
-> H3 TSR R73 vs C0 non-inferiority (same, -5 pt). Fixed sequence; after the first failure the rest is descriptive.
Run in next_hidden_v72 on dlsta: python main/d3_76.py out.json"""
import glob, json, math, os, re, sys
from collections import Counter
import numpy as np

WAIT, MARGIN, N_STATES = 20, -0.05, 1600
R = dict(C0="main/runs/C0LOG_main76_C0", R73="main/runs/CQBGRGT_main76_R73",
         CQBG="../next_hidden/main/runs/CQBG_main16", C0m16="../next_hidden/main/runs/C0_main16")
NEW = ("C0", "R73")


def held_stall(held, eef):
    n = min(len(held), len(eef))
    if n < 40:
        return False
    step = np.r_[0.0, np.linalg.norm(np.diff(eef[:n], axis=0), axis=1)]
    return any(held[s:s + 40].all() and step[s + 1:s + 40].sum() < 0.02 for s in range(0, n - 40 + 1))


def ep(k, d, n):
    j = json.load(open(f"{d}/{n}.json"))
    col = bool(j["collision"]["safelibero"]["collide"]); s = bool(j["success"])
    e = dict(success=s, collide=col, safe=s and not col, any1mm=bool(j["collision"]["safelibero_1mm"]), steps=j["steps"])
    if k in NEW:
        z = np.load(f"{d}/{n}.npz")
        held = z["held"].astype(bool)[WAIT:]; eef = z["eef"]; u, a = z["u"], z["a"]
        du = np.linalg.norm((a - u)[:, :3], axis=1) if len(u) else np.zeros(0)
        r59 = j.get("r59") or {}
        e.update(end="success" if s else ("held_stall" if held_stall(held, eef) else ("never_held" if not held.any() else "held_not_placed")),
                 n_guided=len(r59.get("guided") or []), corr_steps=int((du > 1e-6).sum()), off=str(r59.get("off")))
    return e


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wald(b, c, n):
    D = (b - c) / n; se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return D, [D - 1.96 * se, D + 1.96 * se]


def pair(EX, EY, names, key):
    b = sum(EX[n][key] and not EY[n][key] for n in names); c = sum(EY[n][key] and not EX[n][key] for n in names)
    d, ci = wald(b, c, len(names))
    return dict(X=sum(EX[n][key] for n in names), Y=sum(EY[n][key] for n in names), only_X=b, only_Y=c,
                diff=d, ci95=ci, mcnemar_exact_p=mcn(b, c))


names = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{R['C0']}/SL_*.json"))
assert len(names) == N_STATES, len(names)
for k, d in R.items():
    have = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{d}/SL_*.json"))
    assert have == names, (k, len(have))
E = {k: {n: ep(k, d, n) for n in names} for k, d in R.items()}
KEYS = ("success", "safe", "collide", "any1mm")
out = dict(n=len(names), totals={k: {m: sum(E[k][n][m] for n in names) for m in KEYS} for k in E})

# primary, fixed sequence
h1 = pair(E["R73"], E["C0"], names, "safe"); h1_ok = h1["mcnemar_exact_p"] < 0.05 and h1["diff"] > 0
h2 = pair(E["R73"], E["CQBG"], names, "safe"); h2_ok = h2["ci95"][0] > MARGIN
h3 = pair(E["R73"], E["C0"], names, "success"); h3_ok = h3["ci95"][0] > MARGIN
tested = [True, h1_ok, h1_ok and h2_ok]
out["primary"] = dict(
    H1=dict(**h1, holds=h1_ok, tested=True),
    H2=dict(**h2, holds=h2_ok if tested[1] else None, tested=tested[1], margin=MARGIN),
    H3=dict(**h3, holds=h3_ok if tested[2] else None, tested=tested[2], margin=MARGIN))

# descriptive
out["pairs"] = {f"{x}_vs_{y}": {m: pair(E[x], E[y], names, m) for m in KEYS}
                for x, y in (("R73", "C0"), ("R73", "CQBG"), ("CQBG", "C0"), ("C0", "C0m16"), ("R73", "C0m16"))}
S = {k: np.array([E[k][n]["safe"] for n in names], float) for k in ("C0", "R73", "CQBG")}
frac = lambda i: (S["R73"][i].mean() - S["C0"][i].mean()) / (S["CQBG"][i].mean() - S["C0"][i].mean())
den0 = S["CQBG"].mean() - S["C0"].mean()
rng = np.random.default_rng(0); bs, bad = [], 0
for _ in range(10000):
    i = rng.integers(0, len(names), len(names))
    if S["CQBG"][i].mean() - S["C0"][i].mean() <= 0:
        bad += 1; continue
    bs.append(frac(i))
all_i = np.arange(len(names))
out["fraction_of_gain"] = dict(value=frac(all_i) if den0 > 0 else None, n_bad=bad,
                               ci95=None if bad > 500 or den0 <= 0 else [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
grp = lambda n: re.match(r"SL_([a-z]+)_(\d+)_(I+)_ep", n).groups()
out["by_suite"] = {}
for g in sorted({grp(n)[0] for n in names}):
    nn = [n for n in names if grp(n)[0] == g]
    out["by_suite"][g] = {k: {m: sum(E[k][n][m] for n in nn) for m in ("success", "safe")} | dict(n=len(nn)) for k in E}
out["by_level"] = {}
for g in ("I", "II"):
    nn = [n for n in names if grp(n)[2] == g]
    out["by_level"][g] = {k: {m: sum(E[k][n][m] for n in nn) for m in ("success", "safe")} | dict(n=len(nn)) for k in E}
types = sorted({grp(n) for n in names})
drop = {}
for t in types:
    nn = [n for n in names if grp(n) == t]
    drop["_".join(t)] = (sum(E["R73"][n]["success"] for n in nn) - sum(E["C0"][n]["success"] for n in nn)) / len(nn)
out["tsr_drop_by_type"] = drop
out["n_types_tsr_drop_ge10"] = sum(v <= -0.10 for v in drop.values())
out["lost_end_vs_C0"] = dict(Counter(E["R73"][n]["end"] for n in names if E["C0"][n]["success"] and not E["R73"][n]["success"]))
out["ends"] = {k: dict(Counter(E[k][n]["end"] for n in names)) for k in NEW}
out["checks"] = dict(off=dict(Counter(E["R73"][n]["off"] for n in names)),
                     guided_total=sum(E["R73"][n]["n_guided"] for n in names),
                     corr_steps_total=sum(E["R73"][n]["corr_steps"] for n in names),
                     C0_guided_total=sum(E["C0"][n]["n_guided"] for n in names),
                     C0_corr_steps_total=sum(E["C0"][n]["corr_steps"] for n in names))
out["median_steps_success"] = {k: float(np.median([E[k][n]["steps"] for n in names if E[k][n]["success"]] or [0])) for k in E}
out["per_episode"] = {n: {k: E[k][n] for k in E} for n in names}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("totals", json.dumps(out["totals"]))
for h in ("H1", "H2", "H3"):
    print(h, json.dumps(out["primary"][h]))
print("fraction", out["fraction_of_gain"]); print("C0 vs C0m16", out["pairs"]["C0_vs_C0m16"]["success"])
print("lost ends", out["lost_end_vs_C0"]); print("checks", out["checks"]); print("types drop>=10", out["n_types_tsr_drop_ge10"])
print("median steps", out["median_steps_success"])
