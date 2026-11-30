"""PREREG (29): job lists for dlsta GPUs 0-4 (round robin, one episode per line)."""
import json, zipfile, io, numpy as np, pathlib
H = pathlib.Path(__file__).resolve().parents[1]
P = {"C0": "{}", "CQB": '{"margin_m":0.005,"gamma":0.5}', "CQBG": '{"margin_m":0.005,"gamma":0.5,"lam":0.1}', "CQBGT": '{"margin_m":0.005,"gamma":0.5,"lam":0.1}'}
jobs = []
for c in ("CQBGT", "CQBG", "C0", "CQB"):
    for t in ("T1", "T2", "T5"):
        n = len(np.load(H / "main" / "init_states_diag" / f"{t}_k2_near_stable.npz")["diag"])
        jobs += [f"{c} {t}@k2 near {i}-{i} main29 {P[c]}" for i in range(n)]
for c in ("CQBGT", "CQBG"):
    for t in ("T1", "T2", "T5"):
        jobs += [f"{c} {t}@k2 new2 {i}-{i} main29 {P[c]}" for i in range(35)]
for g in range(5):
    open(H / "main" / f"jobs_main29_g{g}.txt", "w").write("\n".join(jobs[g::5]) + "\n")
print(len(jobs), "jobs")
