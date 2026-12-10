"""PREREG (58) 補足 3: list the main16 jobs with any missing episode json (env-construction RandomizationError holes).
Usage (dlsta, in the main copy): python scripts/holes16.py main/jobs_main16.txt > main/jobs_main16_holes.txt"""
import sys, pathlib
n_job = n_miss = 0
for line in open(sys.argv[1]):
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    cond, task, split, idx, tag = line.split()[:5]
    suite, tid = task.split(":"); a, b = map(int, idx.split("-"))
    d = pathlib.Path("main/runs") / f"{cond}_{tag}"
    miss = [k for k in range(a, b + 1) if not (d / f"SL_{suite.replace('safelibero_', '')}_{tid}_{split}_ep{k:02d}.json").exists()]
    if miss:
        n_job += 1; n_miss += len(miss); print(line.rstrip())
print(f"# holes: {n_job} jobs, {n_miss} episodes", file=sys.stderr)
