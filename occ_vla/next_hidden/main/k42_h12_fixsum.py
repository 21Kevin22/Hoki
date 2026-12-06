"""(42) add. 12 rev 1 dev bed summary: per run env_done, whether the bar was reached, max door angle in open:*, and where it ended."""
import json, glob, sys, itertools, numpy as np, os
for f in sorted(glob.glob(f"results/k42/h12/fixdev/{sys.argv[1]}/*/state*.json")):
    s = json.load(open(f))["summary"]; ph = s.get("phases", {}); t = f.replace(".json", "_traj.npz")
    dmax = last = None
    if os.path.exists(t):
        z = np.load(t); P = z["phases"]; dd = z["door_deg"]
        o = [i for i, p in enumerate(P) if str(p).startswith("open:")]; dmax = round(float(dd[o].max()), 1) if o else None; last = str(P[-1])
    print(f.split("/")[-2], os.path.basename(f), "done", s.get("env_done"), "pre", ph.get("pre_bar"), "at", ph.get("at_bar"), "door_max", dmax, "end", last, "steps", s.get("steps"))
for f in sorted(glob.glob(f"results/k42/h12/fixdev/{sys.argv[1]}/*/*.crash")): print("CRASH", f)
