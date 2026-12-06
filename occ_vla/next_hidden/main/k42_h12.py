"""PREREG (42) addendum 12 stage 0 gate: scripted expert --from-state-closed from main42's saved closed-door states (h12 0..9 per label).
Counts env_done from each json's summary (not .done files). Gate: >= 14/20 -> stage 1, else stop and consult."""
import json, os, numpy as np
R = "results/k42"; n = 0; rows = []
for lab in ["lower", "upper"]:
    for k in range(10):
        p = f"{R}/h12/S0/{lab}/state{k}.json"
        if not os.path.exists(p):
            rows.append((lab, k, "MISSING", None, None)); continue
        s = json.load(open(p))["summary"]; cs = f"{R}/h12_e2e/main42/{lab}/state{k}_cstates.npz"
        t = int(np.load(cs)["t"][s["phases"]["from_idx"]]) if os.path.exists(cs) and "phases" in s else None
        n += bool(s["env_done"]); rows.append((lab, k, bool(s["env_done"]), t, s.get("steps")))
for r in rows: print(*r)
miss = sum(r[2] == "MISSING" for r in rows)
print(f"env_done {n}/20  missing {miss}  gate(>=14) {'PASS' if n >= 14 else 'FAIL'}" + ("  (incomplete)" if miss else ""))
