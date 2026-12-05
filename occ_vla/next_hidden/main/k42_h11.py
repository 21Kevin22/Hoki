"""PREREG (42) addendum 11 stage 0 gate: of the 20 stage-0 h11 states (lower/upper 0..9), how many does the scripted expert
place (env done) when started from pi0.5's t_open state (--from-state, offset 0)? Gate: >= 14/20. States never opened by
pi0.5 within 400 steps count as not placed and are reported. Refuses to run with any run missing."""
import json, pathlib, sys
R = pathlib.Path(__file__).resolve().parents[1] / "results" / "k42" / "h11"
rows, missing = [], []
for lab in ("lower", "upper"):
    for k in range(10):
        ho = R / "H" / "gt" / lab / f"state{k}_ho.json"
        if not ho.exists():
            missing.append(str(ho)); continue
        h = json.load(open(ho)); opened = 0 in h.get("saved_offsets", [])
        fs = R / "FS" / "off0" / lab / f"state{k}.json"
        if opened and not fs.exists():
            missing.append(str(fs)); continue
        s = json.load(open(fs))["summary"] if opened else {}
        rows.append(dict(label=lab, state=k, replay_ok=h.get("replay_ok"), opened_t=h.get("opened_t"), saved=h.get("saved_offsets"),
                         env_done=bool(s.get("env_done")), success=bool(s.get("success")), steps=s.get("steps"),
                         door_deg_at_start=s.get("phases", {}).get("door_deg_at_start")))
if missing:
    sys.exit("missing runs:\n" + "\n".join(missing))
n_done = sum(r["env_done"] for r in rows)
rep = dict(n=len(rows), env_done=n_done, not_opened=sum(r["opened_t"] is None for r in rows),
           by_label={l: sum(r["env_done"] for r in rows if r["label"] == l) for l in ("lower", "upper")},
           gate_pass=n_done >= 14, rows=rows)
json.dump(rep, open(R / "stage0_gate.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "rows"}))
for r in rows:
    print(r)
