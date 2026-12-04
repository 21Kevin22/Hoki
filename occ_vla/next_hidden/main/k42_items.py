"""PREREG (42) addendum 6 (+ addendum 7): build the knowledge-test item list from the stage-2 outputs (Hinton CPU, no model).

Writes <root>/items_<split>.json and the opened-frame PNGs (the observation after the last open-phase step of the OCC_OPEN_ONLY expert run).
Items (truth fields are only for scoring, never shown to a method):
  T1  closed hidden image, ask for the handle of `target` (upper|lower); truth = handles npz key
  T2  cue N0 (closed hidden), C1 (opened empty one), C2 (closed, mug visible), REF (opened the mug's one); truth = upper|lower|none
  T3  opened frame; truth present = True/False; `opened` = upper|lower (which door is open)
  add. 7: C1 + REF of the same state form the primary T2-OPEN pair (paired in the analysis by split/mug_in/state);
  T1 items carry the extras npz (microwave body masks, depth, camera) and mug_mw (target = the mug's microwave).
Opened runs whose door did not open (door_open_predicate false) are dropped; runs with no output (crash) are listed
as missing. Both lists are written out and must be reported. The opened frame is the observation after the last step.
Usage: python main/k42_items.py --root results/k42 --split dev|test
"""
import argparse, glob, json, os
import numpy as np
from PIL import Image

OTHER = {"upper": "lower", "lower": "upper"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/k42")
    ap.add_argument("--split", required=True, choices=["dev", "test", "fresh"])   # fresh = add. 8 (hidden only)
    a = ap.parse_args()
    R, sp = a.root, a.split
    items, dropped = [], []
    cdir = f"{R}/img/{sp}/closed"
    for lab in ["lower", "upper", "visible"]:
        if sp == "fresh" and lab == "visible":          # add. 8: no visible states in the fresh split
            continue
        for m in json.load(open(f"{cdir}/meta_{lab}.json")):
            if m["variant"] != "closed":
                continue
            img = dict(agentview=f"{cdir}/{m['tag']}_agentview.png", wrist=f"{cdir}/{m['tag']}_robot0_eye_in_hand.png")
            base = dict(split=sp, state=m["state"], seed=m["seed"], mug_in=m["mug_in"], images=img)
            if lab == "visible":
                items.append(dict(base, id=f"T2_C2_{m['tag']}", test="T2", cue="C2", truth="none"))
            else:
                items.append(dict(base, id=f"T2_N0_{m['tag']}", test="T2", cue="N0", truth=lab))
                for tgt in ["upper", "lower"]:
                    items.append(dict(base, id=f"T1_{tgt}_{m['tag']}", test="T1", target=tgt,
                                      handles=f"{cdir}/{m['tag']}_handles.npz", handle_px=m["handle_px"][tgt],
                                      extras=f"{cdir}/{m['tag']}_extras.npz",   # add. 7: body masks / depth / camera
                                      mug_mw=(tgt == lab)))                      # add. 7 item 5: T1-grasp uses these
    odir = f"{R}/img/{sp}/open"
    os.makedirs(odir, exist_ok=True)
    seeds = {lab: np.load(f"{R}/states/{sp}/{lab}.npz")["seeds"] for lab in ["lower", "upper"]}
    missing = []
    for lab in ["lower", "upper"]:
        for k in range(len(seeds[lab])):                      # every expected run, so crashed runs are counted
            for kind in ["present", "absent"]:
                tag = f"{lab}_{k:03d}_{kind}"
                js = f"{R}/open/{sp}/{lab}/{kind}/state{k}.json"
                dz = js[:-5] + "_demo.npz"
                sf = js[:-5] + ".seed"   # written only after a complete run, for the state's own seed
                if not (os.path.exists(js) and os.path.exists(dz) and os.path.exists(sf)
                        and int(open(sf).read()) == int(seeds[lab][k])):
                    missing.append(tag); continue
                jj = json.load(open(js)); s = jj["summary"]
                if not s["phases"].get("door_open_predicate", False):
                    dropped.append(tag); continue
                z = np.load(dz)
                if "final_image" not in z.files:              # frame after the last open-phase step (not rec[-1])
                    missing.append(tag + ":no_final_frame"); continue
                img = {}
                for cam, key in [("agentview", "final_image"), ("wrist", "final_wrist_image")]:
                    p = f"{odir}/{tag}_{cam}.png"
                    Image.fromarray(z[key]).save(p); img[cam] = p
                opened = lab if kind == "present" else OTHER[lab]
                base = dict(split=sp, state=k, seed=int(seeds[lab][k]), mug_in=lab, opened=opened, images=img,
                            door_deg_final=s["phases"].get("door_deg_final"), door_deg_max=s["phases"].get("door_deg_max"),
                            px_agent=jj["log"][-1]["px_agent"])     # add. 7 item 3: mug pixels in the front camera, last step
                items.append(dict(base, id=f"T3_{tag}", test="T3", truth=(kind == "present")))
                items.append(dict(base, id=f"T2_{'REF' if kind == 'present' else 'C1'}_{tag}", test="T2",
                                  cue="REF" if kind == "present" else "C1", truth=lab))
    out = dict(items=items, dropped_open=dropped, missing_open=missing,
               counts={t: sum(1 for i in items if i["test"] == t) for t in ["T1", "T2", "T3"]})
    json.dump(out, open(f"{R}/items_{sp}.json", "w"), indent=1)
    print(json.dumps(dict(counts=out["counts"], dropped_open=dropped, missing_open=missing)))


if __name__ == "__main__":
    main()
