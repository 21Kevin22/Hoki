"""PREREG (83) suppl. 1 §2.3, adam (next_hidden_p47, sim venv via main/sim76_adam.sh): items for cal83_vis.py "add".
  g78   : gate 3. Scene G78 with the pudding in a CLOSED drawer, the post-wait frame (G.reset = reset -> set_init_state -> R.WAIT
          dummy steps, as task78), front + wrist as pi0.5 gets them (run_abl70 ep.view: raw[::-1, ::-1], resize_with_pad 224).
          States: b78_cal idx 30-59 and b78_dev idx 10-19 (the drawer states, 40). label 0 (not visible), name "chocolate pudding"
          (render_vis83 name rule on chocolate_pudding_1). Own states only.
  cal78 : the single-threshold check. The (78) calibration run main/runs/task78_cal/CHECK/b78_cal (both drawers opened by frozen
          pi0.5, tau = 2): 30 states x 2 drawers, the saved post-open front / wrist pngs, label = the drawer is the hidden one,
          p78 = that run's own p(yes) (the (77) vis question), tau78 = 0.40733340004593027 ((78) gate 2).
  python main/g78_items83.py <out dir> [<det dir>]   -> <out>/g78/*.png, <out>/cal78/*.png (copies), <out>/items_g78_cal78.json
Item paths are relative to <out> (= the image root for cal83_vis.py ask)."""
import json, os, pathlib, shutil, sys
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import probe76 as P
import states78  # noqa: F401  (sets P.BDDL to G78)
import gate78 as G
from openpi_client import image_tools

TAU78 = 0.40733340004593027
view = lambda o, k: image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(o[k][::-1, ::-1]), 224, 224))


G78_INSTR = "take the chocolate pudding out and put it on the plate"   # G78.bddl :language


def main(out, det=None):
    out = pathlib.Path(out); (out / "g78").mkdir(parents=True, exist_ok=True); (out / "cal78").mkdir(exist_ok=True)
    items = []
    env = P.make_env(256); env.seed(7)
    for npz, idx in (("b78_cal", range(30, 60)), ("b78_dev", range(10, 20))):
        Z = np.load(HERE / "main" / "init_states_hidden" / f"{npz}.npz")
        for i in idx:
            place = str(Z["place"][i]); assert place.startswith("dr_"), (npz, i, place)
            obs = G.reset(env, Z["states"][i]); s = f"{npz}_{i}"
            for n, k in (("front", "agentview_image"), ("wrist", "robot0_eye_in_hand_image")):
                Image.fromarray(view(obs, k)).save(out / "g78" / f"{s}_{n}.png")
            if det:                                     # PREREG (84): detector input, front 256 raw[::-1] (stem SL_G78_..., roles71 glob)
                d = pathlib.Path(det); d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1])).save(d / f"SL_G78_{s}_neg.png")
                np.savez_compressed(d / f"SL_G78_{s}_neg.npz", instruction=np.array(G78_INSTR))
            items.append(dict(id=f"vis|g78|{s}", q="vis", set="g78", label=0, split="all", family="g78", stem=s, hidden=place,
                              name="chocolate pudding", instr="", front=f"g78/{s}_front.png", wrist=f"g78/{s}_wrist.png"))
    env.close()
    run = HERE / "main" / "runs" / "task78_cal" / "CHECK" / "b78_cal"
    for i in range(30, 60):
        r = json.load(open(run / f"{i}.json"))
        for q in r["qwen"]:
            s = f"{i}_{q['j']}_{q['c']}"
            for n in ("front", "wrist"):
                shutil.copy2(run / f"{s}_{n}.png", out / "cal78" / f"{s}_{n}.png")
            items.append(dict(id=f"vis|cal78|{s}", q="vis", set="cal78", label=int(q["truth"]), split="all", family="cal78", stem=s,
                              name="chocolate pudding", instr="", p78=q["p_yes"], tau78=TAU78, opened=q["opened"],
                              front=f"cal78/{s}_front.png", wrist=f"cal78/{s}_wrist.png"))
    json.dump(items, open(out / "items_g78_cal78.json", "w"), indent=1)
    print(dict(g78=sum(i["set"] == "g78" for i in items), cal78=sum(i["set"] == "cal78" for i in items)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)   # (84): optional detector-input dir
