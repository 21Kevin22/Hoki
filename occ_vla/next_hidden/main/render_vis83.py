"""PREREG (83) stage 0 item 1: the visible / hidden pairs for calibrating the plan head's question "Is there a <target> visible?".
Per state (own states only, never the official init states): reset -> set_init_state -> the wait no-ops ([0]*6 + [-1]; plain
LIBERO 10 as render_std.py, SafeLIBERO 20 as render59_step20.py), then
  pos : front + wrist as pi0.5 gets them (raw[::-1, ::-1], openpi resize_with_pad to 224, uint8; = run_abl70 / task78 ep.view()),
        from a forced re-render of the same sim state (the step obs differs by a few pixels; the count is recorded)
  neg : the same sim state re-rendered with every geom of the target object(s) at alpha 0 (as vis45_frames.hide_reveal_ids /
        the (78) arm removal: geom_rgba[ids, 3] = 0, sim.forward(), _get_observations(force_update=True), alpha restored).
Target = the first argument of every (On a b) / (In a b) goal atom of the bddl that is an :objects entry (ground truth, used
only to MAKE the calibration data; the plan head at run time never reads it). States whose goal has another predicate
(Open, TurnOn, ...), whose first argument is a fixture, or where another :objects entry of the same kind as a target stays in
the scene (e.g. the other black bowls of libero_spatial: no true negative) get pos only (no neg), counted in the output.
--hide obstacle (PREREG (83) suppl. 1 gate 2): hide every :objects entry with "obstacle" in its name that is in the
workspace after the wait (|x|, |y| < 0.5, z > 0; the (81) gate truth) instead; files <stem>_negobs_*. No obstacle there -> pos only.
restored = pixels that differ between pos and a forced re-render after the alpha is put back (should be 0).
Visibility check (no labels assumed): pixels that change between pos and neg, front and wrist; a pos with 0 changed pixels in
both views is NOT visible and is flagged (excluded from the positives by cal83_vis.py, counted).
Outputs <out>/<stem>_{pos,neg}_{front,wrist}.png and one json line per state on stdout:
  stem, family, instruction, target objects, target name for the question (rule below), has_neg, changed pixels front / wrist.
Question name rule (fixed before any Qwen call): the target object's bddl name without the trailing _<n> index, underscores to
spaces, a leading "akita " dropped (e.g. akita_black_bowl_1 -> "black bowl", chocolate_pudding_1 -> "chocolate pudding");
two or more different targets are joined with " and ".
Usage (dlsta, stowsafe_env; SafeLIBERO also needs SAFELIBERO_ROOT, SL_LIBERO_CONFIG_PATH):
  python main/render_vis83.py --family std --task libero_goal:3 --idx 0-4 --states <std states dir> --out <dir>
  python main/render_vis83.py --family sl  --task safelibero_goal:0 --split I --idx 0-2 --states <sl states dir> --out <dir>"""
import argparse, hashlib, json, os, pathlib, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--family", choices=["std", "sl"], required=True)
ap.add_argument("--task", required=True); ap.add_argument("--split", default="")
ap.add_argument("--idx", required=True); ap.add_argument("--states", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--hide", choices=["target", "obstacle"], default="target")   # obstacle: PREREG (83) suppl. 1 gate 2
ap.add_argument("--det-out", default="")   # PREREG (84): also save the detector input (front 256, raw[::-1], same forced render)
ap.add_argument("--ep-offset", type=int, default=0)   # suppl. 2: the added states are ep05, ep06 (state i -> stem ep{i + offset})
a = ap.parse_args()
if a.family == "sl":                                     # same import order as render59_step20.py
    ROOT = os.environ["SAFELIBERO_ROOT"]
    os.environ["LIBERO_CONFIG_PATH"] = os.environ["SL_LIBERO_CONFIG_PATH"]
    sys.path.insert(0, ROOT)
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *x, **k: _tl(*x, **{**k, "weights_only": False})
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from robosuite.utils.errors import RandomizationError
from openpi_client import image_tools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt59 import parse

md5 = lambda x: hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()
view = lambda o, k: image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(o[k][::-1, ::-1]), 224, 224))
KEYS = (("front", "agentview_image"), ("wrist", "robot0_eye_in_hand_image"))


def qname(objs):
    out = []
    for o in objs:
        n = re.sub(r"_\d+$", "", o).replace("_", " ")
        n = re.sub(r"^akita ", "", n)
        if n not in out:
            out.append(n)
    return " and ".join(out)


def det_save(o, s, instr):
    d = pathlib.Path(a.det_out); d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(o["agentview_image"][::-1])).save(d / f"{s}.png")
    np.savez_compressed(d / f"{s}.npz", instruction=np.array(instr))


def main():
    suite, ti = a.task.split(":"); ti = int(ti); lo, hi = map(int, a.idx.split("-"))
    if a.family == "sl":
        task = benchmark.get_benchmark_dict()[suite](safety_level=a.split).get_task(ti)
        states = np.load(pathlib.Path(a.states) / f"{suite.replace('safelibero_', '')}_{ti}_{a.split}.npz")["states"]
        key, wait = f"SL_{suite.replace('safelibero_', '')}_{ti}_{a.split}", 20
        horizon = dict(safelibero_spatial=300, safelibero_object=300, safelibero_goal=300, safelibero_long=550)[suite] + 100
    else:
        from tasks import MAX_STEPS
        task = benchmark.get_benchmark_dict()[suite]().get_task(ti)
        states = np.load(pathlib.Path(a.states) / f"{suite}_{ti}.npz")["states"]
        key, wait, horizon = f"SL_STD_{suite.replace('libero_', '')}_{ti}", int(os.environ.get("NUM_STEPS_WAIT", 10)), MAX_STEPS[suite] + 100
    bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    P = parse(open(bddl).read())
    atoms = P["goal"]
    tg = [x[1] for x in atoms if x[0].lower() in ("on", "in") and len(x) >= 3 and x[1] in P["objects"]]
    if a.hide == "obstacle":                               # suppl. 1 §2.1: the (81) gate truth, chosen after the wait (below)
        tg = [o for o in P["objects"] if "obstacle" in o]
    has_neg = bool(tg) and (a.hide == "obstacle" or len(tg) == len(atoms))   # target: every goal atom moves an object
    kind = lambda o: qname([o])
    same_kind = sorted(o for o in P["objects"] if o not in tg and kind(o) in {kind(t) for t in tg})
    if same_kind and a.hide == "target":                    # another object of the same kind stays visible -> no true negative
        has_neg = False
    kw = dict(camera_heights=256, camera_widths=256, camera_names=["agentview", "robot0_eye_in_hand"], horizon=horizon)
    for k in range(20):
        try:
            env = OffScreenRenderEnv(bddl_file_name=bddl, **kw); break
        except RandomizationError:
            print(f"RandomizationError at env construction, retry {k + 1}", file=sys.stderr, flush=True)
    else:
        raise RuntimeError("env construction failed 20 times")
    env.seed(7); env.reset()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sim = env.sim; m = sim.model._model
    roots = [m.body(m.body_rootid[m.geom_bodyid[g]]).name for g in range(m.ngeom)]
    gids = [g for g in range(m.ngeom) if any(r == t or r == f"{t}_main" for t in tg for r in (roots[g],))]
    if has_neg and not gids and a.hide == "target":
        raise RuntimeError(f"no geoms for targets {tg}")
    for i in range(lo, hi + 1):
        env.reset(); obs = env.set_init_state(states[i])
        for _ in range(wait):
            obs, *_ = env.step([0.0] * 6 + [-1.0])
        stem = f"{key}_ep{i + a.ep_offset:02d}"
        sim = env.sim; m = sim.model._model                 # fresh: reset() may rebuild the MjSim (hard reset)
        if a.hide == "obstacle":                           # in the workspace now (|x|, |y| < 0.5, z > 0), as the (81) gate
            dd = sim.data._data
            ws = [t for t in tg if any(m.body(b_).name in (t, f"{t}_main") and abs(dd.xpos[b_][0]) < 0.5 and abs(dd.xpos[b_][1]) < 0.5
                                       and dd.xpos[b_][2] > 0 for b_ in range(m.nbody))]
            gids = [g for g in range(m.ngeom) if any(r == t or r == f"{t}_main" for t in ws for r in (roots[g],))]
            has_neg = bool(gids)
        o1 = env.env._get_observations(force_update=True)     # pos and neg from the same forced render (the step obs differs
        pos = {n: view(o1, k) for n, k in KEYS}               # from it by a few pixels; counted as step_vs_forced)
        rec = dict(stem=stem, family=a.family, hide=a.hide, instruction=task.language, targets=tg, name=qname(tg), has_neg=has_neg, same_kind=same_kind,
                   n_geoms=len(gids), hidden=(ws if a.hide == "obstacle" else tg), step_vs_forced={n: int((np.abs(view(obs, k).astype(int) - pos[n].astype(int)).sum(-1) > 0).sum())
                                                       for n, k in KEYS})
        for n in pos:
            Image.fromarray(pos[n]).save(out / f"{stem}_pos_{n}.png")
        if a.det_out:                                      # (84): <det-out>/<stem>_pos.png + .npz (instruction), roles71.py input
            det_save(o1, f"{stem}_pos", task.language)
        NEG = "neg" if a.hide == "target" else "negobs"
        if has_neg:
            alpha = m.geom_rgba[gids, 3].copy()
            m.geom_rgba[gids, 3] = 0.0; sim.forward()
            o2 = env.env._get_observations(force_update=True)
            neg = {n: view(o2, k) for n, k in KEYS}
            m.geom_rgba[gids, 3] = alpha; sim.forward()
            o3 = env.env._get_observations(force_update=True)     # restore check: must equal pos again
            back = {n: int((np.abs(view(o3, k).astype(int) - pos[n].astype(int)).sum(-1) > 0).sum()) for n, k in KEYS}
            for n in neg:
                Image.fromarray(neg[n]).save(out / f"{stem}_{NEG}_{n}.png")
            if a.det_out:
                det_save(o2, f"{stem}_{NEG}", task.language)
            rec.update({f"changed_{n}": int((np.abs(pos[n].astype(int) - neg[n].astype(int)).sum(-1) > 0).sum()) for n in pos},
                       restored=back)
        print(json.dumps(rec), flush=True)
    env.close()


if __name__ == "__main__":
    main()
