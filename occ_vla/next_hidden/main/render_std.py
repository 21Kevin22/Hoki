"""Requirement 2 (plain LIBERO): render and save the step after the openpi wait (NUM_STEPS_WAIT, default 10) of every state,
before the runs -- the input of the (73) detector / roles for CQBG-R. Same output format as render59_step20.py (PREREG (59)
§1), with plain LIBERO instead of the SafeLIBERO fork and the openpi wait (10) instead of SafeLIBERO's 20.
The wait steps are the no-op [0]*6 + [-1] (no policy, no randomness), so the saved step depends on the state only.
  default : env as run_libero_std.py (agentview + robot0_eye_in_hand, depth, horizon MAX + 100, seed 7, one reset).
            Saves <out>/<stem>.png (front RGB, raw[::-1]) and <stem>.npz (metric depth raw[::-1], K, T, robot0_* obs,
            robot body poses, the instruction).
  --seg   : the same with camera_segmentations="element"; saves <stem>_seg.npz (description / checks only).
Stem = SL_STD_<suite without libero_>_<task>_ep<NN> (the SL_ prefix is what roles71.py globs).
Usage: python main/render_std.py --task libero_goal:3 --idx 0-2 (--states main/std_states/trial | --official) --out <dir> [--seg]"""
import argparse, hashlib, json, os, pathlib, sys

import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map
from robosuite.utils.errors import RandomizationError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import MAX_STEPS                       # openpi main.py: spatial 220, object 280, goal 300, 10 520

WAIT = int(os.environ.get("NUM_STEPS_WAIT", 10))
md5 = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def key_of(suite, ti):
    return f"SL_STD_{suite.replace('libero_', '')}_{ti}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--idx", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--states", help="dir of NEW states from make_std_states.py")
    g.add_argument("--official", action="store_true", help="the benchmark's init states (preregistered run only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seg", action="store_true")
    a = ap.parse_args()
    suite, ti = a.task.split(":"); ti = int(ti); lo, hi = map(int, a.idx.split("-"))
    task = benchmark.get_benchmark_dict()[suite]().get_task(ti)
    if a.official:
        states = benchmark.get_benchmark_dict()[suite]().get_task_init_states(ti)
    else:
        states = np.load(pathlib.Path(a.states) / f"{suite}_{ti}.npz")["states"]
    bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    key = key_of(suite, ti)
    kw = dict(camera_heights=256, camera_widths=256, camera_depths=True, camera_names=["agentview", "robot0_eye_in_hand"],
              horizon=MAX_STEPS[suite] + 100)
    if a.seg:
        kw["camera_segmentations"] = "element"
    for k in range(20):
        try:
            env = OffScreenRenderEnv(bddl_file_name=bddl, **kw); break
        except RandomizationError:
            print(f"RandomizationError at env construction, retry {k + 1}", file=sys.stderr, flush=True)
    else:
        raise RuntimeError("env construction failed 20 times")
    env.seed(7); env.reset()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m = env.sim.model._model
    for i in range(lo, hi + 1):
        env.reset(); obs = env.set_init_state(states[i])
        for _ in range(WAIT):
            obs, *_ = env.step([0.0] * 6 + [-1.0])
        sim, d = env.sim, env.sim.data._data
        stem = out / f"{key}_ep{i:02d}"
        rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
        depth = np.ascontiguousarray(get_real_depth_map(sim, obs["agentview_depth"])[..., 0][::-1]).astype(np.float64)
        if a.seg:
            seg = np.ascontiguousarray(obs["agentview_segmentation_element"][..., 0][::-1]).astype(np.int32)
            root = [m.body(m.body_rootid[m.geom_bodyid[g]]).name for g in range(m.ngeom)]
            np.savez_compressed(f"{stem}_seg.npz", seg=seg, geom_root=np.array(root),
                                geom_root_id=np.array([m.body_rootid[m.geom_bodyid[g]] for g in range(m.ngeom)]),
                                ooi=np.array(list(env.env.obj_of_interest)), rgb_md5=md5(rgb), depth_md5=md5(depth),
                                body_name=np.array([m.body(b).name for b in range(m.nbody)]),
                                body_root=np.array(m.body_rootid), body_xpos=d.xpos.copy(),
                                body_free=np.array([any(m.jnt_type[j] == 0 for j in range(m.njnt) if m.jnt_bodyid[j] == b)
                                                    for b in range(m.nbody)]))
        else:
            Image.fromarray(rgb).save(f"{stem}.png")
            rb = [b for b in range(m.nbody) if m.body(b).name.startswith(("robot0_", "gripper0_", "mount0_"))]
            robs = {k: np.asarray(v) for k, v in obs.items() if k.startswith("robot0_") and not k.endswith(("_image", "_depth"))}
            np.savez_compressed(f"{stem}.npz", depth=depth, K=get_camera_intrinsic_matrix(sim, "agentview", 256, 256),
                                T=get_camera_extrinsic_matrix(sim, "agentview"), instruction=np.array(task.language),
                                body_names=np.array([m.body(b).name for b in rb]), body_xpos=d.xpos[rb].copy(),
                                body_xquat=d.xquat[rb].copy(), rgb_md5=md5(rgb), depth_md5=md5(depth),
                                **{f"obs_{k}": v for k, v in robs.items()})
        print(json.dumps(dict(stem=stem.name, seg=a.seg, rgb_md5=md5(rgb), depth_md5=md5(depth))), flush=True)
    env.close()


if __name__ == "__main__":
    main()
