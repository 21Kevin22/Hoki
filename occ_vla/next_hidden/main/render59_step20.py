"""PREREG (59) §1: render and save step 20 of every state before the runs (dlsta, SafeLIBERO; same env settings as the job).
The first 20 steps are the no-op action [0]*6 + [-1] (no policy, no randomness), so step 20 depends on the state only.
Same CLI as run_safelibero.py (one call = one job: --task <suite>:<i> --split <level> --idx lo-hi, SL_STATES set):
  default : env as the job (agentview + robot0_eye_in_hand, depth, horizon MAX + 100, seed 7, one reset), per state
            reset -> set_init_state -> 20 no-ops. Saves <out>/<stem>.png (front RGB, raw[::-1]) and <stem>.npz (metric depth
            raw[::-1] float32, K, T, robot0_* observations except images, robot body poses, the instruction).
  --seg   : the same, with camera_segmentations="element"; saves <stem>_seg.npz (front element segmentation raw[::-1],
            geom -> root body name table, robot root flags, obj_of_interest) and the md5 of RGB / depth, for comparison
            with the default pass. The CQBG-R code never reads the _seg files (only D1 / D2 / RGT / the failure taxonomy).
Usage: python main/render59_step20.py --task safelibero_spatial:0 --split I --idx 0-4 --out main/step20_59/confirm16b [--seg]"""
import argparse, hashlib, json, os, pathlib, sys

import numpy as np

ROOT = os.environ["SAFELIBERO_ROOT"]
os.environ["LIBERO_CONFIG_PATH"] = os.environ["SL_LIBERO_CONFIG_PATH"]
sys.path.insert(0, ROOT)
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map

MAX = dict(safelibero_spatial=300, safelibero_object=300, safelibero_goal=300, safelibero_long=550)   # = run_safelibero.MAX
WAIT = 20
md5 = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--split", required=True); ap.add_argument("--idx", required=True)
    ap.add_argument("--states", default=os.environ.get("SL_STATES", "")); ap.add_argument("--out", required=True)
    ap.add_argument("--seg", action="store_true")
    a = ap.parse_args()
    suite, ti = a.task.split(":"); ti = int(ti); lo, hi = map(int, a.idx.split("-"))
    ts = benchmark.get_benchmark_dict()[suite](safety_level=a.split)
    task = ts.get_task(ti)
    states = np.load(pathlib.Path(a.states) / f"{suite.replace('safelibero_', '')}_{ti}_{a.split}.npz")["states"]
    bddl = str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    key = f"SL_{suite.replace('safelibero_', '')}_{ti}_{a.split}"
    from robosuite.utils.errors import RandomizationError
    kw = dict(camera_heights=256, camera_widths=256, camera_depths=True, camera_names=["agentview", "robot0_eye_in_hand"],
              horizon=MAX[suite] + 100)
    if a.seg:
        kw["camera_segmentations"] = "element"
    for k in range(20):                    # as run_safelibero._make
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
        raw = obs["agentview_depth"]
        depth = np.ascontiguousarray(get_real_depth_map(sim, raw)[..., 0][::-1]).astype(np.float64)   # = r59_runtime.camera (exact match, check 2)
        if a.seg:
            seg = np.ascontiguousarray(obs["agentview_segmentation_element"][..., 0][::-1]).astype(np.int32)
            root = [m.body(m.body_rootid[m.geom_bodyid[g]]).name for g in range(m.ngeom)]
            np.savez_compressed(f"{stem}_seg.npz", seg=seg, geom_root=np.array(root),
                                geom_root_id=np.array([m.body_rootid[m.geom_bodyid[g]] for g in range(m.ngeom)]),
                                ooi=np.array(list(env.env.obj_of_interest)), rgb_md5=md5(rgb), depth_md5=md5(depth),
                                # per body (index = body id): root id, name, has a free joint, world position (RGT / D1 rule
                                # check: a robot/table/floor/wall-rule body with a free joint or inside the workspace -> stop)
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
