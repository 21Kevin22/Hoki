"""Port check for cbf_depth.py (PREREG draft LIBERO-Occ x pi0.5, work item 2): the port must give the same obstacle cloud
and the same corrected action as the chapter-5 source on the same depth image and the same action.
Reference = verbatim copies (only renamed / closures turned into arguments) of adam's
scripts/run_libero_occluded_oracle_headroom.py (md5 9e09b0cce65de6187724181aa628be84):
  find_segmentation_ids_for_bodies + get_agentview_frames (l.520-544), geom_ids_for_body_substring (l.510),
  cbf_task_body_seg_ids (l.226), target-id block (l.5080-5092), _depth_obstacle_points + _agentview_depth_obstacle_points
  with gt_segmentation, DEPTH_ROW_FLIP_FIX, CBF_EXCLUDE_FIX (l.1399-1521), execution-time CBF block (l.3886-3915).
Scene: stock LIBERO-10 BDDL files (no LIBERO-Occ on this server), placements from env.reset() (no official init files,
PREREG_main §1), rendered at the source's 224 px with stride 6, and at the pi0.5 setting 256 px / stride 7. CPU only.
Asserts non-empty clouds and that the correction branch fires both on synthetic near points and on real clouds.
Usage: source third_party/stowsafe_env.sh && python main/test_cbf_depth_port.py"""
import os, sys
import numpy as np
import torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import get_camera_transform_matrix, get_real_depth_map
import cbf_depth as P

AGENTVIEW_SEG_KEY = "agentview_segmentation_instance"


# ----------------------------------------------------------------------------- verbatim reference
def ref_get_agentview_frames(env, resize_size):
    obs = env.env._get_observations(force_update=True)
    color = obs["agentview_image"][::-1, ::-1].copy()
    seg = obs[AGENTVIEW_SEG_KEY][::-1, ::-1, 0].copy()
    return color, seg


def ref_find_segmentation_ids_for_bodies(env, sim, geom_ids):
    _, seg_before = ref_get_agentview_frames(env, None)
    counts_before = {int(v): int((seg_before == v).sum()) for v in np.unique(seg_before)}
    orig_alpha = sim.model.geom_rgba[geom_ids, 3].copy()
    sim.model.geom_rgba[geom_ids, 3] = 0.0
    sim.forward()
    _, seg_after = ref_get_agentview_frames(env, None)
    sim.model.geom_rgba[geom_ids, 3] = orig_alpha
    sim.forward()
    counts_after = {int(v): int((seg_after == v).sum()) for v in np.unique(seg_after)}
    ids = [v for v, c in counts_before.items() if v != 0 and counts_after.get(v, 0) < 0.1 * c]
    return ids


def ref_geom_ids_for_body_substring(sim, substrings):
    ids = []
    for i in range(sim.model.ngeom):
        body_id = sim.model.geom_bodyid[i]
        body_name = (sim.model.body_id2name(body_id) or "").lower()
        if any(s in body_name for s in substrings):
            ids.append(i)
    return ids


def ref_cbf_task_body_seg_ids(env, target_names):
    inst = list(env.env.model.instances_to_ids.keys())
    prob = getattr(env.env, "parsed_problem", {}) or {}
    names = set(target_names)
    for st in prob.get("goal_state", []):
        names.update(a for a in st[1:] if isinstance(a, str))
    for st in prob.get("initial_state", []):
        if len(st) == 3 and st[0] in ("on", "in") and st[1] in target_names:
            names.add(st[2])
    out = {}
    for n in names:
        owners = [i for i in inst if n == i or n.startswith(i + "_")]
        if owners:
            o = max(owners, key=len); out[o] = inst.index(o) + 1
    return out


def ref_target_seg_ids(env, sim, target_names):
    target_body_substrings = [n.lower() for n in target_names]
    target_geom_ids = ref_geom_ids_for_body_substring(sim, target_body_substrings)
    target_seg_ids = ref_find_segmentation_ids_for_bodies(env, sim, target_geom_ids) if target_geom_ids else []
    _tb = ref_cbf_task_body_seg_ids(env, target_names)
    target_seg_ids = sorted(set(target_seg_ids) | set(_tb.values()))
    _inst = list(env.env.model.instances_to_ids.keys())
    _by_name = [_inst.index(n) + 1 for n in target_names if n in _inst]
    target_seg_ids = sorted(set(target_seg_ids) | set(_by_name))
    return target_seg_ids


def ref_depth_obstacle_points(obs_dict, sim, depth_cam2world, robot_seg_ids_for_depth, target_seg_ids, _cbf_table_z,
                              stride=6, max_range_m=1.2):
    CBF_TABLE_CLEARANCE_M = 0.02
    # _agentview_depth_obstacle_points (gt_segmentation, no DR, no attention target, not occluder-only)
    depth_key = "agentview_depth"
    depth_raw = np.asarray(obs_dict[depth_key])
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    depth_m = get_real_depth_map(sim, np.clip(depth_raw, 0.0, 1.0))
    seg = np.asarray(obs_dict.get(AGENTVIEW_SEG_KEY, np.zeros_like(depth_raw, dtype=int))).squeeze()
    depth_m, seg = depth_m[::-1], seg[::-1]
    h, w = depth_m.shape[:2]
    rows = np.arange(0, h, stride)
    cols = np.arange(0, w, stride)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    seg_sub = seg[rr, cc]
    depth_sub = depth_m[rr, cc]
    target_excl_full = np.isin(seg, target_seg_ids) if target_seg_ids else np.zeros_like(seg, dtype=bool)
    target_excl = target_excl_full[rr, cc]
    exclude_robot = np.isin(seg_sub, list(robot_seg_ids_for_depth))
    keep = (~exclude_robot) & (~target_excl) & (depth_sub > 1e-4) & (depth_sub < max_range_m)
    if not np.any(keep):
        pts_ = np.zeros((0, 3))
    else:
        z = depth_sub[keep].astype(float)
        col = cc[keep].astype(float)
        row = rr[keep].astype(float)
        cam_pts = np.stack([col * z, row * z, z, np.ones_like(z)], axis=-1)
        pts_ = (depth_cam2world @ cam_pts.T).T[:, :3]
    # _depth_obstacle_points ("agentview"), CBF_EXCLUDE_FIX
    if len(pts_):
        if _cbf_table_z[0] is None:
            _h, _e = np.histogram(pts_[:, 2], bins=np.arange(pts_[:, 2].min(), pts_[:, 2].max() + 0.01, 0.005))
            _cbf_table_z[0] = float(_e[int(np.argmax(_h))] + 0.0025)
        pts_ = pts_[pts_[:, 2] > _cbf_table_z[0] + CBF_TABLE_CLEARANCE_M]
    return pts_


def ref_exec_cbf(action, obs, _pts, PROACTIVE_SAFETY_MARGIN_M=0.04, proactive_cbf_gain=2.0):
    _m = PROACTIVE_SAFETY_MARGIN_M
    if len(_pts):
        _a = np.asarray(action, dtype=float).copy()
        _cand = np.asarray(obs["robot0_eef_pos"], dtype=float) + _a[:3] * 0.05
        _d = np.linalg.norm(_pts - _cand[None, :], axis=1) - 0.01
        _i = int(np.argmin(_d))
        if _d[_i] < _m:
            _v = _cand - _pts[_i]
            _nv = float(np.linalg.norm(_v))
            _n = _v / _nv if _nv > 1e-6 else np.array([0.0, 0.0, 1.0])
            _vmin = proactive_cbf_gain * (_m - float(_d[_i]))
            _vn = float(np.dot(_a[:3], _n))
            if _vn < _vmin:
                _a[:3] = _a[:3] + (_vmin - _vn) * _n
                action = _a
    return np.asarray(action, dtype=float)


# ----------------------------------------------------------------------------- checks
def check_scene(task_idx, n_steps=40, seed=0, res=224, stride=6):
    t = benchmark.get_benchmark_dict()["libero_10"]().get_task(task_idx)
    bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=res, camera_widths=res,
                             camera_segmentations="instance", camera_depths=True)
    env.seed(seed); obs = env.reset()
    for _ in range(10):
        obs, *_ = env.step([0.0] * 6 + [-1.0])
    sim = env.sim
    names = list(env.env.obj_of_interest)
    # ids
    robot_ref = set(ref_find_segmentation_ids_for_bodies(env, sim, ref_geom_ids_for_body_substring(
        sim, ["robot", "panda", "gripper", "mount"])))
    tgt_ref = set(ref_target_seg_ids(env, sim, names))
    f = P.DepthCBF(env, obs, names, stride=stride)
    assert f.robot_ids == robot_ref, (f.robot_ids, robot_ref)
    assert f.exclude == robot_ref | tgt_ref, (f.exclude, robot_ref | tgt_ref)
    cam2world = np.linalg.inv(get_camera_transform_matrix(sim, "agentview", res, res))
    tz = [None]
    rng = np.random.RandomState(seed + task_idx)
    n_corr = n_near = n_real = 0
    max_cloud_diff = max_act_diff = 0.0
    for k in range(n_steps):
        pr = ref_depth_obstacle_points(obs, sim, cam2world, robot_ref, sorted(tgt_ref), tz, stride=stride)
        pp = P.cloud(obs["agentview_depth"], obs[AGENTVIEW_SEG_KEY], sim, f.cam2world, f.exclude, stride, f.table_z)
        assert len(pr) > 0, (k, "empty cloud: the comparison would be vacuous")
        assert pr.shape == pp.shape, (k, pr.shape, pp.shape)
        if len(pr):
            max_cloud_diff = max(max_cloud_diff, float(np.abs(pr - pp).max()))
        # actions: random, plus ones aimed straight at the nearest obstacle point so the CBF branch is exercised
        eef = np.asarray(obs["robot0_eef_pos"], float)
        cands = [np.concatenate([rng.uniform(-1, 1, 6), [rng.choice([-1.0, 1.0])]]) for _ in range(20)]
        if len(pr):
            j = int(np.argmin(np.linalg.norm(pr - eef, axis=1)))
            dvec = (pr[j] - eef) / max(np.linalg.norm(pr[j] - eef), 1e-6)
            for s_ in (0.3, 0.6, 1.0):
                cands.append(np.concatenate([dvec * s_, [0, 0, 0, -1.0]]))
            for _ in range(10):                          # synthetic near-points around the eef (dense CBF branch)
                q = np.vstack([pr, eef + rng.normal(0, 0.03, 3)])
                a_ = cands[rng.randint(len(cands))]
                ar = ref_exec_cbf(a_, obs, q); ap, c, _ = P.correct(a_, eef, q)
                max_act_diff = max(max_act_diff, float(np.abs(ar - ap).max())); n_corr += int(c); n_near += 1
        for a_ in cands:
            ar = ref_exec_cbf(a_, obs, pr)
            ap, info = f.act(obs, a_)
            max_act_diff = max(max_act_diff, float(np.abs(ar - ap).max())); n_real += int(info["corrected"])
        # walk the eef toward the nearest REAL obstacle point (raw, uncorrected), so real-cloud corrections occur too
        obs, *_ = env.step(cands[21].tolist())
    assert tz[0] == f.table_z[0], (tz, f.table_z)
    assert max_cloud_diff == 0.0 and max_act_diff == 0.0, (max_cloud_diff, max_act_diff)
    assert n_corr > 0 and n_real > 0, ("CBF branch not exercised", n_corr, n_real)
    env.close()
    return dict(res=res, stride=stride, task=task_idx, targets=names, robot_ids=sorted(robot_ref), excluded=sorted(f.exclude),
                table_z=round(f.table_z[0], 4), corrected_synthetic=n_corr,
                near_checks=n_near, corrected_real_cloud=n_real)


if __name__ == "__main__":
    for ti in (0, 2, 3, 8, 9):
        print(check_scene(ti), flush=True)                        # the source's own setting (224 px, stride 6)
    for ti in (0, 3, 9):
        print(check_scene(ti, res=256, stride=7), flush=True)     # the pi0.5 setting used by run_liberoocc (256 px, stride 7)
    print("PASS: cbf_depth port == chapter-5 source (cloud and corrected action identical, bitwise)")
