"""PREREG (59) pre-run checks (not counted).
  firewall : check 4 (a). (i) static: the AST of cqbgr.py (and roles59_io.py) imports / names nothing forbidden;
             (ii) a fresh interpreter that imports cqbgr only has no libero.libero.envs / robosuite.environments (or any
             libero / robosuite module) in sys.modules, transitively.
  fk       : check 7. Robot-only model vs the env (after mj_kinematics + mj_comPos on a COPY of the env's data), on every
             step of a dummy that moves the arm. The env copy gets the SAME joint values as the robot-only model (the
             robot0_* observation), so the model itself is compared. Found 2026-12-11: robot0_joint_pos lags env qpos by one
             substep and equals the env's stored (rendered) positions; that lag is reported as obs_lag_sphere, and the
             stored-vs-model difference as stale_sphere. Compared: sphere centres (safety layout), robot surface points (§3), mj_jacSite of
             the grip site (7 arm columns) and mj_jac at every sphere centre; all within 1e-6. The lag of the env's own stored
             positions after env.step (one substep) is reported separately.
Usage: python main/check59.py firewall
       python main/check59.py fk --task safelibero_spatial:0 --split I --idx 0     (SafeLIBERO env vars as run_safelibero)
       python main/check59.py fk --libero libero_spatial:0                          (local LIBERO, CPU)
       python main/check59.py md5 --step20 main/step20_59/dev16_rule7 [--runs main/runs]   (check 2)
       python main/check59.py gate --step20 main/step20_59/confirm16b --roles main/roles59/confirm16b   (§5 10 % gate)"""
import ast, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SS = "/home/ubuntu/slocal1/third_party/stowsafe_kit_v5/stowsafe"
FORBIDDEN_MOD = ("libero", "robosuite", "gym", "run_closed_loop", "run_safelibero", "filters", "collisions", "parts",
                 "consequence", "percept58", "percept30", "r59_runtime", "stowsafe.libero_env", "stowsafe.roles",
                 "stowsafe.contacts", "integration")
FORBIDDEN_NAME = ("OffScreenRenderEnv", "sim", "env", "rec", "TaskParts", "obj_of_interest", "CollisionRecorder",
                  "get_state", "set_state_from_flattened", "twin")


def static(path):
    tree = ast.parse(open(path).read())
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += [a.name for a in n.names if a.name.startswith(FORBIDDEN_MOD)]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").startswith(FORBIDDEN_MOD):
                bad.append(n.module)
        elif isinstance(n, ast.Attribute) and n.attr in FORBIDDEN_NAME:
            bad.append(f"attr .{n.attr} line {n.lineno}")
        elif isinstance(n, ast.Name) and n.id in FORBIDDEN_NAME:
            bad.append(f"name {n.id} line {n.lineno}")
        elif isinstance(n, ast.arg) and n.arg in FORBIDDEN_NAME:
            bad.append(f"arg {n.arg} line {n.lineno}")
    return bad


def firewall():
    out = {}
    for f in ("cqbgr.py", "roles59_io.py"):
        out[f] = static(os.path.join(HERE, f))
    code = ("import sys; sys.path[:0] = [%r, %r]; import cqbgr, roles59_io; "
            "print([m for m in sys.modules if m.split('.')[0] in ('libero', 'robosuite', 'gym', 'run_closed_loop', 'filters')])"
            % (SS, HERE))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd="/")
    out["sys_modules"] = r.stdout.strip() or r.stderr.strip()[-500:]
    ok = not out["cqbgr.py"] and not out["roles59_io.py"] and out["sys_modules"] == "[]"
    print(json.dumps(dict(out, ok=ok), indent=1))
    return ok


def fk(a):
    import numpy as np, mujoco
    sys.path[:0] = [SS, HERE]
    if a.libero:
        sys.path.insert(0, "/home/ubuntu/slocal1/third_party/LIBERO")
    else:
        os.environ["LIBERO_CONFIG_PATH"] = os.environ["SL_LIBERO_CONFIG_PATH"]
        sys.path.insert(0, os.environ["SAFELIBERO_ROOT"])
    import torch
    _tl = torch.load; torch.load = lambda *x, **k: _tl(*x, **{**k, "weights_only": False})
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import r59_runtime as R59, cqbgr as CR
    from stowsafe.spheres import RobotSpheres, SAFETY_LAYOUT
    if a.libero:
        suite, ti = a.libero.split(":"); ts = benchmark.get_benchmark_dict()[suite](); st = ts.get_task_init_states(int(ti))[0]
    else:
        import pathlib
        suite, ti = a.task.split(":"); ts = benchmark.get_benchmark_dict()[suite](safety_level=a.split)
        st = np.load(pathlib.Path(os.environ["SL_STATES"]) / f"{suite.replace('safelibero_', '')}_{ti}_{a.split}.npz")["states"][a.idx]
    task = ts.get_task(int(ti))
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64, horizon=10 ** 6)
    env.seed(7); env.reset(); env.reset(); obs = env.set_init_state(st)
    M, D = env.sim.model._model, env.sim.data._data
    m, d = R59.robot_only_model(env)
    ro = CR.RobotOnly(m, d)
    cfg = CR.r_config()
    Se, Sr = RobotSpheres(M, SAFETY_LAYOUT, fit=cfg.safety.sphere_fit), RobotSpheres(m, SAFETY_LAYOUT, fit=cfg.safety.sphere_fit)
    surf_e = {mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, m.body(b).name): P for b, P in ro.surf.items()}
    site_e = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, CR.GRIP_SITE)
    dof_e = np.array([M.jnt_dofadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CR.ARM_JOINTS])
    qa_e = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CR.ARM_JOINTS])
    gq = {int(q): j for j in range(m.njnt) for q in [m.jnt_qposadr[j]]}
    qg_e = np.array([M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, m.joint(gq[int(q)]).name)] for q in ro.grip_qadr])
    D2 = mujoco.MjData(M)
    rng = np.random.default_rng(0)
    worst = dict(sphere=0.0, surface=0.0, jac_site=0.0, jac_sphere=0.0, radii=float(np.abs(Se._radii - Sr._radii).max()),
                 local=float(np.abs(Se._local - Sr._local).max()), stale_sphere=0.0, obs_lag_sphere=0.0)
    for k in range(a.steps):
        obs, *_ = env.step(np.r_[rng.uniform(-1, 1, 6), 1.0 if (k // 15) % 2 else -1.0].tolist())
        ro.sync(R59.robot_obs(obs))
        D2.qpos[:] = D.qpos; D2.qvel[:] = D.qvel
        mujoco.mj_kinematics(M, D2); mujoco.mj_comPos(M, D2)
        cr = Sr.in_world(d).centres
        worst["obs_lag_sphere"] = max(worst["obs_lag_sphere"], float(np.abs(Se.in_world(D2).centres - cr).max()))
        ob = R59.robot_obs(obs)
        D2.qpos[qa_e] = ob["robot0_joint_pos"]; D2.qpos[qg_e] = ob["robot0_gripper_qpos"]
        mujoco.mj_kinematics(M, D2); mujoco.mj_comPos(M, D2)
        ce = Se.in_world(D2).centres
        worst["sphere"] = max(worst["sphere"], float(np.abs(ce - cr).max()))
        worst["stale_sphere"] = max(worst["stale_sphere"], float(np.abs(Se.in_world(D).centres - cr).max()))
        Pe = np.concatenate([P @ D2.xmat[b].reshape(3, 3).T + D2.xpos[b] for b, P in surf_e.items()])
        worst["surface"] = max(worst["surface"], float(np.abs(Pe - ro.surface_world()).max()))
        je, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))
        mujoco.mj_jacSite(M, D2, je, jr, site_e)
        worst["jac_site"] = max(worst["jac_site"], float(np.abs(je[:, dof_e] - ro.site_jac()).max()))
        for j in range(len(ce)):
            be, br = int(Se._body_ids[j]), int(Sr._body_ids[j])
            a1, a2, b1, b2 = np.zeros((3, M.nv)), np.zeros((3, M.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(M, D2, a1, a2, ce[j], be); mujoco.mj_jac(m, d, b1, b2, cr[j], br)
            worst["jac_sphere"] = max(worst["jac_sphere"], float(np.abs(a1[:, dof_e] - b1[:, ro.arm_dof]).max()))
    # stale_sphere: the env's stored (rendered) positions == the robot-only model fed robot0_* obs (追記 2 relies on it)
    ok = all(worst[k] <= 1e-6 for k in ("sphere", "surface", "jac_site", "jac_sphere", "radii", "local", "stale_sphere"))
    print(json.dumps(dict(worst, steps=a.steps, ok=ok), indent=1))
    return ok


def md5check(a):
    """Check 2: per state, the run's step-20 values (R59_CHECK_ONLY=1 runs or any R run: json r59.view_md5 = [rgb, depth,
    robot pose], n_boxes, off) == the pre-saved ones: render59_step20.py's rgb / depth md5 and robot body pose (md5 of
    [body_xpos | body_xquat]), and the box counts / off reason that CQBG-R's setup gives offline on the saved step-20 file +
    the roles record of the run's roles_dir. Also: the default render == the --seg render (rgb / depth md5)."""
    import glob, numpy as np
    sys.path[:0] = [SS, HERE]
    import r59_runtime as R59
    bad, n, nr, skipped = [], 0, 0, {}
    for p in sorted(glob.glob(os.path.join(a.step20, "SL_*_ep[0-9][0-9].npz"))):
        stem = os.path.basename(p)[:-4]
        A = np.load(p); n += 1
        want = [str(A["rgb_md5"]), str(A["depth_md5"]), R59.robot_pose_md5(A["body_xpos"], A["body_xquat"])]
        sp = os.path.join(a.step20, stem + "_seg.npz")
        if not os.path.exists(sp):
            bad.append((stem, "no _seg"))
        else:
            B = np.load(sp)
            if [str(B["rgb_md5"]), str(B["depth_md5"])] != want[:2]:
                bad.append((stem, "seg render differs"))
        if not a.runs:
            continue
        for jf in glob.glob(os.path.join(a.runs, "*", stem + ".json")):
            j = json.load(open(jf)); r = j.get("r59") or {}
            if r.get("view_md5") is None:
                continue
            nr += 1; tag = os.path.basename(os.path.dirname(jf))
            if list(r["view_md5"]) != want:
                bad.append((stem, tag, "view md5 differs", [x == y for x, y in zip(r["view_md5"], want)]))
            rec = R59.load_record(os.path.join(os.path.dirname(HERE), j["params"]["roles_dir"], stem + ".npz"))
            mode = {"CQBGR": "R", "CQBGRA": "RA", "CQBGRGT": "RGT"}.get(j["cond"])
            if mode is None:                   # CQBGRMIX (cqbgr_mix.py) is not rebuilt here: counted, not compared
                skipped[j["cond"]] = skipped.get(j["cond"], 0) + 1; continue
            # PREREG (80): rebuild with the run's own params, so FX ("fix" boxes) and VX are rebuilt the same way
            off = R59.offline_cqbgr(A, rec, mode, dict(dict(rho=0.7, delta_m=0.0, spheres="hand", lam=0.1), **j["params"]))[0]
            if (off.off, off.log["n_boxes"]) != (r.get("off"), r.get("n_boxes")):
                bad.append((stem, tag, "boxes / off differ", (r.get("off"), r.get("n_boxes")), (off.off, off.log["n_boxes"])))
    ok = not bad and n > 0 and (nr > 0 or not a.runs)
    print(json.dumps(dict(n_states=n, n_run_views=nr, bad=bad, ok=ok, skipped_conds=skipped), indent=1, default=str))
    return ok


def gate(a):
    """§5 gate: the undetermined rate ((a) roles, (b) target box, (c) IoU) over all states of --step20 with the records of
    --roles, from CQBG-R's own setup run offline on the saved step-20 files. > 10 % -> the main study is not run. A missing
    record is a pipeline error (listed, fails the gate) and never counted as undetermined."""
    import glob
    from collections import Counter
    sys.path[:0] = [SS, HERE]
    import r59_runtime as R59
    offs, missing = Counter(), []
    stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.step20, "SL_*_ep[0-9][0-9].npz")))
    for st in stems:
        rec = R59.load_record(os.path.join(a.roles, st + ".npz"))
        if rec["status"] == "missing":
            missing.append(st); continue
        offs[str(R59.offline_cqbgr(os.path.join(a.step20, st + ".npz"), rec, "R")[0].off)] += 1
    n = len(stems); und = sum(v for k, v in offs.items() if k != "None")
    rate = und / n if n else None
    ok = n > 0 and not missing and rate <= 0.10
    print(json.dumps(dict(n_states=n, undetermined=und, rate=rate, by_reason=dict(offs), missing=missing[:20],
                          n_missing=len(missing), stop=not ok, ok=ok), indent=1))
    return ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("firewall", "fk", "md5", "gate")); ap.add_argument("--roles", default=""); ap.add_argument("--step20", default=""); ap.add_argument("--runs", default=""); ap.add_argument("--task", default=""); ap.add_argument("--split", default="I")
    ap.add_argument("--idx", type=int, default=0); ap.add_argument("--libero", default=""); ap.add_argument("--steps", type=int, default=100)
    a = ap.parse_args()
    sys.exit(0 if {"firewall": firewall, "fk": fk, "md5": md5check, "gate": gate}[a.what](*([] if a.what == "firewall" else [a])) else 1)
