"""PREREG (29) scene builder (CPU, before any policy run): 'near' variants of our own T1/T2/T5 @k2 new2_stable states 0-34.
For each state: settle 10 dummy steps, take the bystander body (free joint) whose surface is closest to the target's surface,
slide it horizontally toward the target until the surface gap is GAP (1.5 cm), keep z. Then screen as screen_stable.py:
reset, set the new state, 10 settle steps, then 100 still steps; keep it if no bystander moves > 1 mm AND the gap after
settling is 0.5-3 cm. Keeps the first 35 kept states in source order (T*_k2_near_stable.npz). Source states are tried in order
0-34 of new2_stable; if fewer than 35 pass, the shortfall is reported (no other states are added)."""
import json, os, sys, pathlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero.libero.envs import OffScreenRenderEnv
from parts import TaskParts
from collisions import CollisionRecorder
from stowsafe.spheres import body_surface_points
HERE = pathlib.Path(__file__).resolve().parents[1]
DUMMY = [0.0] * 6 + [-1.0]; GAP = 0.015

def surf(m, d, bodies):
    P = [body_surface_points(m, b, include_visual=False, spacing=0.005) @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in bodies]
    P = [p for p in P if len(p)]
    return np.concatenate(P) if P else np.zeros((0, 3))

def gap(A, B):
    if not len(A) or not len(B): return np.inf
    return float(np.min(np.linalg.norm(A[:, None] - B[None], axis=-1)))

def run(base):
    states = np.load(HERE / "main" / "init_states_diag" / f"{base}_k2_new2_stable.npz")["diag"]
    env = OffScreenRenderEnv(bddl_file_name=str(HERE / "main" / "bddl_clutter" / f"{base}_k2.bddl"), camera_heights=8, camera_widths=8, horizon=10 ** 7)
    env.seed(7); out, log = [], []
    for i, st in list(enumerate(states))[:int(os.environ.get("NMAX", 99))]:
        env.reset(); env.set_init_state(st)
        for _ in range(10): env.step(DUMMY)
        m, d = env.sim.model._model, env.sim.data._data
        rec = CollisionRecorder(TaskParts(base, m, d), m, d)
        tgt = [b for b in range(m.nbody) if rec.obj_root(b) in rec.p.target_roots and not rec.is_robot[b]]
        T = surf(m, d, tgt)
        cands = []
        for b in rec.bystanders:
            sub = [c for c in range(m.nbody) if m.body_rootid[c] == m.body_rootid[b]]
            cands.append((gap(T, surf(m, d, sub)), b, sub))
        g0, b, sub = min(cands, key=lambda x: x[0])
        j = next(j for j in range(m.njnt) if m.jnt_type[j] == 0 and m.jnt_bodyid[j] == b); a = m.jnt_qposadr[j]
        q0 = d.qpos[a:a + 3].copy(); tc = T.mean(0)
        u = tc[:2] - q0[:2]; u = u / (np.linalg.norm(u) + 1e-9)
        lo, hi = 0.0, max(0.0, g0)                     # slide distance s along u
        for _ in range(30):
            s = (lo + hi) / 2; d.qpos[a:a + 2] = q0[:2] + s * u; env.sim.forward()
            gs = gap(T, surf(m, d, sub)); lo, hi = (s, hi) if gs > GAP else (lo, s)
        d.qpos[a:a + 2] = q0[:2] + lo * u; d.qvel[:] = 0; env.sim.forward()
        new = env.sim.get_state().flatten().copy()
        # screen
        env.reset(); env.set_init_state(new)
        for _ in range(10): env.step(DUMMY)
        m, d = env.sim.model._model, env.sim.data._data
        rec = CollisionRecorder(TaskParts(base, m, d), m, d)
        g1 = gap(surf(m, d, tgt), surf(m, d, sub))
        p0 = {c: d.xpos[c].copy() for c in rec.bystanders}; worst = 0.0
        for _ in range(100):
            env.step(DUMMY); worst = max([worst] + [float(np.abs(d.xpos[c] - p0[c]).sum()) for c in rec.bystanders])
        ok = worst <= 0.001 and 0.005 <= g1 <= 0.03
        log.append(dict(idx=i, moved=m.body(b).name, gap0_cm=round(100 * g0, 2), slide_cm=round(100 * lo, 2), gap_after_cm=round(100 * g1, 2),
                        max_disp_m=round(worst, 4), kept=ok)); print(base, log[-1], flush=True)
        if ok: out.append(new)
    np.savez_compressed(HERE / "main" / "init_states_diag" / f"{base}_k2_near_stable.npz", diag=np.array(out))
    json.dump(dict(gap_m=GAP, n_kept=len(out), log=log), open(HERE / "main" / "init_states_diag" / f"{base}_k2_near_stable.json", "w"), indent=1)
    print(base, "kept", len(out), "/", len(states))

run(sys.argv[1])
