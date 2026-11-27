"""PREREG (21) CQBG-L: online version of the (19) features + the saved (19) predictor. Feature code mirrors main/feat19.py
exactly (same map, exclusions, robot-only twin rollout with every bystander removed, same 16 features)."""
import numpy as np, torch
from scipy.spatial import cKDTree
from consequence import sync_internal
from stowsafe.spheres import body_surface_points

EXCL, H = 0.02, 8


def _world(d, bodies, P):
    L = [P[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b in bodies if b in P]
    return np.concatenate(L) if L else np.zeros((0, 3))


def _strip(C, pts):
    if not len(C) or not len(pts):
        return C
    dist, _ = cKDTree(pts).query(C, distance_upper_bound=EXCL)
    return C[~np.isfinite(dist)]


class LPred:
    def __init__(self, env, twin, rec, model_path):
        m = env.sim.model._model
        self.env, self.twin, self.rec, self.m = env, twin, rec, m
        self.byst_adr = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0 and m.jnt_bodyid[j] in set(rec.bystanders)]
        self.robot_b = [b for b in range(m.nbody) if rec.is_robot[b]]
        self.tgt_b = [b for b in range(m.nbody) if rec.obj_root(b) in rec.p.target_roots]
        self.keep_b = [b for b in range(1, m.nbody) if not rec.is_robot[b] and b not in rec.bystanders and not rec.is_table[b]
                       and (rec.obj_root(b) in rec.p.target_roots | rec.p.dest_roots or rec.root_name[b].startswith(rec.p.container_root))]
        P = {b: body_surface_points(m, b, include_visual=False, spacing=0.01) for b in set(self.robot_b + self.tgt_b + self.keep_b)}
        self.P = {b: p for b, p in P.items() if len(p)}
        self.eef = next((b for b in self.robot_b if m.body(b).name.endswith("eef")), self.robot_b[-1])
        ck = torch.load(model_path, weights_only=False)
        self.net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        self.net.load_state_dict(ck["state"]); self.net.eval()
        self.mu, self.sd, self.th, self.keys = ck["mu"], ck["sd"], ck["th"], ck["keys"]

    def __call__(self, shadow, obs, seq):
        """seq: the unguided chunk's first H actions. Returns (prob, features, avoid points <= 512 within 6 cm of the sweep)."""
        env, twin, d = self.env, self.twin, self.env.sim.data._data
        td = twin.sim.data._data
        mp = shadow.guard.perception.map
        occ = mp.occupied & ~mp.table_surface()
        C0 = mp.grid.centres[occ.reshape(-1)]
        robot_now = _world(d, self.robot_b, self.P)
        C_all = _strip(C0, _world(d, self.keep_b, self.P))
        C_ex = _strip(C_all, robot_now)
        grip = float(np.sum(np.abs(obs["robot0_gripper_qpos"])))
        e0 = d.xpos[self.eef].copy()
        s = env.sim.get_state().flatten().copy()
        for n, adr in enumerate(self.byst_adr):
            s[1 + adr:1 + adr + 3] = (5.0 + n, 5.0, 0.5)
        twin.env.timestep = 0; twin.env.done = False
        twin.sim.set_state_from_flattened(s); twin.sim.forward(); sync_internal(env, twin)
        steps, path, prev = [], 0.0, e0
        for j in range(H):
            twin.step(np.clip(np.asarray(seq[j], float), -1, 1).tolist())
            steps.append(_world(td, self.robot_b + self.tgt_b, self.P))
            path += float(np.linalg.norm(td.xpos[self.eef] - prev)); prev = td.xpos[self.eef].copy()
        S = np.concatenate(steps); tS = cKDTree(S)
        dex = tS.query(C_ex)[0] if len(C_ex) else np.array([np.inf])
        dall = tS.query(C_all)[0] if len(C_all) else np.array([np.inf])
        first = 9
        if len(C_ex):
            tC = cKDTree(C_ex)
            for j, Sj in enumerate(steps):
                if tC.query(Sj, distance_upper_bound=0.02)[0].min() <= 0.02:
                    first = j + 1; break
        dnow = float(cKDTree(C_all).query(robot_now)[0].min()) if len(C_all) else np.inf
        cap = lambda x: float(min(x, 1.0))
        act = np.asarray(seq, float)
        f = dict(min_ex=cap(dex.min()), min_all=cap(dall.min()),
                 **{f"n{r}": int((dex <= r / 100 + 1e-9).sum()) for r in (1, 2, 3, 4, 6)},
                 first2=first, now_dist=cap(dnow), n_vox=int(len(C_all)), path=path, eef_z=float(e0[2]), grip=grip,
                 act_mag=float(np.linalg.norm(act[:, :3], axis=1).mean()), grip_cmd=float(act[0, 6]),
                 held=float(grip > 0.002 and act[0, 6] > 0))
        x = (np.array([f[k] for k in self.keys], np.float32) - self.mu) / self.sd
        with torch.no_grad():
            prob = float(torch.sigmoid(self.net(torch.tensor(x[None]))).item())
        avoid = np.zeros((0, 3), np.float32)
        if len(C_ex):
            near = dex <= 0.06
            if near.any():
                o = np.argsort(dex[near])[:512]
                avoid = C_ex[near][o].astype(np.float32)
        return prob, f, avoid
