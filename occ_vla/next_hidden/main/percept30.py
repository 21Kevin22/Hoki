"""PREREG (30) CQBG-P perception (no privileged object state): depth of the two cameras -> world points (known camera
calibration), table height estimated from the agent camera's points, robot points removed with the robot's own shape at the
current joint pose (forward kinematics), 1 cm voxels, 26-connected clusters >= 20 voxels. Each cluster keeps the agent-camera
pixels it came from, so pi0.5's action->image attention (16 x 16 patches of the 224 image the policy sees) can be summed per
cluster. The policy image is the agent render flipped on both axes, i.e. the OpenCV-orientation depth image flipped left-right."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from stowsafe.libero_env import camera_views, back_project, estimate_table_height
from stowsafe.spheres import body_surface_points

VOX, LO, HI, MINV, ROBOT_PAD, STRIDE = 0.01, np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.6]), 20, 0.02, 2


class Percept:
    def __init__(self, env, rec):
        m = env.sim.model._model
        self.env, self.m = env, m
        self.robot = {b: P for b in range(m.nbody) if rec.is_robot[b]
                      for P in [body_surface_points(m, b, include_visual=False, spacing=0.01)] if len(P)}
        self.table_z = None
        self.hist = []                                     # last 3 attention weight dicts (cluster matching by centroid)

    def _robot_world(self, d):
        return np.concatenate([P @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b, P in self.robot.items()])

    def clusters(self, obs):
        d = self.env.sim.data._data
        views = camera_views(self.env, obs)
        if self.table_z is None:
            self.table_z = estimate_table_height(views[0])
        pts, pix = [], []
        for k, v in enumerate(views):
            H, W = v.depth_m.shape
            r, c = np.meshgrid(np.arange(0, H, STRIDE), np.arange(0, W, STRIDE), indexing="ij")
            r, c = r.ravel(), c.ravel()
            P = back_project(v, r, c)
            ok = np.all(np.isfinite(P), 1) & (P[:, 2] > self.table_z + 0.01) & (np.abs(P[:, 0]) < 0.5) & (np.abs(P[:, 1]) < 0.5)
            pts.append(P[ok])
            if k == 0:   # agent camera: policy-image patch of each point (224/256 scale, left-right flip of OpenCV orientation)
                pr = (r[ok] * 224 // H) // 14; pc = ((W - 1 - c[ok]) * 224 // W) // 14
                pix.append(pr * 16 + pc)
            else:
                pix.append(np.full(ok.sum(), -1))
        P, X = np.concatenate(pts), np.concatenate(pix)
        if len(P):
            dr, _ = cKDTree(self._robot_world(d)).query(P, distance_upper_bound=ROBOT_PAD)
            keep = ~np.isfinite(dr); P, X = P[keep], X[keep]
        idx = np.floor((P - LO) / VOX).astype(int)
        shape = np.ceil((HI - LO) / VOX).astype(int)
        inside = np.all((idx >= 0) & (idx < shape), 1); P, X, idx = P[inside], X[inside], idx[inside]
        grid = np.zeros(shape, bool); grid[tuple(idx.T)] = True
        lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        L = lab[tuple(idx.T)]
        size = np.bincount(lab.ravel(), minlength=n + 1)
        out = []
        for j in range(1, n + 1):
            if size[j] < MINV:
                continue
            sel = L == j
            out.append(dict(points=P[sel], patches=np.unique(X[sel][X[sel] >= 0]), centroid=P[sel].mean(0)))
        return out

    def pick_target(self, cl, attn_lh):
        """attn_lh: (256,) attention of the chosen layer/head. Weight of a cluster = sum over its patches; smoothed over the
        last 3 queries by matching clusters to the previous ones by nearest centroid (< 5 cm)."""
        w = np.array([float(attn_lh[c["patches"]].sum()) if len(c["patches"]) else 0.0 for c in cl])
        tot = w.copy()
        for prev in self.hist:
            for i, c in enumerate(cl):
                if len(prev):
                    dd = [np.linalg.norm(c["centroid"] - pc) for pc, _ in prev]
                    k = int(np.argmin(dd))
                    if dd[k] < 0.05:
                        tot[i] += prev[k][1]
        self.hist = (self.hist + [[(c["centroid"], wi) for c, wi in zip(cl, w)]])[-2:]
        return int(np.argmax(tot)) if len(cl) else None, w
