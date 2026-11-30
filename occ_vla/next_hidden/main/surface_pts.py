"""PREREG (30c): true SURFACE points of a body's collision geoms, in the body frame.
stowsafe.spheres.body_surface_points samples mesh faces but, for primitive geoms (box / capsule / cylinder / sphere),
falls back to 200 points drawn through the VOLUME + 8 corners and ignores `spacing`. (30b) used it to remove the known
objects from the depth points, so most of their real surface stayed as 'obstacles'. Here every geom type is sampled on
its surface at roughly `spacing` (grid on box faces, rings on cylinders / capsules, a Fibonacci sphere on spheres)."""
import numpy as np
import mujoco
from stowsafe.spheres import _sample_triangles, _quat_to_mat, _is_collision_geom

G = mujoco.mjtGeom


def _box(s, h):
    out = []
    for ax in range(3):
        u, v = [k for k in range(3) if k != ax]
        nu, nv = max(2, int(np.ceil(2 * s[u] / h)) + 1), max(2, int(np.ceil(2 * s[v] / h)) + 1)
        U, V = np.meshgrid(np.linspace(-s[u], s[u], nu), np.linspace(-s[v], s[v], nv), indexing="ij")
        for sign in (-1, 1):
            P = np.zeros((U.size, 3)); P[:, u] = U.ravel(); P[:, v] = V.ravel(); P[:, ax] = sign * s[ax]
            out.append(P)
    return np.concatenate(out)


def _sphere(r, h, c=(0, 0, 0), zsign=0):
    n = max(8, int(np.ceil(4 * np.pi * r * r / h ** 2)))
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n; rr = np.sqrt(1 - z * z); th = np.pi * (1 + 5 ** 0.5) * i
    P = np.c_[rr * np.cos(th), rr * np.sin(th), z] * r
    if zsign:
        P = P[np.sign(P[:, 2]) == zsign]
    return P + np.asarray(c)


def _tube(r, hz, h):
    na = max(8, int(np.ceil(2 * np.pi * r / h))); nz = max(2, int(np.ceil(2 * hz / h)) + 1)
    A, Z = np.meshgrid(np.linspace(0, 2 * np.pi, na, endpoint=False), np.linspace(-hz, hz, nz), indexing="ij")
    return np.c_[r * np.cos(A.ravel()), r * np.sin(A.ravel()), Z.ravel()]


def _disk(r, z, h):
    out = [np.array([[0.0, 0.0, z]])]
    for rr in np.arange(h, r + 1e-9, h):
        na = max(6, int(np.ceil(2 * np.pi * rr / h)))
        a = np.linspace(0, 2 * np.pi, na, endpoint=False)
        out.append(np.c_[rr * np.cos(a), rr * np.sin(a), np.full(na, z)])
    return np.concatenate(out)


def geom_surface_local(m, g, h):
    t, s = m.geom_type[g], m.geom_size[g]
    if t == G.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        F = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        return _sample_triangles(V, F, h, np.random.default_rng(0))
    if t == G.mjGEOM_BOX:
        return _box(s, h)
    if t == G.mjGEOM_SPHERE:
        return _sphere(s[0], h)
    if t == G.mjGEOM_CYLINDER:
        return np.r_[_tube(s[0], s[1], h), _disk(s[0], s[1], h), _disk(s[0], -s[1], h)]
    if t == G.mjGEOM_CAPSULE:
        return np.r_[_tube(s[0], s[1], h), _sphere(s[0], h, (0, 0, s[1]), 1), _sphere(s[0], h, (0, 0, -s[1]), -1)]
    if t == G.mjGEOM_ELLIPSOID:
        return _sphere(1.0, h / max(s)) * s
    return np.zeros((0, 3))


def surface_points(m, body_id, spacing=0.01, include_visual=False):
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body_id or (not include_visual and not _is_collision_geom(m, g)):
            continue
        L = geom_surface_local(m, g, spacing)
        if len(L):
            pts.append(L @ _quat_to_mat(m.geom_quat[g]).T + m.geom_pos[g])
    return np.concatenate(pts) if pts else np.zeros((0, 3))
