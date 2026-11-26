"""PREREG (20) pre-run checks (a) and (b), not counted. openpi venv, one GPU."""
import numpy as np, jax, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guided_server as G
from openpi.policies import policy_config as _pc
from openpi.training import config as _config
pol = _pc.create_trained_policy(_config.get_config("pi05_libero"), "gs://openpi-assets/checkpoints/pi05_libero")
gp = G.GuidedPolicy(pol)
rs = np.random.RandomState(0)
obs = {"observation/image": rs.randint(0, 255, (224, 224, 3), dtype=np.uint8),
       "observation/wrist_image": rs.randint(0, 255, (224, 224, 3), dtype=np.uint8),
       "observation/state": np.array([-0.1, 0.0, 1.1, 3.1, 0.0, 0.0, 0.04, -0.04], np.float32),
       "prompt": "put the yellow and white mug in the microwave and close it"}
pol._rng = jax.random.key(0); a_stock = pol.infer(dict(obs))["actions"]
pol._rng = jax.random.key(0); a_g0 = gp.infer(dict(obs, guide_points=np.zeros((5, 3), np.float32), guide_p0=np.zeros(3, np.float32), guide_lam=np.asarray(0.0, np.float32)))["actions"]
print("(a) lam=0 max |diff| vs stock:", float(np.abs(a_stock - a_g0).max()))
p0 = np.array([-0.1, 0.0, 1.1], np.float32)
path = p0 + np.cumsum(a_stock[:, :3] * G.C_M, axis=0)
obst = (path[4] + np.array([0, 0, 0.0], np.float32))[None, :] + np.random.RandomState(1).randn(50, 3).astype(np.float32) * 0.005
def mind(a): return float(np.linalg.norm((p0 + np.cumsum(a[:, :3] * G.C_M, axis=0))[:, None] - obst[None], axis=-1).min())
for lam in (0.0, 0.1, 0.3, 1.0):
    pol._rng = jax.random.key(0)
    a = gp.infer(dict(obs, guide_points=obst, guide_p0=p0, guide_lam=np.asarray(lam, np.float32)))["actions"]
    print(f"(b) lam {lam}: min predicted eef distance to obstacle {mind(a)*100:.2f} cm; max |a - stock| {float(np.abs(a - a_stock).max()):.3f}")
