"""PREREG (24) pre-run check (a), not counted: without guide_offsets the new server gives the (20) output (same rng)."""
import numpy as np, jax, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guided_server as G, guided_server_v20 as G20
from openpi.policies import policy_config as _pc
from openpi.training import config as _config
pol = _pc.create_trained_policy(_config.get_config("pi05_libero"), "gs://openpi-assets/checkpoints/pi05_libero")
new, old = G.GuidedPolicy(pol), G20.GuidedPolicy(pol)
rs = np.random.RandomState(0)
obs = {"observation/image": rs.randint(0, 255, (224, 224, 3), dtype=np.uint8),
       "observation/wrist_image": rs.randint(0, 255, (224, 224, 3), dtype=np.uint8),
       "observation/state": np.array([-0.1, 0.0, 1.1, 3.1, 0.0, 0.0, 0.04, -0.04], np.float32),
       "prompt": "put the yellow and white mug in the microwave and close it"}
pts = (np.array([-0.08, 0.0, 1.05], np.float32) + rs.randn(60, 3).astype(np.float32) * 0.01)
g = dict(guide_points=pts, guide_p0=np.array([-0.1, 0.0, 1.1], np.float32), guide_lam=np.asarray(0.1, np.float32))
pol._rng = jax.random.key(0); a_old = old.infer(dict(obs, **g))["actions"]
pol._rng = jax.random.key(0); a_new = new.infer(dict(obs, **g))["actions"]
print("(a) no offsets, lam 0.1: max |new - (20)|", float(np.abs(a_new - a_old).max()))
pol._rng = jax.random.key(0); a_off = new.infer(dict(obs, **g, guide_offsets=(rs.randn(30, 3) * 0.02).astype(np.float32)))["actions"]
print("    with 30 held offsets: max |diff| vs no offsets", float(np.abs(a_off - a_new).max()))
