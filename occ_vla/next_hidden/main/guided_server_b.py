"""PREREG (85) stage 1, UNI-S: the guided server (main/guided_server.py, PREREG (20)/(29)/(34b)) for the TAKE policy (B weights,
(78) recover2/5000, LoRA fine-tune of pi05_libero), so that CQBG-R's guided re-sample also works on the take steps.
Only the policy construction differs: the checkpoint is built as main/serve57e2e.py builds it (train35_ft57.build, same
create_trained_policy). GuidedPolicy (the guided flow-matching sampler, the cost, the margins) is guided_server.py's, unchanged.
The guidance cost un-normalises actions with the released pi05_libero quantiles (guided_server.Q01 / Q99); this server REFUSES to
start unless the checkpoint's norm_stats.json is identical to the released one (checked as serve57e2e.check_norm_stats does).
  CUDA_VISIBLE_DEVICES=<g> XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python <this> --ckpt <dir> --port 8183 [--check]
--check: lam = 0 must reproduce the stock sampler of the same checkpoint (same rng), and guidance with points on the path must
move the predicted eef path away from them; prints both and exits."""
import argparse, json, logging, os, pathlib, socket, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server

import guided_server as GS
import serve57e2e as S57
from train35_ft57 import build


def eef_path(acts, p0):
    a = np.asarray(acts)[:, :3]
    return p0[None] + np.cumsum(a * GS.C_M[None], axis=0)


def check(gp, policy):
    rng = np.random.default_rng(0); obs = S57.dummy_obs(rng)
    r0 = policy._rng
    policy._rng = r0; stock = np.asarray(policy.infer(dict(obs))["actions"])
    policy._rng = r0; g0 = np.asarray(gp.infer(dict(obs, guide_points=np.zeros((0, 3), np.float32), guide_lam=0.0))["actions"])
    d0 = float(np.abs(stock - g0).max())
    p0 = np.zeros(3, np.float32); path = eef_path(stock, p0)
    pts = path[len(path) // 2][None] + np.random.default_rng(1).normal(0, 0.005, (32, 3)).astype(np.float32)
    def mind(acts):
        return float(np.min(np.linalg.norm(eef_path(acts, p0)[:, None] - pts[None], axis=-1)))
    policy._rng = r0; g1 = np.asarray(gp.infer(dict(obs, guide_points=pts, guide_p0=p0, guide_lam=0.1))["actions"])
    out = dict(lam0_max_abs_diff=d0, min_dist_cm_stock=round(100 * mind(stock), 3), min_dist_cm_guided=round(100 * mind(g1), 3))
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8183); ap.add_argument("--check", action="store_true")
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args(); ckpt = pathlib.Path(a.ckpt)
    cfg = build("serve", 4500, 32, 1500, 1, "occvla/cheese57e2e_mix", warmup=450)     # as serve57e2e.py
    asset_id, same = S57.check_norm_stats(cfg, ckpt)
    if not same:
        sys.exit(f"norm_stats of {ckpt} differ from the released pi05_libero: the guidance cost would be wrong, refusing to start")
    policy = _policy_config.create_trained_policy(cfg, str(ckpt))
    gp = GS.GuidedPolicy(policy)
    res = check(gp, policy)
    if a.check:
        return
    logging.info("guided B server (host: %s) ckpt %s; Creating server", socket.gethostname(), ckpt)
    websocket_policy_server.WebsocketPolicyServer(policy=gp, host="0.0.0.0", port=a.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
