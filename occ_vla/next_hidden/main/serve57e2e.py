"""PREREG (57) add. 2 (FT57): copy of serve35.py for the FT57 checkpoints. Changes: build from train35_ft57, --ckpt required,
the norm-stats check reads the served checkpoint (serve35.py read the fixed main35 path), cheese prompt in the dummy check.
--- serve35.py docstring ---
PREREG (35) stage 4: serve the fine-tuned pi0.5 (main35 LoRA, final checkpoint 7699) over openpi's websocket protocol,
exactly like third_party/openpi/scripts/serve_policy.py does for the stock pi05_libero (same Policy class, same server).
The TrainConfig is the one used for training (train35.build, LoRA variants, pi05_libero data transforms); norm stats are
loaded by openpi's create_trained_policy from <ckpt>/assets/physical-intelligence/libero (checked and printed at start).
Usage (dlsta, openpi venv, from third_party/openpi):
  CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python <this> --port 8002
  add --check to only load the policy, run one dummy observation and exit."""
import argparse, json, logging, os, pathlib, socket, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from train35_ft57 import build, CKPT

NH = pathlib.Path(__file__).resolve().parents[1]
PROMPT = "put the cream cheese on the plate"


def check_norm_stats(cfg, ckpt):
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    a = json.load(open(ckpt / "assets" / dc.asset_id / "norm_stats.json"))
    b = json.load(open(pathlib.Path(CKPT) / "assets" / dc.asset_id / "norm_stats.json"))
    same = a == b
    logging.info("asset_id=%s ckpt norm_stats=%s identical_to_released_pi05_libero=%s", dc.asset_id,
                 ckpt / "assets" / dc.asset_id / "norm_stats.json", same)
    return dc.asset_id, same


def dummy_obs(rng):
    return {"observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": np.array([-0.2, 0.0, 1.17, 3.14, 0.0, 0.0, 0.04, -0.04], np.float32),
            "prompt": PROMPT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ckpt", required=True, help="FT57 checkpoint dir, e.g. checkpoints57e2e/pi05_libero_cheese57e2e_lora/ft57/1500")
    a = ap.parse_args()
    ckpt = pathlib.Path(a.ckpt)
    cfg = build("serve", 4500, 32, 1500, 1, "occvla/cheese57e2e_mix", warmup=450)
    asset_id, same = check_norm_stats(cfg, ckpt)
    policy = _policy_config.create_trained_policy(cfg, str(ckpt))
    out = policy.infer(dummy_obs(np.random.default_rng(0)))
    act = np.asarray(out["actions"])
    logging.info("dummy infer: actions shape %s, finite %s, |a|max %.3f, first %s", act.shape, bool(np.isfinite(act).all()),
                 float(np.abs(act).max()), np.round(act[0], 3).tolist())
    print(json.dumps(dict(ckpt=str(ckpt), asset_id=asset_id, norm_stats_identical_to_pi05_libero=same,
                          actions_shape=list(act.shape), finite=bool(np.isfinite(act).all()),
                          first_action=np.round(act[0], 4).tolist())), flush=True)
    if a.check:
        return
    logging.info("Creating server (host: %s)", socket.gethostname())
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=a.port,
                                                  metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
