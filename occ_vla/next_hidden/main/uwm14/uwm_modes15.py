"""PREREG (15): extra UWM modes on the (14) replay data (frozen libero_90.pt, .venv_uwm).
Per decision point writes (224x224 uint8, agentview, model domain; latents 4x28x28 float16):
  p50   : forward dynamics with 50 diffusion steps (U2)
  ens   : 4 forward samples, seeds 1..4, 10 steps (U3/U4)        shape (n, 4, 224, 224, 3)
  marg  : 'next observation only' mode, no action (U5)
  lat_p, lat_c, lat_f : latents of the 10-step forward sample (seed 1), the current frame and the true future (U6)
Usage: CUDA_VISIBLE_DEVICES=0 .venv_uwm/bin/python uwm_modes15.py"""
import glob, os, sys
import numpy as np
import torch

UWM = "/home/ubuntu/slocal1/third_party/unified-world-model"
sys.path.insert(0, UWM)
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

HERE = "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden"
DATA = os.path.join(HERE, "main", "data14"); OUT = os.path.join(DATA, "uwm15"); os.makedirs(OUT, exist_ok=True)
with initialize_config_dir(config_dir=os.path.join(UWM, "configs"), version_base=None):
    cfg = compose(config_name="train_uwm_robomimic", overrides=["dataset=libero_90"])
model = instantiate(cfg.model)
ck = torch.load(os.path.join(UWM, "checkpoints", "libero_90.pt"), map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"]); model = model.cuda().eval()
enc = model.obs_encoder; V = sorted(enc.rgb_keys).index("agentview_rgb")
BS = 4      # GPU memory: 16 reached 96% of a 24 GB card (stopped (13) via the 95% rule)


def img(lat):
    x = enc.apply_vae(lat, inverse=True)[:, V, :, 0]
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


for f in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
    out = os.path.join(OUT, os.path.basename(f))
    if os.path.exists(out):
        continue
    z = np.load(f); n = len(z["t"])
    R = {k: [] for k in ("p50", "ens", "marg", "lat_p", "lat_c", "lat_f")}
    for s in range(0, n, BS):
        sl = slice(s, min(n, s + BS))
        obs = {"agentview_rgb": torch.from_numpy(np.stack([z["agent_prev"][sl], z["agent"][sl]], 1)).cuda(),
               "eye_in_hand_rgb": torch.from_numpy(np.stack([z["wrist_prev"][sl], z["wrist"][sl]], 1)).cuda()}
        nxt = {"agentview_rgb": torch.from_numpy(np.stack([z["agent_future"][sl], z["agent_future2"][sl]], 1)).cuda(),
               "eye_in_hand_rgb": torch.from_numpy(np.stack([z["wrist"][sl], z["wrist"][sl]], 1)).cuda()}
        act = torch.from_numpy(z["actions"][sl].astype(np.float32)).cuda()
        with torch.no_grad():
            model.num_inference_steps = 50; torch.manual_seed(1000 + s)
            R["p50"].append(img(model.sample_forward_dynamics(obs, act)))
            model.num_inference_steps = 10
            E = []
            for seed in (1, 2, 3, 4):
                torch.manual_seed(seed * 100000 + s)
                lat = model.sample_forward_dynamics(obs, act)
                if seed == 1:
                    R["lat_p"].append(lat[:, V, :, 0].half().cpu().numpy())
                E.append(img(lat))
            R["ens"].append(np.stack(E, 1))
            torch.manual_seed(7 * 100000 + s)
            R["marg"].append(img(model.sample_marginal_next_obs(obs)))
            R["lat_c"].append(enc.apply_vae(enc.apply_transform(obs))[:, V, :, 1].half().cpu().numpy())
            R["lat_f"].append(enc.encode_next_obs(nxt)[:, V, :, 0].half().cpu().numpy())
    np.savez_compressed(out, t=z["t"], **{k: np.concatenate(v) for k, v in R.items()})
    print("done", os.path.basename(f), n, flush=True)
