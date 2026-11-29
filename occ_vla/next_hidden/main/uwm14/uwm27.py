"""PREREG (27): UWM (libero_90.pt, frozen, eval) latents at the (19) decision points (main/data27, from main/capture27.py).
Per decision: lat_p = forward-dynamics sample (10 diffusion steps, one sample, seed 1 scheme as (15)) of the agentview latent
for the next 16 actions, lat_c = latent of the current agentview frame. float16, 4x28x28. Writes main/data27/uwm/<file>.npz.
Usage: CUDA_VISIBLE_DEVICES=<g> .venv_uwm/bin/python main/uwm14/uwm27.py"""
import glob, os, sys
import numpy as np
import torch
UWM = "/home/ubuntu/slocal1/third_party/unified-world-model"
sys.path.insert(0, UWM)
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
HERE = "/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden"
DATA = os.path.join(HERE, "main", "data27"); OUT = os.path.join(DATA, "uwm"); os.makedirs(OUT, exist_ok=True)
with initialize_config_dir(config_dir=os.path.join(UWM, "configs"), version_base=None):
    cfg = compose(config_name="train_uwm_robomimic", overrides=["dataset=libero_90"])
model = instantiate(cfg.model)
ck = torch.load(os.path.join(UWM, "checkpoints", "libero_90.pt"), map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"]); model = model.cuda().eval(); model.num_inference_steps = 10
enc = model.obs_encoder; V = sorted(enc.rgb_keys).index("agentview_rgb")
BS = 4
for f in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
    out = os.path.join(OUT, os.path.basename(f))
    if os.path.exists(out):
        continue
    z = np.load(f); n = len(z["t"]); P, C = [], []
    for s in range(0, n, BS):
        sl = slice(s, min(n, s + BS))
        obs = {"agentview_rgb": torch.from_numpy(np.stack([z["agent_prev"][sl], z["agent"][sl]], 1)).cuda(),
               "eye_in_hand_rgb": torch.from_numpy(np.stack([z["wrist_prev"][sl], z["wrist"][sl]], 1)).cuda()}
        act = torch.from_numpy(z["actions"][sl].astype(np.float32)).cuda()
        with torch.no_grad():
            torch.manual_seed(1 * 100000 + s)
            P.append(model.sample_forward_dynamics(obs, act)[:, V, :, 0].half().cpu().numpy())
            C.append(enc.apply_vae(enc.apply_transform(obs))[:, V, :, 1].half().cpu().numpy())
    np.savez_compressed(out, t=z["t"], lat_p=np.concatenate(P), lat_c=np.concatenate(C))
    print("done", os.path.basename(f), n, flush=True)
