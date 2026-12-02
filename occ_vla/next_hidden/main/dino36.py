"""PREREG (36): frozen DINOv2-B/14 CLS features of the (19)/(27) decision frames (main/data27, 128 px agent / wrist), CPU only.
Writes main/data36/<task>_<i>.npz with cls_agent, cls_wrist (n, 768) and t. Run with .venv_oft, OMP_NUM_THREADS=8."""
import glob, os
import numpy as np, torch
from transformers import AutoImageProcessor, AutoModel
torch.set_num_threads(8)
OUT = "main/data36"; os.makedirs(OUT, exist_ok=True)
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base").eval()


@torch.no_grad()
def cls(frames):
    out = []
    for i in range(0, len(frames), 32):
        x = proc(images=list(frames[i:i + 32]), return_tensors="pt")
        out.append(model(**x).last_hidden_state[:, 0].numpy())
    return np.concatenate(out)


for f in sorted(glob.glob("main/data27/T*_*.npz")):
    name = os.path.basename(f)[:-4]; dst = f"{OUT}/{name}.npz"
    if os.path.exists(dst):
        continue
    z = np.load(f)
    np.savez_compressed(dst, t=z["t"], cls_agent=cls(z["agent"]), cls_wrist=cls(z["wrist"]))
    print(name, len(z["t"]), flush=True)
