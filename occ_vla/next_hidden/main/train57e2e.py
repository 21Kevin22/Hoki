"""PREREG (57) add. 2 (FT57): LoRA fine-tune of the released pi05_libero on occvla/cheese57e2e_mix with (35)'s recipe, reused unchanged from
train35.build (pi05_libero config, gemma_2b_lora / gemma_300m_lora, openpi freeze filter, EMA off, pi05_libero norm stats,
warmup then cosine 5e-5 -> 5e-6 within the run). Only the run name and checkpoint directory differ (checkpoints57e2e/).
Usage (dlsta GPU 0, openpi venv, from third_party/openpi):
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform CUDA_VISIBLE_DEVICES=0 HF_LEROBOT_HOME=... \
    .venv/bin/python <this> --exp-name ft57 --steps 4500 --batch 32 --save-interval 1500 --warmup 450 --overwrite"""
import argparse, dataclasses, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train35_ft57 import build

CKDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints57e2e")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True); ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--save-interval", type=int, default=1500)
    ap.add_argument("--warmup", type=int, default=450); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repo", default="occvla/cheese57e2e_mix")
    ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = build(a.exp_name, a.steps, a.batch, a.save_interval, 1, a.repo, a.warmup, seed=a.seed)
    cfg = dataclasses.replace(cfg, name="pi05_libero_cheese57e2e_lora", checkpoint_base_dir=CKDIR,
                              overwrite=a.overwrite and not a.resume, resume=a.resume)
    import train as _train
    _train.main(cfg)
