"""PREREG (35) stage 3 (dlsta, openpi venv, ONE GPU): LoRA fine-tune of the released pi05_libero on
occvla/libero_microwave35 (LIBERO training data + microwave-retrieval demos), following openpi's own recipe:
the registered `pi05_libero` config with the LoRA variants and freeze filter of openpi's `*_low_mem_finetune` examples
(EMA off), weights from the pi05_libero checkpoint, and the pi05_libero norm stats (so LIBERO inputs are normalised
exactly as for the released model). openpi's files are not edited: the config is derived with dataclasses.replace and
handed to openpi's own scripts/train.py main().
Usage (openpi venv, from third_party/openpi):
  XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 .venv/bin/python <this> --exp-name run1 --steps 30000 --batch 32"""
import argparse, dataclasses, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "third_party", "openpi", "scripts"))
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import weight_loaders

CKPT = os.path.expanduser("~/.cache/openpi/openpi-assets/checkpoints/pi05_libero")


def build(exp_name, steps, batch, save_interval, fsdp=1, repo="occvla/libero_microwave35"):
    base = _config.get_config("pi05_libero")
    lora = dict(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    model = dataclasses.replace(base.model, **lora)
    data = dataclasses.replace(base.data, repo_id=repo,
                               assets=_config.AssetsConfig(assets_dir=f"{CKPT}/assets", asset_id="physical-intelligence/libero"))
    return dataclasses.replace(
        base, name="pi05_libero_microwave35_lora", exp_name=exp_name, model=model, data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{CKPT}/params"),
        freeze_filter=pi0_config.Pi0Config(pi05=True, **lora).get_freeze_filter(), ema_decay=None,
        batch_size=batch, num_train_steps=steps, fsdp_devices=fsdp, save_interval=save_interval, keep_period=save_interval,
        wandb_enabled=False, checkpoint_base_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints35"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--save-interval", type=int, default=5000)
    ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--fsdp", type=int, default=1)
    ap.add_argument("--repo", default="occvla/libero_microwave35")
    a = ap.parse_args()
    cfg = dataclasses.replace(build(a.exp_name, a.steps, a.batch, a.save_interval, a.fsdp, a.repo), overwrite=a.overwrite)
    import train as _train
    _train.main(cfg)
