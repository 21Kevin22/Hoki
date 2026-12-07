"""PREREG (42) add. 12 (stage 2) + add. 12 rev 1 notes 8/10: main44 = LoRA fine-tune continued from main42/7699
(copy of train35.py's recipe; train35.py is unchanged). Same pi05_libero config, LoRA variants, freeze filter, EMA off and
pi05_libero norm stats as main42; weights from the main42/7699 checkpoint (main43 was never trained, note 10);
warmup 100 steps to 2e-5, cosine to 2e-6 over 2,000 steps, batch 32, seed 44, data occvla/microwave44_mix.
Usage (openpi venv, from third_party/openpi, adam GPUs 0,1):
  XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0,1 \
    .venv/bin/python <this> --exp-name main44 --init-params <main42/7699/params> --ckpt-dir <dir> --fsdp 2"""
import argparse, dataclasses, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "third_party", "openpi", "scripts"))
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import weight_loaders
from openpi.training import optimizer as _optimizer

CKPT = os.path.expanduser("~/.cache/openpi/openpi-assets/checkpoints/pi05_libero")


def build(a):
    base = _config.get_config("pi05_libero")
    lora = dict(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    model = dataclasses.replace(base.model, **lora)
    data = dataclasses.replace(base.data, repo_id=a.repo,
                               assets=_config.AssetsConfig(assets_dir=f"{CKPT}/assets", asset_id="physical-intelligence/libero"))
    return dataclasses.replace(
        base, name="pi05_libero_microwave44_lora", exp_name=a.exp_name, model=model, data=data,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=a.warmup, peak_lr=a.peak, decay_steps=a.steps, decay_lr=a.end),
        weight_loader=weight_loaders.CheckpointWeightLoader(a.init_params),
        freeze_filter=pi0_config.Pi0Config(pi05=True, **lora).get_freeze_filter(), ema_decay=None,
        seed=a.seed, batch_size=a.batch, num_train_steps=a.steps, fsdp_devices=a.fsdp, save_interval=a.save_interval,
        keep_period=a.save_interval, wandb_enabled=False, checkpoint_base_dir=a.ckpt_dir,
        overwrite=a.overwrite and not a.resume, resume=a.resume)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True); ap.add_argument("--init-params", required=True); ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--peak", type=float, default=2e-5); ap.add_argument("--end", type=float, default=2e-6)
    ap.add_argument("--seed", type=int, default=44); ap.add_argument("--save-interval", type=int, default=500)
    ap.add_argument("--fsdp", type=int, default=2); ap.add_argument("--repo", default="occvla/microwave44_mix")
    ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    assert os.path.isdir(a.init_params), a.init_params
    import train as _train
    _train.main(build(a))
