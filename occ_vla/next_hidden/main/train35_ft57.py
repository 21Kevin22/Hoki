# (57) add. 2: frozen copy of main/train35.py (md5 14b6b65f, with the --seed option) used by train57e2e.py; dlsta has an older train35.py without seed.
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
from openpi.training import optimizer as _optimizer

CKPT = os.path.expanduser("~/.cache/openpi/openpi-assets/checkpoints/pi05_libero")


def build(exp_name, steps, batch, save_interval, fsdp=1, repo="occvla/libero_microwave35", warmup=None, peak=5e-5, end=5e-6, seed=42):
    base = _config.get_config("pi05_libero")
    lora = dict(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    model = dataclasses.replace(base.model, **lora)
    data = dataclasses.replace(base.data, repo_id=repo,
                               assets=_config.AssetsConfig(assets_dir=f"{CKPT}/assets", asset_id="physical-intelligence/libero"))
    extra = {}
    if warmup is not None:   # PREREG (35) audit fix: short run -> warmup then cosine decay within the run (pi05_libero warms up for 10k steps)
        extra["lr_schedule"] = _optimizer.CosineDecaySchedule(warmup_steps=warmup, peak_lr=peak, decay_steps=steps, decay_lr=end)
    return dataclasses.replace(
        base, **extra, name="pi05_libero_microwave35_lora", exp_name=exp_name, model=model, data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{CKPT}/params"),
        freeze_filter=pi0_config.Pi0Config(pi05=True, **lora).get_freeze_filter(), ema_decay=None,
        seed=seed, batch_size=batch, num_train_steps=steps, fsdp_devices=fsdp, save_interval=save_interval, keep_period=save_interval,
        wandb_enabled=False, checkpoint_base_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints35"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--save-interval", type=int, default=5000)
    ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--fsdp", type=int, default=1)
    ap.add_argument("--repo", default="occvla/libero_microwave35")
    ap.add_argument("--warmup", type=int, default=None); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="PREREG (41): training seed (openpi default 42 = (35))")
    a = ap.parse_args()
    cfg = dataclasses.replace(build(a.exp_name, a.steps, a.batch, a.save_interval, a.fsdp, a.repo, a.warmup, seed=a.seed),
                              overwrite=a.overwrite and not a.resume, resume=a.resume)
    import train as _train
    if a.resume:   # PREREG (35): resuming on a different GPU count -> put the restored arrays on the NEW sharding
        import jax
        _cap = {}
        _orig_init, _orig_restore = _train.init_train_state, _train._checkpoints.restore_state

        def _init(*args, **kw):
            st, sh = _orig_init(*args, **kw); _cap["sh"] = sh; return st, sh

        def _restore(mgr, state, dl, step=None):
            return jax.device_put(_orig_restore(mgr, state, dl, step), _cap["sh"])
        _train.init_train_state = _init
        _train._checkpoints.restore_state = _restore
    _train.main(cfg)
