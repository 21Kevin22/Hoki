"""PREREG (20): pi0.5 (pi05_libero, frozen) policy server with optional guidance inside flow-matching sampling.
Run with the openpi venv:  python main/guided_server.py --port 8000
Requests are the normal LIBERO observation dict. If it also carries
  guide_points (N<=512, 3) world points of the bodies to keep away from, guide_p0 (3,) current eef position,
  guide_lam (scalar)
the actions are sampled with guidance: at every denoising step v_t <- v_t + lam * grad_x0 cost(x0_hat), x0_hat = x_t - t v_t,
cost = sum_k relu(m - dmin_k)^2 [cm], p_k = p0 + cumsum(c * a_k[:3]) (a = un-normalised actions, quantile norm),
dmin_k = smooth min (tau) distance from p_k to the guide points. lam = 0 reproduces the stock sampler exactly.
PREREG (29): optional guide_margin (N,) [cm] per guide point; cost = relu(-smoothmin_j(d_kj - m_j))^2, which equals the
(20) cost when every m_j = 6 cm (the default when guide_margin is absent).
openpi's own files are not modified (sample_actions is copied here and bound to the loaded model)."""
import dataclasses, logging, socket, time, types, json, glob, os
import numpy as np
import jax, jax.numpy as jnp
import einops
import tyro
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import nnx_utils
from openpi.training import config as _config

NPTS, MARGIN_CM, TAU_CM = 512, 6.0, 1.0
C_M = np.array([0.0099, 0.0045, 0.0081], np.float32)        # m per action unit (PREREG (20), from (11) C0 runs)
_ns = glob.glob(os.path.expanduser("~/.cache/openpi/openpi-assets/checkpoints/pi05_libero/assets/*/*/norm_stats.json"))[0]
_a = json.load(open(_ns))["norm_stats"]["actions"]
Q01, Q99 = np.array(_a["q01"][:3], np.float32), np.array(_a["q99"][:3], np.float32)


# PREREG (30): optional attention capture (env OCC_ATTN=1 at server start). gemma's own file is not edited: the softmax it
# calls is wrapped so that, for the action-expert pass (query length = action horizon), the attention from the action tokens
# to the first 256 prefix tokens (base_0_rgb image patches, 16 x 16) is sent to the host, averaged over the action tokens.
# The scan over layers runs in order, so call k of a denoising step is layer k. Numbers are not changed.
ATTN_ON = os.environ.get("OCC_ATTN") == "1"
_ATTN = []
if ATTN_ON:
    import openpi.models.gemma as _gemma
    _real_softmax = jax.nn.softmax

    class _NN:
        def __getattr__(self, k):
            return getattr(jax.nn, k)

        @staticmethod
        def softmax(x, axis=-1):
            p = _real_softmax(x, axis=axis)
            if x.ndim == 5 and x.shape[3] == 10:            # (B, K, G, T=10 action tokens, S)
                jax.debug.callback(lambda a: _ATTN.append(np.asarray(a, np.float32)), jnp.mean(p[0, 0, :, :, :256], axis=1))
            return p

    class _JAX:
        nn = _NN()

        def __getattr__(self, k):
            return getattr(jax, k)

    _gemma.jax = _JAX()


NOFF = 65                                                          # PREREG (24): eef + up to 64 held-object points


def _cost(x0, pts, mask, p0, offs, omask, mg):
    a = (x0[0, :, :3] + 1.0) / 2.0 * (Q99 - Q01) + Q01             # un-normalised position actions (H, 3)
    p = p0[None, :] + jnp.cumsum(a * C_M[None, :], axis=0)            # (H, 3) metres (eef)
    q = p[:, None, :] + offs[None, :, :]                              # (H, M, 3) eef + held-object probes, translated with the eef
    d = jnp.linalg.norm(q[:, :, None, :] - pts[None, None, :, :], axis=-1) * 100.0   # (H, M, N) cm
    d = jnp.where((omask[None, :, None] > 0) & (mask[None, None, :] > 0), d - mg[None, None, :], 1e4)   # slack to each point's margin
    smin = -TAU_CM * jax.nn.logsumexp(-d.reshape(d.shape[0], -1) / TAU_CM, axis=-1)
    return jnp.sum(jnp.maximum(-smin, 0.0) ** 2)


def _cost_pp(x0, pts, mask, p0, offs, omask, mg):
    """PREREG (34b): smooth min over the points PER PROBE, then the hard min over probes (no bias from the probe count)."""
    a = (x0[0, :, :3] + 1.0) / 2.0 * (Q99 - Q01) + Q01
    p = p0[None, :] + jnp.cumsum(a * C_M[None, :], axis=0)
    q = p[:, None, :] + offs[None, :, :]
    d = jnp.linalg.norm(q[:, :, None, :] - pts[None, None, :, :], axis=-1) * 100.0
    d = jnp.where(mask[None, None, :] > 0, d - mg[None, None, :], 1e4)
    smin = -TAU_CM * jax.nn.logsumexp(-d / TAU_CM, axis=-1)                # (H, M)
    smin = jnp.where(omask[None, :] > 0, smin, 1e4).min(axis=1)             # (H,)
    return jnp.sum(jnp.maximum(-smin, 0.0) ** 2)


def guided_sample(self, rng, observation, pts, mask, p0, lam, offs, omask, mg, *, num_steps=10):
    return _guided_core(self, rng, observation, pts, mask, p0, lam, offs, omask, mg, None, None, num_steps)


def guided_sample_pp(self, rng, observation, pts, mask, p0, lam, offs, omask, mg, *, num_steps=10):
    return _guided_core(self, rng, observation, pts, mask, p0, lam, offs, omask, mg, None, None, num_steps, cost=_cost_pp)


NBASE = 256                                                       # PREREG (33): base_0_rgb = the first 256 prefix tokens (16 x 16 patches)


def guided_sample_swap(self, rng, observation, pts, mask, p0, lam, offs, omask, mg, swap_tok, swap_m, *, num_steps=10):
    """PREREG (33): like guided_sample, but base-image tokens where swap_m > 0 are replaced by swap_tok (tokens pi0.5 itself made
    for an earlier frame). Returns (actions, this frame's own base-image tokens before the swap)."""
    return _guided_core(self, rng, observation, pts, mask, p0, lam, offs, omask, mg, swap_tok, swap_m, num_steps)


def _guided_core(self, rng, observation, pts, mask, p0, lam, offs, omask, mg, swap_tok, swap_m, num_steps, cost=None):
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    own = prefix_tokens[0, :NBASE]
    if swap_tok is not None:
        base = jnp.where(swap_m[None, :, None] > 0, swap_tok[None].astype(prefix_tokens.dtype), prefix_tokens[:, :NBASE])
        prefix_tokens = jnp.concatenate([base, prefix_tokens[:, NBASE:]], axis=1)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
    gcost = jax.grad(_cost if cost is None else cost)

    def step(carry):
        x_t, time = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size))
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
        pos = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens], mask=full_attn_mask, positions=pos, kv_cache=kv_cache, adarms_cond=[None, adarms_cond])
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
        x0_hat = x_t - time * v_t
        v_t = v_t + lam * gcost(x0_hat, pts, mask, p0, offs, omask, mg)
        return x_t + dt * v_t, time + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0 if swap_tok is None else (x_0, own)


class GuidedPolicy:
    def __init__(self, policy):
        self.p = policy
        model = policy._model
        self._guided = nnx_utils.module_jit(types.MethodType(guided_sample, model))
        self._guided_pp = nnx_utils.module_jit(types.MethodType(guided_sample_pp, model))   # PREREG (34b)
        self.swap = os.environ.get("OCC_SWAP") == "1"                 # PREREG (33)
        if self.swap:
            self._swap = nnx_utils.module_jit(types.MethodType(guided_sample_swap, model))
        self.metadata = policy.metadata

    def infer(self, obs):
        pts = obs.pop("guide_points", None); p0 = obs.pop("guide_p0", None); lam = obs.pop("guide_lam", None)
        P = np.zeros((NPTS, 3), np.float32); M = np.zeros((NPTS,), np.float32)
        if pts is not None and len(pts):
            pts = np.asarray(pts, np.float32)[:NPTS]; P[:len(pts)] = pts; M[:len(pts)] = 1.0
        MG = np.full((NPTS,), MARGIN_CM, np.float32)                  # PREREG (29): per-point margin, default 6 cm
        mg_in = obs.pop("guide_margin", None)
        if mg_in is not None and pts is not None and len(pts):
            mg_in = np.asarray(mg_in, np.float32)[:NPTS]; assert len(mg_in) == len(pts); MG[:len(mg_in)] = mg_in
        p0 = np.zeros(3, np.float32) if p0 is None else np.asarray(p0, np.float32)
        lam = np.float32(0.0 if lam is None else lam)
        offs_in = obs.pop("guide_offsets", None)
        O = np.zeros((NOFF, 3), np.float32); OM = np.zeros((NOFF,), np.float32); OM[0] = 1.0   # probe 0 = the eef itself
        if offs_in is not None and len(offs_in):
            offs_in = np.asarray(offs_in, np.float32)[:NOFF - 1]; O[1:1 + len(offs_in)] = offs_in; OM[1:1 + len(offs_in)] = 1.0
        swap_tok = obs.pop("swap_tokens", None); swap_m = obs.pop("swap_mask", None)
        per_probe = obs.pop("guide_per_probe", None) is not None
        p = self.p
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = p._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        p._rng, srng = jax.random.split(p._rng)
        observation = _model.Observation.from_dict(inputs)
        _ATTN.clear()
        t0 = time.monotonic()
        own = None
        if self.swap:
            ST = np.zeros((NBASE, 2048), np.float32); SM = np.zeros((NBASE,), np.float32)
            if swap_tok is not None and swap_m is not None:
                ST[:] = np.asarray(swap_tok, np.float32); SM[:] = np.asarray(swap_m, np.float32)
            acts, own = self._swap(srng, observation, jnp.asarray(P), jnp.asarray(M), jnp.asarray(p0), jnp.asarray(lam), jnp.asarray(O), jnp.asarray(OM), jnp.asarray(MG), jnp.asarray(ST), jnp.asarray(SM))
        else:
            acts = (self._guided_pp if per_probe else self._guided)(srng, observation, jnp.asarray(P), jnp.asarray(M), jnp.asarray(p0), jnp.asarray(lam), jnp.asarray(O), jnp.asarray(OM), jnp.asarray(MG))
        outputs = {"state": inputs["state"], "actions": acts}
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = p._output_transform(outputs)
        if ATTN_ON:                                                       # PREREG (30): last denoising step, (18 layers, 8 heads, 256)
            jax.effects_barrier()
            A = np.stack(_ATTN[-18:]) if len(_ATTN) >= 18 else None
            _ATTN.clear()
            if A is not None:
                outputs["attn"] = A.astype(np.float16)
        if own is not None:
            outputs["base_tokens"] = np.asarray(own).astype(np.float16)
        outputs["policy_timing"] = {"infer_ms": (time.monotonic() - t0) * 1000, "guided": bool(M.sum() > 0 and lam > 0)}
        return outputs


@dataclasses.dataclass
class Args:
    port: int = 8000


def main(args: Args):
    policy = _policy_config.create_trained_policy(_config.get_config("pi05_libero"),
                                                  "gs://openpi-assets/checkpoints/pi05_libero")
    gp = GuidedPolicy(policy)
    logging.info("guided server on %s:%d", socket.gethostname(), args.port)
    websocket_policy_server.WebsocketPolicyServer(policy=gp, host="0.0.0.0", port=args.port,
                                                  metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
