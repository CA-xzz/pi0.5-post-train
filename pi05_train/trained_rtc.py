"""Action-prefix conditioning for LeRobot 0.4.4 PI05 (arXiv:2512.05964).

PI05 uses t=0 for clean actions. Project just the clean and noisy time
embeddings, then select the modulation per token, including the residual gate.
"""
import torch
from torch import nn


class ActionRMSNorm(nn.Module):
    """Keep the original Gemma parameter names and scalar-time behavior."""
    def __init__(self, norm):
        super().__init__()
        self.eps = norm.eps
        self.dense = norm.dense
        if self.dense is None:
            raise ValueError("RTC requires the adaptive Gemma expert")

    def forward(self, x, cond):
        if isinstance(cond, tuple):
            noisy, clean, mask = cond
            modulation = torch.where(mask, self.dense(clean)[:, None], self.dense(noisy)[:, None])
        else:
            modulation = self.dense(cond)[:, None]
        scale, shift, gate = modulation.chunk(3, dim=-1)
        unit = x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (unit * (1 + scale.float()) + shift.float()).to(x.dtype), gate.to(x.dtype)


def enable_action_times(model):
    expert = model.paligemma_with_expert.gemma_expert.model
    for layer in expert.layers:
        layer.input_layernorm = ActionRMSNorm(layer.input_layernorm)
        layer.post_attention_layernorm = ActionRMSNorm(layer.post_attention_layernorm)
    expert.norm = ActionRMSNorm(expert.norm)


def sample_prefix(valid, max_delay):
    # Episode-end padding must never consume the last available target.
    choices = valid.sum(1).clamp(min=1, max=max_delay + 1)
    delay = (torch.rand(valid.size(0), device=valid.device) * choices).long()
    return torch.arange(valid.size(1), device=valid.device)[None] < delay[:, None]


def time_embeddings(model, times):
    """Evaluate PI05 time conditioning without projecting dummy action tokens."""
    from lerobot.policies.pi05.modeling_pi05 import create_sinusoidal_pos_embedding
    features = create_sinusoidal_pos_embedding(
        times, model.action_in_proj.out_features, min_period=model.config.min_period,
        max_period=model.config.max_period, device=times.device).to(times.dtype)
    hidden = nn.functional.silu(model.time_mlp_in(features))
    return nn.functional.silu(model.time_mlp_out(hidden))


def conditioned_losses(model, images, image_masks, tokens, masks, actions, prefix):
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

    noise = model.sample_noise(actions.shape, actions.device)
    time = model.sample_time(actions.size(0), actions.device)
    mask = prefix.unsqueeze(-1)
    t = time[:, None, None].masked_fill(mask, 0)
    x = t * noise + (1 - t) * actions
    context, context_pad, context_att = model.embed_prefix(images, image_masks, tokens, masks)
    suffix, suffix_pad, suffix_att, noisy = model.embed_suffix(x, time)
    clean = time_embeddings(model, time.new_zeros(1))
    backbone = model.paligemma_with_expert
    if backbone.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        context, suffix = context.bfloat16(), suffix.bfloat16()
    pad = torch.cat((context_pad, suffix_pad), 1)
    att = torch.cat((context_att, suffix_att), 1)
    attention = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    positions = pad.cumsum(1) - 1

    def predict(context, suffix, noisy, clean):
        (_, hidden), _ = backbone(
            attention_mask=attention, position_ids=positions, past_key_values=None,
            inputs_embeds=[context, suffix], use_cache=False,
            adarms_cond=[None, (noisy, clean, mask)])
        return model.action_out_proj(hidden.float())

    velocity = model._apply_checkpoint(predict, context, suffix, noisy, clean)
    return (velocity.float() - (noise - actions)).square()


def prefix_inputs(noise, prefix, delay, max_delay):
    """Create fixed-shape inputs for eager execution and graph replay."""
    if noise.size(0) != 1 or not 0 < max_delay < noise.size(1):
        raise ValueError("Trained RTC requires a compatible single-observation checkpoint")
    padded = torch.zeros_like(noise)
    if prefix is None:
        delay = 0
    else:
        if prefix.ndim != 2 or prefix.size(1) != 7 or not 0 < len(prefix) <= noise.size(1):
            raise ValueError("Expected a non-empty normalized 7D action prefix")
        if type(delay) is not int or not 0 <= delay <= min(max_delay, len(prefix)):
            raise ValueError("RTC delay exceeds the trained range or available prefix")
        padded[0, :delay, :7].copy_(prefix[:delay])
    mask = torch.arange(noise.size(1), device=noise.device)[None, :, None] < delay
    return padded, mask


def denoise(model, context_pad, cache, noise, prefix, mask, conditions):
    """Cache order is t=1 through the last integration step, followed by t=0."""
    length = noise.size(1)
    pad = torch.ones_like(noise[:, :, 0], dtype=torch.bool)
    keys = torch.cat((context_pad, pad), 1)
    attention = model._prepare_attention_masks_4d(keys[:, None].expand(-1, length, -1))
    positions = context_pad.sum(-1, keepdim=True) + pad.cumsum(1) - 1
    x = torch.where(mask, prefix, noise)
    dt = -1.0 / (len(conditions) - 1)
    for current in conditions[:-1]:
        (_, hidden), _ = model.paligemma_with_expert(
            attention_mask=attention, position_ids=positions, past_key_values=cache,
            inputs_embeds=[None, model.action_in_proj(x)], use_cache=False,
            adarms_cond=[None, (current, conditions[-1], mask)])
        velocity = model.action_out_proj(hidden.float())
        x = torch.where(mask, prefix, x + dt * velocity)
    return x[:, :, :7]


@torch.no_grad()
def predict_trained(policy, batch, noise, prev_chunk_left_over=None, inference_delay=0):
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    model = policy.model
    prefix, mask = prefix_inputs(noise, prev_chunk_left_over, inference_delay, policy.rtc_training_max_delay)
    images, image_masks = policy._preprocess_images(batch)
    context, pad, att = model.embed_prefix(images, image_masks, batch[OBS_LANGUAGE_TOKENS],
                                           batch[OBS_LANGUAGE_ATTENTION_MASK])
    backbone = model.paligemma_with_expert
    backbone.paligemma.language_model.config._attn_implementation = "eager"
    backbone.gemma_expert.model.config._attn_implementation = "eager"
    _, cache = backbone(
        attention_mask=model._prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
        position_ids=pad.cumsum(1) - 1, past_key_values=None, inputs_embeds=[context, None], use_cache=True)
    steps = model.config.num_inference_steps
    times = noise.new_tensor([1.0 - i / steps for i in range(steps + 1)])
    conditions = time_embeddings(model, times).split(1)
    return denoise(model, pad, cache, noise, prefix, mask, conditions)
