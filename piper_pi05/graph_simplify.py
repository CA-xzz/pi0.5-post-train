# Portions adapted from Transformers Gemma and SigLIP (Apache-2.0).
# Copyright 2024 Google Inc. HuggingFace Inc. team. All rights reserved.
# Copyright 2024 Google AI and The HuggingFace Team. All rights reserved.
# Modifications: packed projections, LoRA-aware RMS folding, and cached conditions.
# See LICENSE and THIRD_PARTY_NOTICES.md.
"""Inference-only PI05 graph transformations; disk checkpoints stay unchanged.

Static RMS affine factors are folded into downstream weights. LoRA residuals
remain explicit, with their low-rank projections packed instead of rounded into
BF16 base weights. Gemma/SigLIP attention equations follow the installed
Transformers implementation (Apache-2.0).
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.gemma import modeling_gemma as gemma
from transformers.models.siglip import modeling_siglip as siglip


class PackedLinear(nn.Module):
    def __init__(self, projections):
        super().__init__()
        bases = [getattr(p, "base_layer", p) for p in projections]
        self.sizes = [p.out_features for p in bases]
        self.in_features = bases[0].in_features
        self.out_features = sum(self.sizes)
        self.weight = nn.Parameter(torch.cat([p.weight.detach() for p in bases]), requires_grad=False)
        if any(p.bias is not None for p in bases):
            bias = torch.cat([p.bias.detach() if p.bias is not None else p.weight.new_zeros(p.out_features) for p in bases])
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.bias = None
        adapters = []
        for projection in projections:
            if hasattr(projection, "lora_A"):
                names = projection.active_adapters
                if len(names) != 1 or projection.merged or projection.disable_adapters:
                    raise ValueError("Expected one active, unmerged LoRA adapter")
                name = names[0]
                if projection.use_dora.get(name, False):
                    raise ValueError("DoRA is not supported by this transformation")
                adapters.append((projection.lora_A[name].weight.detach(), projection.lora_B[name].weight.detach(), projection.scaling[name]))
            else:
                adapters.append(None)
        ranks = [0 if entry is None else entry[0].shape[0] for entry in adapters]
        self.rank = sum(ranks)
        if self.rank:
            a = torch.cat([entry[0] for entry in adapters if entry is not None])
            b = a.new_zeros((self.out_features, self.rank))
            scales = a.new_zeros(self.out_features)
            row = col = 0
            for size, rank, entry in zip(self.sizes, ranks, adapters):
                if entry is not None:
                    b[row:row+size, col:col+rank] = entry[1]
                    scales[row:row+size] = entry[2]
                row += size
                col += rank
            self.lora_a = nn.Parameter(a, requires_grad=False)
            self.lora_b = nn.Parameter(b, requires_grad=False)
            self.register_buffer("lora_scale", scales)

    def forward(self, x):
        result = F.linear(x, self.weight, self.bias)
        if self.rank:
            residual = F.linear(F.linear(x, self.lora_a), self.lora_b)
            result = result + residual * self.lora_scale
        return result


class WeightView(nn.Module):
    """Preserve upstream q_proj/up_proj dtype inspection without duplicating weights."""
    def __init__(self, packed, start, size):
        super().__init__()
        object.__setattr__(self, "_packed", packed)
        self.start, self.size = start, size

    @property
    def weight(self):
        return self._packed.weight[self.start:self.start+self.size]


class UnscaledRMSNorm(nn.Module):
    def __init__(self, eps):
        super().__init__()
        self.eps = eps
        self.dense = None

    def forward(self, x, cond=None):
        return (x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype), None


@torch.no_grad()
def fold_rms(norm, projections):
    if norm.dense is not None:
        raise ValueError("A timestep-dependent affine cannot be folded into one static weight")
    scale = 1 + norm.weight.float()
    for projection in projections:
        base = getattr(projection, "base_layer", projection)
        base.weight.mul_(scale.to(base.weight.device).unsqueeze(0))
        if hasattr(projection, "lora_A"):
            for name in projection.active_adapters:
                projection.lora_A[name].weight.mul_(scale.unsqueeze(0))
    return UnscaledRMSNorm(norm.eps)


def packed_mlp(self, x):
    gate, up = self.gate_up_proj(x).split(self.gate_up_proj.sizes, dim=-1)
    return self.down_proj(self.act_fn(gate) * up)


def packed_gemma_attention(self, hidden_states, position_embeddings, attention_mask,
                           past_key_value=None, cache_position=None, use_cache=False, **kwargs):
    shape = hidden_states.shape[:-1]
    q, k, v = self.qkv_proj(hidden_states).split(self.qkv_proj.sizes, dim=-1)
    q = q.view(*shape, -1, self.head_dim).transpose(1, 2)
    k = k.view(*shape, -1, self.head_dim).transpose(1, 2)
    v = v.view(*shape, -1, self.head_dim).transpose(1, 2)
    from .rope_fused import apply_rope
    cos, sin = position_embeddings
    q, k = apply_rope(q, k, cos, sin)
    if past_key_value is not None:
        if use_cache:
            k, v = past_key_value.update(k, v, self.layer_idx,
                {"sin": sin, "cos": cos, "cache_position": cache_position})
        else:
            k = torch.cat([past_key_value[self.layer_idx][0], k], dim=2)
            v = torch.cat([past_key_value[self.layer_idx][1], v], dim=2)
    out, weights = gemma.eager_attention_forward(self, q, k, v, attention_mask, self.scaling, dropout=0.0)
    return self.o_proj(out.reshape(*shape, -1).contiguous()), weights


def packed_siglip_attention(self, hidden_states, attention_mask=None, output_attentions=False):
    batch, length, width = hidden_states.shape
    q, k, v = self.qkv_proj(hidden_states).split(self.qkv_proj.sizes, dim=-1)
    q, k, v = [t.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2) for t in (q, k, v)]
    interface = siglip.eager_attention_forward
    if self.config._attn_implementation != "eager":
        interface = siglip.ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
    out, weights = interface(self, q, k, v, attention_mask, is_causal=self.is_causal,
                            scaling=self.scale, dropout=0.0)
    out = self.out_proj(out.reshape(batch, length, width).contiguous())
    return out, weights if output_attentions else None


@torch.no_grad()
def simplify_weights(policy, pack_language_mlp=False):
    """Transform on CPU to avoid a second GPU copy of large projection weights."""
    if next(policy.parameters()).device.type != "cpu":
        raise ValueError("Move the frozen policy to CPU before transforming")
    if policy.training or any(p.requires_grad for p in policy.parameters()):
        raise ValueError("Only frozen eval policies are supported")
    backbone = policy.model.paligemma_with_expert
    counts = {"rms_affines_folded": 0, "gemma_qkv_packed": 0, "vision_qkv_packed": 0,
              "gate_up_packed": 0, "lora_merged_into_base": False,
              "language_gate_up_packed": pack_language_mlp}
    language = backbone.paligemma.language_model
    expert = backbone.gemma_expert.model
    for model in (language, expert):
        for layer in model.layers:
            attn = layer.self_attn
            projections = [attn.q_proj, attn.k_proj, attn.v_proj]
            if layer.input_layernorm.dense is None:
                layer.input_layernorm = fold_rms(layer.input_layernorm, projections)
                counts["rms_affines_folded"] += 1
            packed = PackedLinear(projections)
            attn.qkv_proj = packed
            attn.q_proj = WeightView(packed, 0, packed.sizes[0])
            del attn.k_proj, attn.v_proj
            attn.forward = MethodType(packed_gemma_attention, attn)
            counts["gemma_qkv_packed"] += 1
            mlp = layer.mlp
            if layer.post_attention_layernorm.dense is None:
                layer.post_attention_layernorm = fold_rms(layer.post_attention_layernorm, [mlp.gate_proj, mlp.up_proj])
                counts["rms_affines_folded"] += 1
            if model is expert or pack_language_mlp:
                packed = PackedLinear([mlp.gate_proj, mlp.up_proj])
                mlp.gate_up_proj = packed
                mlp.up_proj = WeightView(packed, packed.sizes[0], packed.sizes[1])
                del mlp.gate_proj
                mlp.forward = MethodType(packed_mlp, mlp)
                counts["gate_up_packed"] += 1
    for layer in backbone.paligemma.vision_tower.vision_model.encoder.layers:
        attn = layer.self_attn
        attn.qkv_proj = PackedLinear([attn.q_proj, attn.k_proj, attn.v_proj])
        attn.q_proj = WeightView(attn.qkv_proj, 0, attn.qkv_proj.sizes[0])
        del attn.k_proj, attn.v_proj
        attn.forward = MethodType(packed_siglip_attention, attn)
        counts["vision_qkv_packed"] += 1
    policy.eval().requires_grad_(False)
    return counts


class CachedRotary(nn.Module):
    def __init__(self, original, max_position, dtype, device):
        super().__init__()
        if original.rope_type != "default":
            raise ValueError("Only fixed-frequency RoPE is supported")
        positions = torch.arange(-1, max_position + 1, device=device)[None, :]
        dummy = torch.empty(1, 1, original.inv_freq.numel() * 2, device=device, dtype=dtype)
        cos, sin = original(dummy, positions)
        self.register_buffer("cos", cos[0])
        self.register_buffer("sin", sin[0])

    def forward(self, x, position_ids):
        indices = position_ids + 1
        return self.cos[indices].to(x.dtype), self.sin[indices].to(x.dtype)


class CachedProjection(nn.Module):
    def __init__(self, conditions, values):
        super().__init__()
        self.indices = {c.data_ptr(): i for i, c in enumerate(conditions)}
        self.register_buffer("values", torch.stack(values))

    def forward(self, cond):
        return self.values[self.indices[cond.data_ptr()]]


@torch.no_grad()
def prepare_constants(policy, conditions, max_position):
    backbone = policy.model.paligemma_with_expert
    expert = backbone.gemma_expert.model
    norms = [n for layer in expert.layers for n in (layer.input_layernorm, layer.post_attention_layernorm)] + [expert.norm]
    freed_bytes = 0
    for norm in norms:
        if norm.dense is not None:
            dense = norm.dense
            values = [dense(c) for c in conditions]
            freed_bytes += sum(p.numel() * p.element_size() for p in dense.parameters())
            norm.dense = CachedProjection(conditions, values)
            del dense
    for model in (backbone.paligemma.language_model, expert):
        model.rotary_emb = CachedRotary(model.rotary_emb, max_position, torch.bfloat16, conditions[0].device)
    return {"adaptive_projections_cached": len(norms), "adaptive_parameter_mib_released": freed_bytes / 2**20,
            "rope_max_position": max_position, "rope_fused": True}
