"""Algebraic transformation checks and exact BF16 RoPE checks on the deployment GPU."""
import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from peft import LoraConfig, inject_adapter_in_model
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm, GemmaRotaryEmbedding, apply_rotary_pos_emb
from transformers.models.gemma.configuration_gemma import GemmaConfig
from piper_pi05.graph_simplify import PackedLinear, WeightView, fold_rms, CachedRotary, CachedProjection
from piper_pi05.rope_fused import apply_rope


class SimplifyTests(unittest.TestCase):
    def test_packed_lora_preserves_distinct_adapters(self):
        torch.manual_seed(71)
        container = nn.ModuleDict({"q": nn.Linear(16, 24), "k": nn.Linear(16, 8), "v": nn.Linear(16, 8)})
        inject_adapter_in_model(LoraConfig(r=4, lora_alpha=8, target_modules=["q", "k", "v"], lora_dropout=0), container)
        with torch.no_grad():
            for p in container.parameters():
                p.normal_(0, .1)
        container.eval().requires_grad_(False)
        packed = PackedLinear(list(container.values()))
        for length in (1, 9):
            x = torch.randn(2, length, 16)
            expected = torch.cat([p(x) for p in container.values()], -1)
            torch.testing.assert_close(packed(x), expected, atol=1e-6, rtol=1e-5)

    def test_rms_fold_includes_lora_input_projection(self):
        torch.manual_seed(72)
        norm = GemmaRMSNorm(16).float()
        layer = nn.ModuleDict({"q": nn.Linear(16, 8, bias=False)})
        inject_adapter_in_model(LoraConfig(r=4, lora_alpha=8, target_modules=["q"]), layer)
        with torch.no_grad():
            for p in list(layer.parameters()) + list(norm.parameters()):
                p.normal_(0, .1)
        layer.eval().requires_grad_(False)
        x = torch.randn(2, 7, 16)
        expected = layer['q'](norm(x)[0]).detach()
        folded = fold_rms(norm, [layer['q']])
        torch.testing.assert_close(layer['q'](folded(x)[0]), expected, atol=1e-6, rtol=1e-5)

    def test_weight_view_does_not_duplicate_storage_on_conversion(self):
        packed = PackedLinear([nn.Linear(4, 8), nn.Linear(4, 4)])
        container = nn.ModuleDict({"packed": packed, "view": WeightView(packed, 0, 8)})
        container.to(dtype=torch.float64)
        self.assertEqual(container['view'].weight.data_ptr(), packed.weight.data_ptr())
        self.assertEqual(sum(p.numel() for p in container.parameters()), 12*4+12)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_rotary_table_and_fused_kernel(self):
        config = GemmaConfig(hidden_size=256, num_attention_heads=8, num_key_value_heads=1, head_dim=32)
        rotary = GemmaRotaryEmbedding(config).cuda()
        table = CachedRotary(rotary, 120, torch.bfloat16, 'cuda')
        for batch, length in ((1, 50), (2, 9)):
            storage = torch.randn(batch, length, 10*32, device='cuda', dtype=torch.bfloat16)
            q = storage[:, :, :8*32].view(batch, length, 8, 32).transpose(1,2)
            k = storage[:, :, 8*32:9*32].view(batch, length, 1, 32).transpose(1,2)
            positions = torch.randint(-1, 120, (batch,length), device='cuda')
            cos, sin = rotary(q, positions)
            cached = table(q, positions)
            torch.testing.assert_close(cached[0], cos, atol=0, rtol=0)
            torch.testing.assert_close(cached[1], sin, atol=0, rtol=0)
            expected = apply_rotary_pos_emb(q, k, cos, sin)
            actual = apply_rope(q, k, *cached)
            for a, e in zip(actual, expected):
                torch.testing.assert_close(a, e, atol=0, rtol=0)

    def test_cached_affine_uses_each_timestep(self):
        dense = nn.Linear(8, 24).requires_grad_(False)
        conditions = [torch.randn(1,8) for _ in range(10)]
        cached = CachedProjection(conditions, [dense(c) for c in conditions])
        for i in (0, 9, 3, 0):
            torch.testing.assert_close(cached(conditions[i]), dense(conditions[i]))
        self.assertEqual(sum(p.numel() for p in cached.parameters()), 0)


if __name__ == '__main__':
    unittest.main()
