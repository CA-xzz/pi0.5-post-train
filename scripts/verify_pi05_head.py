#!/usr/bin/env python3
"""Compare action outputs with the original unused vocabulary head retained or removed."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import sentencepiece as spm
import torch
from safetensors import safe_open

from benchmark_pi05 import UnusedExpertHead, load_verified_policy, prepare_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/pi05_base"))
    parser.add_argument("--output", type=Path, default=Path("reports/inference/head_equivalence.json"))
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    policy, model_info = load_verified_policy(args.model_dir, 2, 10, drop_unused_expert_head=True)
    expert = policy.model.paligemma_with_expert.gemma_expert
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.model_dir / "paligemma_tokenizer.model"))
    # Retain the original, verified vocabulary weight on CPU to fit the 8 GB GPU.
    # The entire action computation stays on GPU. A forward hook counts any use
    # of this layer; if used, the CPU/GPU placement would also fail explicitly.
    key = "paligemma_with_expert.gemma_expert.lm_head.weight"
    with safe_open(args.model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        weight = checkpoint.get_tensor(key).to(torch.bfloat16)
    with torch.device("meta"):
        head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    head.eval()
    calls = []
    head.register_forward_pre_hook(lambda module, inputs: calls.append(True))
    results = []
    # Vary token lengths without assuming a specific manipulation task.
    prompts = ["Test", "Synthetic input", "Synthetic instruction for the vocabulary head comparison"]
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            seed = 20261112 + index
            torch.manual_seed(seed)
            images = {name: torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8)
                      for name in model_info["camera_keys"]}
            batch, token_count = prepare_batch(policy, tokenizer, images, prompt)
            noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), device="cuda")
            expert.lm_head = head
            retained = policy.predict_action_chunk(batch, noise=noise.clone()).cpu()
            torch.cuda.synchronize()
            expert.lm_head = UnusedExpertHead()
            removed = policy.predict_action_chunk(batch, noise=noise.clone()).cpu()
            torch.cuda.synchronize()
            row = {"seed": seed, "prompt": prompt, "active_tokens": token_count,
                   "shape": list(retained.shape), "exact_equal": torch.equal(retained, removed),
                   "max_abs_difference": (retained - removed).abs().max().item(),
                   "all_finite": bool(torch.isfinite(retained).all() and torch.isfinite(removed).all())}
            results.append(row)
            print(json.dumps(row), flush=True)
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "checkpoint": model_info["checkpoint"],
              "comparison": "Original checkpoint head retained on CPU versus removed; all action computations on CUDA",
              "reason_for_cpu_head": "The original model with the unused head on GPU exceeds available VRAM during inference",
              "head_shape": list(weight.shape), "head_dtype": str(weight.dtype),
              "head_forward_calls": len(calls), "cameras": 2, "denoising_steps": 10,
              "results": results,
              "passed": len(calls) == 0 and all(r["exact_equal"] and r["all_finite"] for r in results)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "head_forward_calls": len(calls)}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
