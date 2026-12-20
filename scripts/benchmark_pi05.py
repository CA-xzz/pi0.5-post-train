#!/usr/bin/env python3
"""Benchmark verified pi05_base weights without connecting to robot hardware."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
from pathlib import Path
import subprocess
import threading
import time
import traceback

import numpy as np
import sentencepiece as spm
import torch
from safetensors import safe_open

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


class GpuMonitor:
    """Sample whole-device usage independently of the PyTorch allocator."""

    fields = ["memory.total", "memory.used", "memory.free", "utilization.gpu",
              "power.draw", "temperature.gpu", "clocks.sm", "clocks.mem"]

    def __init__(self):
        self.samples = []
        self.phase = "initialization"
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=" + ",".join(self.fields),
             "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            values = line.strip().split(",")
            if len(values) != len(self.fields):
                continue
            row = {"time": time.monotonic(), "phase": self.phase}
            for key, value in zip(self.fields, values):
                try:
                    row[key] = float(value.strip())
                except ValueError:
                    row[key] = None
            self.samples.append(row)

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=5)
        self.thread.join(timeout=5)


def memory_stats():
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "device_free_mib": free / 2**20,
        "device_total_mib": total / 2**20,
    }


class UnusedExpertHead(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise RuntimeError("The removed expert vocabulary head was unexpectedly called")


def load_verified_policy(folder, cameras, steps, drop_unused_expert_head=False):
    verified = json.loads((folder / "download_verified.json").read_text())
    weights = folder / "model.safetensors"
    if weights.stat().st_size != verified["bytes"]:
        raise ValueError("Checkpoint size differs from the verified download")
    config = PreTrainedConfig.from_pretrained(str(folder), local_files_only=True)
    if not isinstance(config, PI05Config):
        raise ValueError("The checkpoint configuration is not PI05")
    config.device = "cpu"
    config.dtype = "bfloat16"
    config.compile_model = False
    config.gradient_checkpointing = False
    config.num_inference_steps = steps
    image_names = ["observation.images.base_0_rgb", "observation.images.right_wrist_0_rgb",
                   "observation.images.left_wrist_0_rgb"][:cameras]
    config.input_features = {
        name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
        for name in image_names
    } | {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(32,))}
    config.empty_cameras = 0
    policy = PI05Policy(config).eval().requires_grad_(False)
    expected = policy.state_dict()
    loaded = set()
    # Copy one tensor at a time to avoid a second full resident FP32 state dict.
    # Do not use from_pretrained's fallback that can return random weights on error.
    with safe_open(weights, framework="pt", device="cpu") as checkpoint:
        for source_key in checkpoint.keys():
            tensor = checkpoint.get_tensor(source_key)
            fixed = policy._fix_pytorch_state_dict_keys({source_key: tensor}, config)
            if not fixed:
                raise ValueError(f"Checkpoint tensor unexpectedly skipped: {source_key}")
            for name, value in fixed.items():
                destination = name if name.startswith("model.") else "model." + name
                if destination not in expected:
                    raise ValueError(f"Unexpected checkpoint tensor: {destination}")
                target = expected[destination]
                if target.shape != value.shape:
                    raise ValueError(f"Shape mismatch: {destination}")
                target.copy_(value)
                loaded.add(destination)
            del tensor, fixed
    # Safetensors saves tied embedding/head weights once. Accept an absent state
    # name only when its exact tensor storage is shared with a loaded name.
    def storage_identity(value):
        return (value.data_ptr(), value.storage_offset(), tuple(value.shape),
                tuple(value.stride()), value.dtype, value.device)

    loaded_storage = {storage_identity(expected[key]): key for key in loaded}
    aliases = {}
    missing = set(expected) - loaded
    for name in sorted(missing):
        source = loaded_storage.get(storage_identity(expected[name]))
        if source is not None:
            aliases[name] = source
    missing -= aliases.keys()
    if missing:
        raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
    original_parameter_storage = sum(p.numel() * p.element_size() for p in policy.parameters())
    removed_parameters = 0
    if drop_unused_expert_head:
        expert = policy.model.paligemma_with_expert.gemma_expert
        # Pi05 calls gemma_expert.model, never GemmaForCausalLM's vocabulary head.
        # Keep a guard so an upstream change cannot silently use the removed layer.
        removed_parameters = sum(p.numel() for p in expert.lm_head.parameters())
        expert.lm_head = UnusedExpertHead()
    dtype_parameters = Counter()
    for parameter in policy.parameters():
        dtype_parameters[str(parameter.dtype)] += parameter.numel()
    info = {
        "checkpoint": verified,
        "loaded_state_tensors": len(loaded),
        "shared_state_aliases": aliases,
        "missing_state_tensors": [],
        "unexpected_state_tensors": [],
        "parameter_counts_by_dtype": dict(dtype_parameters),
        "original_parameter_storage_mib": original_parameter_storage / 2**20,
        "removed_unused_expert_head_parameters": removed_parameters,
        "parameter_storage_mib": sum(p.numel() * p.element_size() for p in policy.parameters()) / 2**20,
        "camera_keys": image_names,
    }
    del expected
    gc.collect()
    policy.to("cuda")
    policy.config.device = "cuda"
    torch.cuda.synchronize()
    return policy, info


def prepare_batch(policy, tokenizer, raw_images, prompt):
    # Synthetic normalized state; follows OpenPI's Pi05 state-in-prompt convention.
    state = np.zeros(32, dtype=np.float32)
    bins = np.digitize(state, np.linspace(-1, 1, 257)[:-1]) - 1
    clean_prompt = prompt.strip().replace("_", " ").replace("\n", " ")
    full_prompt = f"Task: {clean_prompt}, State: {' '.join(map(str, bins))};\nAction: "
    tokens = tokenizer.encode(full_prompt, add_bos=True)
    max_length = policy.config.tokenizer_max_length
    if len(tokens) > max_length:
        raise ValueError("Benchmark prompt exceeds configured tokenizer length")
    mask = [True] * len(tokens) + [False] * (max_length - len(tokens))
    tokens += [0] * (max_length - len(tokens))
    batch = {
        key: value.to(device="cuda", dtype=torch.float32).div_(255)
        for key, value in raw_images.items()
    }
    batch[OBS_LANGUAGE_TOKENS] = torch.tensor([tokens], dtype=torch.long, device="cuda")
    batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.tensor([mask], dtype=torch.bool, device="cuda")
    batch["observation.state"] = torch.tensor(state[None], device="cuda")
    return batch, sum(mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/pi05_base"))
    parser.add_argument("--output", type=Path, default=Path("reports/inference/bf16_dual_camera.json"))
    parser.add_argument("--cameras", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--prompt", required=True, help="Task instruction for the benchmark")
    parser.add_argument("--drop-unused-expert-head", action="store_true",
                        help="Remove the unused expert vocabulary output head after verifying all checkpoint tensors")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt requires a nonempty task instruction")
    if args.iterations < 1 or args.warmup < 0 or args.steps < 1:
        parser.error("Invalid iteration count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "configuration": {
            "cameras": args.cameras, "batch_size": 1,
            "source_image_shape": [3, 256, 256], "model_image_shape": [3, 224, 224],
            "dtype": "bfloat16 (upstream selected layers remain float32)",
            "denoising_steps": args.steps, "warmup_iterations": args.warmup,
            "measured_iterations": args.iterations, "compile": False,
            "cpu_offload": False, "quantization": False,
            "unused_expert_lm_head_removed": args.drop_unused_expert_head,
            "input": "seeded synthetic RGB and normalized zero state with real task tokenization",
            "timing_scope": "CPU tokenization, host-to-device transfer, image preprocessing, full action chunk prediction, device-to-host output transfer",
            "excluded": "camera capture, action unnormalization, network transport, robot execution",
        },
        "versions": {name: importlib.metadata.version(name)
                     for name in ["torch", "torchvision", "lerobot", "transformers", "safetensors", "sentencepiece"]},
    }
    monitor = GpuMonitor()
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is unavailable")
        torch.manual_seed(42)
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("high")
        report["gpu"] = torch.cuda.get_device_name()
        report["cuda_version"] = torch.version.cuda
        report["initial_memory"] = memory_stats()
        monitor.phase = "model_load"
        start = time.perf_counter()
        policy, load_info = load_verified_policy(args.model_dir, args.cameras, args.steps,
                                                args.drop_unused_expert_head)
        report["model"] = load_info
        report["load_seconds"] = time.perf_counter() - start
        report["loaded_memory"] = memory_stats()
        report["configuration"]["chunk_size"] = policy.config.chunk_size
        report["configuration"]["tokenizer_length"] = policy.config.tokenizer_max_length
        report["configuration"]["action_dimension"] = policy.config.max_action_dim
        print(json.dumps({"event": "model_loaded", "seconds": report["load_seconds"],
                          "memory": report["loaded_memory"], "model": load_info}), flush=True)
        tokenizer = spm.SentencePieceProcessor(model_file=str(args.model_dir / "paligemma_tokenizer.model"))
        raw_images = {
            name: torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8)
            for name in load_info["camera_keys"]
        }

        def infer_once():
            torch.cuda.synchronize()
            started = time.perf_counter()
            batch, active_tokens = prepare_batch(policy, tokenizer, raw_images, args.prompt)
            actions = policy.predict_action_chunk(batch)
            actions_cpu = actions.float().cpu()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000
            if not torch.isfinite(actions_cpu).all():
                raise ValueError("Non-finite model output")
            expected_shape = (1, policy.config.chunk_size, policy.config.output_features["action"].shape[0])
            if tuple(actions_cpu.shape) != expected_shape:
                raise ValueError(f"Unexpected output shape: {actions_cpu.shape}")
            return elapsed_ms, actions_cpu, active_tokens

        with torch.inference_mode():
            monitor.phase = "first_inference"
            torch.cuda.reset_peak_memory_stats()
            first_ms, actions, token_count = infer_once()
            report["first_inference_ms"] = first_ms
            report["first_inference_memory"] = memory_stats()
            report["configuration"]["active_text_tokens"] = token_count
            print(json.dumps({"event": "first_inference", "ms": first_ms,
                              "memory": report["first_inference_memory"]}), flush=True)
            monitor.phase = "warmup"
            report["warmup_ms"] = [infer_once()[0] for _ in range(args.warmup)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            monitor.phase = "measured"
            times = []
            for i in range(args.iterations):
                elapsed_ms, actions, _ = infer_once()
                times.append(elapsed_ms)
                print(json.dumps({"event": "iteration", "index": i + 1, "ms": elapsed_ms}), flush=True)
            report["measured_memory"] = memory_stats()
            report["latency_ms"] = {
                "mean": float(np.mean(times)), "p50": float(np.percentile(times, 50)),
                "p95": float(np.percentile(times, 95)), "min": min(times), "max": max(times),
                "std": float(np.std(times)), "samples": times,
            }
            report["action_chunks_per_second"] = 1000 / float(np.mean(times))
            report["output"] = {"shape": list(actions.shape), "all_finite": True,
                                "min": actions.min().item(), "max": actions.max().item()}
            np.save(args.output.with_suffix(".actions.npy"), actions.numpy())
        report["status"] = "success"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        if torch.cuda.is_initialized():
            report["failure_memory"] = memory_stats()
        print(traceback.format_exc(), flush=True)
    finally:
        monitor.close()
        report["gpu_samples"] = monitor.samples
        measured = [row for row in monitor.samples if row["phase"] == "measured"]
        for label, samples in [("whole_run", monitor.samples), ("measured", measured)]:
            values = [row["memory.used"] for row in samples if row["memory.used"] is not None]
            if values:
                report[label + "_nvidia_smi_peak_used_mib"] = max(values)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items() if key != "gpu_samples"}), flush=True)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
