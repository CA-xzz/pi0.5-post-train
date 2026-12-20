#!/usr/bin/env python3
"""Benchmark the deployed RTC policy on identical recorded inputs, without robot I/O."""
import argparse
from piper_pi05.inference_args import add_policy_paths, policy_paths
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch
from piper_pi05.finetuned import OrangePolicy, ROOT


def memory():
    free, total = torch.cuda.mem_get_info()
    return {"allocated_mib": torch.cuda.memory_allocated() / 2**20,
            "reserved_mib": torch.cuda.memory_reserved() / 2**20,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "free_mib": free / 2**20, "total_mib": total / 2**20}


def stats(values):
    return {"mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "min": min(values), "max": max(values),
            "samples": values}


def gpu_snapshot():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,power.draw,temperature.gpu,clocks.sm",
                             "--format=csv"], capture_output=True, text=True)
    return result.stdout.strip()


class EagerActionProfiler:
    """Time the original denoising loop after language prefill, without syncing it."""
    def __init__(self, policy, trained=False):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        model = policy.model
        original_forward = model.paligemma_with_expert.forward
        original_sample = model.sample_actions

        def forward(*args, **kwargs):
            result = original_forward(*args, **kwargs)
            embeddings = kwargs.get("inputs_embeds")
            if embeddings is not None and embeddings[0] is not None and embeddings[1] is None:
                self.start.record()
            elif trained and embeddings is not None and embeddings[0] is None:
                self.end.record()
            return result

        def sample(*args, **kwargs):
            result = original_sample(*args, **kwargs)
            self.end.record()
            return result

        model.paligemma_with_expert.forward = forward
        model.sample_actions = sample

    def stage_times_ms(self):
        return {"action_denoising_rtc": self.start.elapsed_time(self.end)}


def build_cases(model, args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root.resolve(), video_backend="pyav")
    manifest = json.loads((model.checkpoint / "data_manifest.json").read_text())
    lengths = manifest["episode_lengths"]
    cases = []
    for ep in manifest["validation_episodes"][:3]:
        if lengths[str(ep)] < 6:
            continue
        start = sum(lengths[str(i)] for i in range(ep))
        for offset in (5, max(5, lengths[str(ep)] // 2)):
            before = dataset[start + offset - 5]
            observation = {k: v for k, v in before.items() if k.startswith("observation.") or k == "task"}
            torch.manual_seed(1000 + start + offset)
            _, raw, _ = model.predict_rtc(observation)
            sample = dataset[start + offset]
            observation = {k: v for k, v in sample.items() if k.startswith("observation.") or k == "task"}
            cases.append({"index": start + offset, "observation": observation,
                          "prefix": torch.from_numpy(raw[5:].copy()),
                          "delay": min(4, model.max_delay) if getattr(model, "trained", False) else 4})
    if not cases:
        raise ValueError("Benchmark requires held-out episodes with at least six frames")
    from pi05_train.data import sha256
    return {"checkpoint_sha256": sha256(model.checkpoint / "trainable.safetensors"), "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("eager", "cuda-graph", "cuda-graph-simplified"), default="eager")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compare", type=Path, help="Earlier benchmark JSON report")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--profile", action="store_true", help="Record CUDA events: action/RTC for eager; all three stages for graphs")
    p.add_argument("--rtc-blend-steps", type=int, default=10,
                   help="Prefix guidance steps; default 10 preserves the historical acceleration benchmark")
    add_policy_paths(p, dataset=True)
    p.add_argument("--rtc-mode", choices=("guided", "trained"), default="guided")
    args = p.parse_args()
    if args.iterations < 6 or args.warmup < 1:
        p.error("Use at least 6 iterations and 1 warmup")
    if args.output.exists():
        p.error("Report already exists")
    if not 1 <= args.rtc_blend_steps <= 50:
        p.error("--rtc-blend-steps must be in [1,50]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "RUNNING", "started_at": datetime.now().astimezone().isoformat(),
              "checkpoint": args.checkpoint.name, "backend": args.backend, "rtc": True, "motion_commands": 0,
              "robot_connected": False, "iterations": args.iterations,
              "scope": "Recorded real observations: normalization, tokenization, transfers, full RTC prediction, unnormalization, CPU output",
              "excluded": "camera acquisition, dataset decoding, robot execution",
              "versions": {k: importlib.metadata.version(k) for k in ("torch", "lerobot", "transformers")},
              "source_sha256": hashlib.sha256((ROOT / "piper_pi05/finetuned.py").read_bytes()).hexdigest()}
    try:
        if args.backend != "eager":
            report["graph_source_sha256"] = hashlib.sha256((ROOT / "piper_pi05/cuda_graph.py").read_bytes()).hexdigest()
        if args.backend == "cuda-graph-simplified":
            report["simplification_sources"] = {name: hashlib.sha256((ROOT / "piper_pi05" / name).read_bytes()).hexdigest()
                for name in ("graph_simplify.py", "rope_fused.py")}
        report["gpu_before"] = gpu_snapshot()
        torch.set_num_threads(4)
        started = time.perf_counter()
        model = OrangePolicy(**policy_paths(args), rtc_mode=args.rtc_mode, backend=args.backend,
                             rtc_blend_steps=args.rtc_blend_steps)
        if args.profile:
            profiler = getattr(model, "graph_predictor", None)
            if profiler is None:
                profiler = EagerActionProfiler(model.policy, trained=args.rtc_mode == "trained")
            else:
                profiler.profile = True
            report["stage_timing_scope"] = "CUDA events from completion of language prefill through final denoising update; includes RTC and GPU dispatch gaps"
            if args.rtc_mode == "trained" and args.backend == "eager":
                report["stage_timing_scope"] = "Language prefill completion through final expert forward, excluding final action projection and update"
        report["rtc_mode"] = args.rtc_mode
        report["load_seconds"] = time.perf_counter() - started
        if not args.bundle.exists():
            if args.backend != "eager":
                raise ValueError("Create the recorded input bundle with the original eager backend first")
            args.bundle.parent.mkdir(parents=True, exist_ok=True)
            torch.save(build_cases(model, args), args.bundle)
        bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
        from pi05_train.data import sha256
        if bundle["checkpoint_sha256"] != sha256(model.checkpoint / "trainable.safetensors"):
            raise ValueError("Bundle checkpoint mismatch")
        cases = bundle["cases"]
        if args.rtc_mode == "guided" and any(
                c["prefix"] is not None and c["delay"] >= args.rtc_blend_steps for c in cases):
            raise ValueError("Recorded inference delay must be smaller than blend steps")
        report["bundle_sha256"] = hashlib.sha256(args.bundle.read_bytes()).hexdigest()
        report["indices"] = [c["index"] for c in cases]
        report["config"] = {"num_inference_steps": model.policy.config.num_inference_steps,
                            "chunk_size": model.policy.config.chunk_size,
                            "image_keys": list(model.policy.config.image_features),
                            "rtc": ({"mode": "trained", "max_delay": model.max_delay}
                                    if args.rtc_mode == "trained" else vars(model.policy.config.rtc_config))}

        def predict(i, *, case=None):
            case = cases[i % len(cases)] if case is None else case
            prefix = case["prefix"]
            prefix = None if prefix is None else prefix.numpy().copy()
            torch.manual_seed(2000 + i)
            torch.cuda.synchronize()
            return model.predict_rtc(case["observation"], prefix, case["delay"])

        # Include a no-prefix request before capture to exercise startup behaviour.
        initial = dict(cases[0], prefix=None)
        report["first_unguided_seconds"] = predict(0, case=initial)[2]
        report["warmup_seconds"] = [predict(i)[2] for i in range(args.warmup)]
        report["setup_memory"] = memory()
        torch.cuda.reset_peak_memory_stats()
        times, outputs, normalized, stages = [], [], [], []
        for i in range(args.iterations):
            actions, raw, seconds = predict(i)
            times.append(seconds * 1000)
            outputs.append(actions.copy())
            normalized.append(raw.copy())
            if args.profile:
                if args.rtc_mode == "trained" and args.backend != "eager":
                    stages.append(profiler.stage_times_ms(guided=False))
                else:
                    stages.append(profiler.stage_times_ms())
            if (i + 1) % 10 == 0:
                print(json.dumps({"backend": args.backend, "iteration": i + 1, "ms": times[-1]}), flush=True)
        report["latency_ms"] = stats(times)
        if args.profile:
            report["gpu_stages_ms"] = {name: stats([s[name] for s in stages]) for name in stages[0]}
        report["memory"] = memory()
        report["gpu_after"] = gpu_snapshot()
        if hasattr(model, "graph_predictor") and model.graph_predictor is not None:
            report["capture_seconds"] = model.graph_predictor.setup_seconds
            report["simplification"] = {**(getattr(model, "simplification", None) or {}),
                                        **(model.graph_predictor.simplification or {})}
        np.savez(args.output.with_suffix(".npz"), actions=np.stack(outputs), normalized=np.stack(normalized))
        if args.compare:
            reference_report = json.loads(args.compare.read_text())
            if reference_report["bundle_sha256"] != report["bundle_sha256"]:
                raise ValueError("Compared inputs differ")
            if reference_report["config"]["rtc"] != report["config"]["rtc"]:
                raise ValueError("Compared RTC settings differ; use matching blend steps")
            reference = np.load(args.compare.with_suffix(".npz"))
            report["comparison"] = {}
            for name, values in (("actions", outputs), ("normalized", normalized)):
                values = np.stack(values)
                delta = np.abs(values - reference[name])
                close = bool(np.allclose(values, reference[name], atol=1e-5, rtol=1e-4))
                report["comparison"][name] = {"allclose": close, "max_abs": float(delta.max()),
                    "mean_abs": float(delta.mean()), "max_abs_per_dimension": delta.max(axis=(0, 1)).tolist()}
            report["p50_speedup"] = reference_report["latency_ms"]["p50"] / report["latency_ms"]["p50"]
        report["status"] = ("NUMERICAL_DIFFERENCE" if args.compare and not all(
            value["allclose"] for value in report["comparison"].values()) else "PASS")
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k in ("status", "error", "latency_ms", "memory", "comparison", "p50_speedup")}), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
