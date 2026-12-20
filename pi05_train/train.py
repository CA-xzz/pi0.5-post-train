"""Single-GPU trainer. Training requires an explicit --execute argument."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

from .data import load_config, path, prepare_data, StepBatchSampler


def lr_multiplier(step, settings):
    if step < settings["warmup_steps"]:
        return (step + 1) / settings["warmup_steps"]
    fraction = (step - settings["warmup_steps"]) / max(1, settings["steps"] - settings["warmup_steps"] - 1)
    return settings["min_lr_ratio"] + (1 - settings["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * fraction))


def save_checkpoint(out, step, policy, optimizer, config, manifest, best, report, runtime_state=None):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    target = out / "checkpoints" / f"step_{step:06d}"
    staging = target.with_name(target.name + ".partial")
    staging.mkdir(parents=True, exist_ok=False)
    # Clone breaks any shared storage and ensures the checkpoint owns its tensors.
    save_file({n: p.detach().cpu().contiguous().clone() for n, p in policy.named_parameters() if p.requires_grad},
              str(staging / "trainable.safetensors"))
    for filename, value in [("experiment.json", config), ("data_manifest.json", manifest),
                            ("parameter_report.json", report)]:
        (staging / filename).write_text(json.dumps(value, indent=2) + "\n")
    shutil.copy2(path(config["model"]["tokenizer_file"]), staging / "tokenizer.model")
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "best_validation": best,
                "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if runtime_state is None else [],
                "distributed": runtime_state},
               staging / "training_state.pt")
    (staging / "COMPLETE").write_text(f"{step}\n")
    staging.rename(target)
    (out / "last_checkpoint.txt").write_text(str(target.resolve()) + "\n")
    return target


def validate(policy, loader, pre, repeats, seed):
    import torch
    from .model import flow_loss
    # Fixed flow noise makes validation checkpoints comparable without changing training RNG.
    devices = [torch.cuda.current_device()]
    total, count = 0.0, 0
    policy.eval()
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        for _ in range(repeats):
            for batch in loader:
                prepared = pre(batch)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, numerator, valid = flow_loss(policy, prepared)
                total += numerator.item()
                count += valid.item()
    policy.train()
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--execute", action="store_true", help="Explicitly start training")
    args = parser.parse_args()
    config = load_config(path(args.config))
    if not args.execute:
        print(json.dumps({"status": "NOT_STARTED", "config": config,
                          "next": "Add --execute only when training is authorized"}, indent=2))
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This configuration is single GPU; do not launch with torchrun")
    import importlib.metadata
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from .model import build_policy, flow_loss, initialize_weights, load_trainable_weights, make_processors, parameter_group

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    torch.cuda.set_device(0)  # Select the physical GPU using CUDA_VISIBLE_DEVICES.
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    t = config["train"]
    out = path(t["output_dir"])
    if args.resume:
        checkpoint = args.resume.resolve()
        if not (checkpoint / "COMPLETE").is_file():
            raise ValueError("Cannot resume an incomplete checkpoint")
        if checkpoint.parent.parent != out.resolve():
            raise ValueError("Resume checkpoint must belong to this output directory")
        saved = json.loads((checkpoint / "experiment.json").read_text())
        if saved != config:
            raise ValueError("Resume requires exactly the saved experiment configuration")
    elif out.exists():
        raise FileExistsError(f"Output already exists: {out}; use --resume or a new output_dir")

    manifest, train_indices, val_indices = prepare_data(config)
    if args.resume:
        previous = json.loads((checkpoint / "data_manifest.json").read_text())
        if previous != manifest:
            raise ValueError("Data, split or normalization changed since checkpoint")
    # No random model fallback; this completes before allocating an output directory.
    policy, groups, report = build_policy(config, "cuda:0")
    if not args.resume and "initial_checkpoint" in t:
        initialize_weights(policy, config, t["initial_checkpoint"])
    pre, _ = make_processors(config, manifest["stats"], "cuda:0")
    optimizer = torch.optim.AdamW([
        {"params": groups["vlm_lora"], "lr": t["vlm_lora_lr"], "name": "vlm_lora", "base_lr": t["vlm_lora_lr"]},
        {"params": groups["expert"], "lr": t["expert_lr"], "name": "expert", "base_lr": t["expert_lr"]},
    ], betas=tuple(t["betas"]), eps=t["eps"], weight_decay=t["weight_decay"])
    start_step, best = 0, math.inf
    resume_state = None
    if args.resume:
        load_trainable_weights(policy, checkpoint)
        # Load only your own trusted checkpoints: this file contains Python RNG state.
        resume_state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(resume_state["optimizer"])
        start_step, best = resume_state["step"], resume_state["best_validation"]
        if start_step >= t["steps"]:
            raise ValueError("This run is already complete")

    dataset = LeRobotDataset(config["dataset"]["repo_id"], root=path(config["dataset"]["root"]),
                            delta_timestamps={"action": [i / config["dataset"]["fps"]
                                                         for i in range(config["model"]["chunk_size"])]},
                            video_backend="pyav")
    accumulation = t["gradient_accumulation_steps"]
    loader_options = dict(num_workers=t["num_workers"], pin_memory=True,
                          generator=torch.Generator().manual_seed(config["seed"] + 1))
    if t["num_workers"]:
        loader_options.update(multiprocessing_context="spawn", persistent_workers=True)
    loader = DataLoader(dataset, batch_sampler=StepBatchSampler(train_indices, t["batch_size"],
                        start_step * accumulation, t["steps"] * accumulation, config["seed"]), **loader_options)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=t["batch_size"], shuffle=False,
                           **{**loader_options, "generator": torch.Generator().manual_seed(config["seed"] + 2)}) if val_indices else None
    out.mkdir(parents=True, exist_ok=bool(args.resume))
    for name, value in [("experiment.json", config), ("data_manifest.json", manifest), ("parameter_report.json", report)]:
        (out / name).write_text(json.dumps(value, indent=2) + "\n")
    versions = {n: importlib.metadata.version(n) for n in ["torch", "lerobot", "transformers", "peft", "datasets"]}
    (out / "environment.json").write_text(json.dumps(versions, indent=2) + "\n")
    print(json.dumps({"groups": report["group_numel"], "train_episodes": manifest["train_episodes"],
                      "validation_episodes": manifest["validation_episodes"],
                      "effective_batch": t["batch_size"] * accumulation}, indent=2), flush=True)
    iterator = iter(loader)
    if resume_state:
        random.setstate(resume_state["rng_python"])
        np.random.set_state(resume_state["rng_numpy"])
        torch.set_rng_state(resume_state["rng_torch"])
        torch.cuda.set_rng_state_all(resume_state["rng_cuda"])
    policy.train()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    for step in range(start_step, t["steps"]):
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(accumulation):
            prepared = pre(next(iterator))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = flow_loss(policy, prepared)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss at step {step + 1}")
            (loss / accumulation).backward()
            loss_value += loss.detach().item() / accumulation
        if step == start_step:
            gradients = {}
            for group in groups:
                present = [p for n, p in policy.named_parameters() if parameter_group(n) == group and p.grad is not None]
                magnitude = sum(p.grad.detach().float().abs().sum().item() for p in present)
                if not present or not math.isfinite(magnitude) or magnitude <= 0:
                    raise RuntimeError(f"No finite nonzero gradients reached {group}")
                gradients[group] = {"tensors_with_gradient": len(present), "absolute_gradient_sum": magnitude}
            (out / f"gradient_check_step_{step + 1:06d}.json").write_text(json.dumps(gradients, indent=2))
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, t["grad_clip_norm"], error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_multiplier(step, t)
        optimizer.step()
        current = step + 1
        metrics = {"step": current, "train_flow_loss": loss_value, "grad_norm": grad_norm.item(),
                   "lr": {g["name"]: g["lr"] for g in optimizer.param_groups},
                   "step_seconds": time.monotonic() - started,
                   "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30}
        improved = False
        if val_loader and (current % t["validate_every"] == 0 or current == t["steps"]):
            score = validate(policy, val_loader, pre, t["validation_noise_repeats"], config["seed"] + 100)
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation loss")
            metrics["validation_flow_loss"] = score
            improved = score < best
            best = min(best, score)
        if current % t["log_every"] == 0 or "validation_flow_loss" in metrics or current == 1:
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
        if current % t["save_every"] == 0 or current == t["steps"] or improved:
            saved = save_checkpoint(out, current, policy, optimizer, config, manifest, best, report)
            if improved:
                (out / "best_checkpoint.txt").write_text(str(saved.resolve()) + "\n")
                (out / "lowest_validation_loss_checkpoint.txt").write_text(str(saved.resolve()) + "\n")
    (out / "TRAINING_COMPLETE").write_text(str(t["steps"]) + "\n")


if __name__ == "__main__":
    main()
