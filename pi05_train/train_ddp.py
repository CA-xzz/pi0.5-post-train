"""DDP training with identical global sample batches and rank-local resume RNG."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from .data import load_config, path, prepare_data, StepBatchSampler
from .model import build_policy, flow_loss, initialize_weights, load_trainable_weights, make_processors, parameter_group
from .train import lr_multiplier, save_checkpoint


class RankBatchSampler:
    """Partition the original serial microbatches across ranks without overlap."""
    def __init__(self, indices, batch_size, start_step, stop_step, accumulation, seed, rank, world):
        self.indices, self.batch_size, self.seed = indices, batch_size, seed
        self.start, self.stop = start_step * accumulation, stop_step * accumulation
        self.rank, self.world = rank, world

    def __iter__(self):
        for local_microstep in range(self.start, self.stop):
            serial_microstep = local_microstep * self.world + self.rank
            yield next(iter(StepBatchSampler(self.indices, self.batch_size,
                            serial_microstep, serial_microstep + 1, self.seed)))

    def __len__(self):
        return self.stop - self.start


class LossModule(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, batch):
        return flow_loss(self.policy, batch)[0]


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def check_synchronization(policy, device, world):
    digest = hashlib.sha256()
    for name, p in policy.named_parameters():
        if p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    hashes = [None] * world
    dist.all_gather_object(hashes, digest.hexdigest())
    if len(set(hashes)) != 1:
        raise RuntimeError(f"Trainable weights differ across ranks: {hashes}")
    return {"all_ranks_identical": True, "sha256": hashes[0], "world_size": world}


def validate_distributed(policy, loader, pre, repeats, seed, rank, device):
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    policy.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed(seed + rank)
        for _ in range(repeats):
            for batch in loader:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, numerator, count = flow_loss(policy, pre(batch))
                totals[0] += numerator
                totals[1] += count
    dist.all_reduce(totals)
    policy.train()
    return (totals[0] / totals[1]).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_ddp.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int, help="Save and stop at this absolute step for a smoke test")
    args = parser.parse_args()
    config = load_config(path(args.config))
    if not args.execute:
        print(json.dumps({"status": "NOT_STARTED", "config": config}, indent=2))
        return
    rank, world, local_rank = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    t = config["train"]
    if world != t["world_size"]:
        raise ValueError("Launch world size differs from experiment")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15), device_id=device)
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed(config["seed"])
    out = path(t["output_dir"])
    checkpoint = args.resume.resolve() if args.resume else None
    if checkpoint:
        if not (checkpoint / "COMPLETE").is_file() or checkpoint.parent.parent != out.resolve():
            raise ValueError("Resume requires a complete checkpoint from this output directory")
        if json.loads((checkpoint / "experiment.json").read_text()) != config:
            raise ValueError("Resume configuration changed")
    elif out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    payload = [prepare_data(config) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    manifest, train_indices, val_indices = payload[0]
    if checkpoint and json.loads((checkpoint / "data_manifest.json").read_text()) != manifest:
        raise ValueError("Resume dataset or normalization changed")
    policy, groups, report = build_policy(config, device)
    if not checkpoint and "initial_checkpoint" in t:
        initialize_weights(policy, config, t["initial_checkpoint"])
    optimizer = torch.optim.AdamW([
        {"params": groups[g], "lr": lr, "base_lr": lr, "name": g}
        for g, lr in [("vlm_lora", t["vlm_lora_lr"]), ("expert", t["expert_lr"])]
    ], betas=tuple(t["betas"]), eps=t["eps"], weight_decay=t["weight_decay"])
    start_step, best, state = 0, math.inf, None
    if checkpoint:
        load_trainable_weights(policy, checkpoint)
        state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=False)
        if state["distributed"]["world_size"] != world:
            raise ValueError("Resume world size changed")
        optimizer.load_state_dict(state["optimizer"])
        start_step, best = state["step"], state["best_validation"]
    stop = min(t["steps"], args.stop_after or t["steps"])
    if stop <= start_step:
        raise ValueError("Stop step must exceed the resume step")
    # A few final-prefix LoRA tensors are unused by the action loss. Non-reentrant
    # activation checkpointing is compatible with unused-parameter detection.
    ddp = DDP(LossModule(policy), device_ids=[local_rank], output_device=local_rank,
              broadcast_buffers=False, find_unused_parameters=True, gradient_as_bucket_view=True)
    pre, _ = make_processors(config, manifest["stats"], device)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(config["dataset"]["repo_id"], root=path(config["dataset"]["root"]),
                            delta_timestamps={"action": [i / config["dataset"]["fps"]
                                              for i in range(config["model"]["chunk_size"])]},
                            video_backend="pyav")
    accumulation = t["gradient_accumulation_steps"]
    options = dict(num_workers=t["num_workers"], pin_memory=True)
    if t["num_workers"]:
        options.update(multiprocessing_context="spawn", persistent_workers=True)
    loader = DataLoader(dataset, batch_sampler=RankBatchSampler(train_indices, t["batch_size"],
                        start_step, stop, accumulation, config["seed"], rank, world),
                        generator=torch.Generator().manual_seed(config["seed"] + rank + 1), **options)
    val_loader = DataLoader(Subset(dataset, val_indices[rank::world]), batch_size=t["batch_size"],
                            shuffle=False, generator=torch.Generator().manual_seed(config["seed"] + rank + 101),
                            **options) if val_indices else None
    if rank == 0:
        out.mkdir(parents=True, exist_ok=bool(checkpoint))
        (out / "TRAINING_PAUSED").unlink(missing_ok=True)
        for name, value in [("experiment.json", config), ("data_manifest.json", manifest),
                            ("parameter_report.json", report)]:
            (out / name).write_text(json.dumps(value, indent=2) + "\n")
        import importlib.metadata
        versions = {n: importlib.metadata.version(n) for n in ["torch", "lerobot", "transformers", "peft", "datasets"]}
        (out / "environment.json").write_text(json.dumps(versions, indent=2) + "\n")
        print(json.dumps({"world_size": world, "groups": report["group_numel"],
                          "effective_batch": world * t["batch_size"] * accumulation,
                          "start_step": start_step, "stop_step": stop}), flush=True)
    dist.barrier()
    iterator = iter(loader)
    if state:
        restore_rng(state["distributed"]["rng_by_rank"][rank])
        del state
    else:
        random.seed(config["seed"] + rank)
        np.random.seed(config["seed"] + rank)
        torch.manual_seed(config["seed"] + rank)
        torch.cuda.manual_seed(config["seed"] + rank)
    requests = {"save": False, "stop": False}
    def request_stop(signum, frame):
        requests["save"] = True
        requests["stop"] = signum != signal.SIGUSR1
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    policy.train()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    last_saved = None
    for step in range(start_step, stop):
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss_value = torch.zeros((), device=device)
        for micro in range(accumulation):
            sync = nullcontext() if micro == accumulation - 1 else ddp.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = ddp(pre(next(iterator)))
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite loss rank {rank}, step {step + 1}")
                (loss / accumulation).backward()
                loss_value += loss.detach() / accumulation
        if step == start_step:
            gradients = {}
            for group in groups:
                present = [p for n, p in policy.named_parameters() if parameter_group(n) == group and p.grad is not None]
                magnitude = sum(p.grad.detach().float().abs().sum().item() for p in present)
                if not present or not math.isfinite(magnitude) or magnitude <= 0:
                    raise RuntimeError(f"Missing valid gradients: rank {rank}, {group}")
                gradients[group] = {"tensors_with_gradient": len(present), "absolute_gradient_sum": magnitude}
            (out / f"gradient_check_rank{rank}_step{step + 1:06d}.json").write_text(json.dumps(gradients, indent=2))
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, t["grad_clip_norm"], error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_multiplier(step, t)
        optimizer.step()
        dist.all_reduce(loss_value)
        torch.cuda.synchronize(device)
        timings = torch.tensor([time.monotonic() - started], device=device)
        dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        current = step + 1
        control = torch.tensor([int(requests["save"]), int(requests["stop"])], device=device)
        dist.all_reduce(control, op=dist.ReduceOp.MAX)
        requested_save, requested_stop = map(bool, control.tolist())
        metrics = {"step": current, "train_flow_loss": loss_value.item() / world,
                   "grad_norm": grad_norm.item(), "lr": {g["name"]: g["lr"] for g in optimizer.param_groups},
                   "step_seconds": timings.item(), "world_size": world,
                   "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30}
        improved = False
        if val_loader is not None and (current % t["validate_every"] == 0 or current == stop):
            score = validate_distributed(policy, val_loader, pre, t["validation_noise_repeats"],
                                         config["seed"] + 100, rank, device)
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation loss")
            metrics["validation_flow_loss"] = score
            improved, best = score < best, min(best, score)
        if rank == 0 and (current % t["log_every"] == 0 or "validation_flow_loss" in metrics or current == start_step + 1):
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
        if current == start_step + 1 or current % t["save_every"] == 0 or current == stop or improved or requested_save:
            if current == start_step + 1 or current == stop:
                synchronization = check_synchronization(policy, device, world)
                if rank == 0:
                    (out / f"synchronization_step_{current:06d}.json").write_text(json.dumps(synchronization, indent=2))
            rngs = [None] * world
            dist.all_gather_object(rngs, rng_state())
            if rank == 0:
                last_saved = save_checkpoint(out, current, policy, optimizer, config, manifest, best, report,
                                             {"world_size": world, "rng_by_rank": rngs})
                if improved:
                    for name in ("best_checkpoint.txt", "lowest_validation_loss_checkpoint.txt"):
                        (out / name).write_text(str(last_saved.resolve()) + "\n")
            dist.barrier()
            requests["save"] = False
        if requested_stop:
            break
    if rank == 0:
        marker = "TRAINING_COMPLETE" if current == t["steps"] else "TRAINING_PAUSED"
        (out / marker).write_text(str(current) + "\n")
        print(json.dumps({"status": marker, "step": current, "checkpoint": str(last_saved)}), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
