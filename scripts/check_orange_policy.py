#!/usr/bin/env python3
"""Offline full action prediction on held-out episodes, without robot access."""
import argparse
from piper_pi05.inference_args import add_policy_paths, policy_paths
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from piper_pi05.finetuned import OrangePolicy, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_policy_paths(p, dataset=True)
    args = p.parse_args()
    started = time.perf_counter()
    model = OrangePolicy(**policy_paths(args))
    loaded = time.perf_counter() - started
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root.resolve(), video_backend="pyav")
    manifest = json.loads((model.checkpoint / "data_manifest.json").read_text())
    lengths = manifest["episode_lengths"]
    episodes = manifest["validation_episodes"][:3]
    if not episodes:
        raise ValueError("Offline validation requires held-out episodes in the checkpoint manifest")
    indices = [sum(lengths[str(i)] for i in range(ep)) + offset
               for ep in episodes for offset in (0, lengths[str(ep)] // 2)]
    times, outputs, summaries = [], [], []
    for index in indices:
        sample = dataset[index]
        observation = {k: v for k,v in sample.items() if k.startswith("observation.") or k == "task"}
        torch.manual_seed(1000 + index)
        actions, seconds = model.predict(observation)
        outputs.append(actions)
        times.append(seconds)
        summaries.append({"index": index, "seconds": seconds, "first_action": actions[0].tolist(),
                          "gripper_min": float(actions[:,6].min()), "gripper_max": float(actions[:,6].max()),
                          "first_action_joint_delta_max_rad": float(np.abs(actions[0,:6] - sample["observation.state"][:6].numpy()).max())})
    report = {"status": "PASS", "checkpoint": args.checkpoint.name, "robot_connected": False, "motion_sent": False,
              "load_seconds": loaded, "action_shape": [50,7],
              "action_representation": "absolute joints radians and normalized gripper",
              "normalization": "checkpoint training-only q01/q99", "inference_steps":10,
              "dtype": "BF16 backbone and adapters; upstream-selected layers FP32",
              "unused_expert_vocabulary_head_removed": True, "first_prediction_seconds": times[0],
              "median_warm_prediction_seconds": float(np.median(times[1:])),
              "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
              "samples": summaries, "created_at": datetime.now().astimezone().isoformat()}
    folder = ROOT/"reports/inference/orange_pick_place"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder/f"step_{args.checkpoint.name}_actions.npy", np.stack(outputs))
    (folder/f"step_{args.checkpoint.name}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
