#!/usr/bin/env python3
"""Exercise real RTC prefix guidance on validation data, without hardware."""
import argparse
from piper_pi05.inference_args import add_policy_paths, policy_paths
import json
from datetime import datetime

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from piper_pi05.finetuned import OrangePolicy, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtc-blend-steps", type=int, default=20)
    add_policy_paths(parser, dataset=True)
    parser.add_argument("--rtc-mode", choices=("guided", "trained"), default="guided")
    parser.add_argument("--backend", choices=("eager", "cuda-graph", "cuda-graph-simplified"), default="eager")
    parser.add_argument("--delay", type=int)
    args = parser.parse_args()
    model = OrangePolicy(**policy_paths(args), rtc_mode=args.rtc_mode, backend=args.backend,
                         rtc_blend_steps=args.rtc_blend_steps)
    delay = args.delay if args.delay is not None else min(4, model.max_delay)
    if not 0 <= delay <= min(model.max_delay, 45):
        parser.error("Delay outside the supported prefix range")
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root.resolve(), video_backend="pyav")
    manifest = json.loads((model.checkpoint/"data_manifest.json").read_text())
    lengths = manifest["episode_lengths"]
    samples = []
    for ep in manifest["validation_episodes"][:3]:
        start = sum(lengths[str(i)] for i in range(ep))
        prefix = None
        for offset in range(0, min(16, lengths[str(ep)]), 5):
            sample = dataset[start+offset]
            observation = {k:v for k,v in sample.items() if k.startswith("observation.") or k == "task"}
            torch.manual_seed(1000+start+offset)
            actions, normalized, seconds = model.predict_rtc(observation, prefix, delay)
            difference = None
            if prefix is not None:
                torch.manual_seed(1000+start+offset)
                _, unguided, _ = model.predict_rtc(observation)
                offset_start = delay if model.trained else 0
                if model.trained:
                    np.testing.assert_array_equal(normalized[:delay], prefix[:delay])
                difference = float(np.max(np.abs(normalized[offset_start:] - unguided[offset_start:])))
                if model.trained and delay == 0:
                    np.testing.assert_allclose(normalized, unguided, rtol=1e-4, atol=1e-5)
                elif difference <= 1e-6:
                    raise AssertionError("RTC guidance had no effect")
            samples.append({"episode":ep,"offset":offset,"guided":prefix is not None,
                            "seconds":seconds,"guidance_max_normalized_difference":difference,
                            "action_shape":list(actions.shape),"finite":bool(np.isfinite(actions).all())})
            prefix = normalized[5:].copy()
    if not any(s["guided"] for s in samples):
        raise ValueError("RTC validation requires a held-out episode with more than five frames")
    guided_times = [s["seconds"] for s in samples if s["guided"]]
    report = {"status":"PASS","checkpoint":args.checkpoint.name,"rtc":True,"robot_connected":False,
              "rtc_mode":args.rtc_mode, "backend":args.backend, "delay":delay,
              "rtc_blend_steps":None if model.trained else args.rtc_blend_steps,
              "motion_commands":0,"guided_predictions":len(guided_times),
              "median_guided_seconds":float(np.median(guided_times)),
              "max_guided_seconds":float(max(guided_times)),
              "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
              "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
              "created_at":datetime.now().astimezone().isoformat(),"samples":samples}
    tag = f"{args.rtc_mode}_{args.backend}_d{delay}"
    if not model.trained:
        tag += f"_blend{args.rtc_blend_steps}"
    out = ROOT/f"reports/inference/orange_pick_place/rtc_{model.checkpoint.name}_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
