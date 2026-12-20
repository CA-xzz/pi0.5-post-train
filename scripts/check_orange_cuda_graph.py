#!/usr/bin/env python3
"""Check full-policy graph replay across changing RTC inputs, without hardware."""
import argparse
from piper_pi05.inference_args import add_policy_paths, policy_paths
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import traceback

import numpy as np
import torch
from piper_pi05.finetuned import OrangePolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    add_policy_paths(p, dataset=False)
    p.add_argument("--rtc-mode", choices=("guided", "trained"), default="guided")
    args = p.parse_args()
    if args.output.exists():
        p.error("Report already exists")
    report = {"status": "RUNNING", "checkpoint": args.checkpoint.name, "robot_connected": False, "motion_commands": 0,
              "created_at": datetime.now().astimezone().isoformat(), "cases": []}
    report["rtc_mode"] = args.rtc_mode
    try:
        bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
        cases = bundle["cases"]
        model = OrangePolicy(**policy_paths(args), rtc_mode=args.rtc_mode, backend="cuda-graph")
        from pi05_train.data import sha256
        if bundle["checkpoint_sha256"] != sha256(model.checkpoint / "trainable.safetensors"):
            raise ValueError("Bundle checkpoint mismatch")
        graph = model.graph_predictor
        # Match the deployment: CUDA/model loading on main, capture/replay on one worker.
        def verify():
            references = []
            for i, (length, delay) in enumerate(((None, 4), (45, 4), (43, 2), (7, 9), (1, 0), (45, 9), (None, 4))):
                case = cases[i % len(cases)]
                observation = dict(case["observation"])
                if i == 5:
                    observation["task"] = "Use an alternative task instruction"
                    observation["observation.state"] = observation["observation.state"].clone() + 0.01
                prefix = None if length is None else case["prefix"][:length].numpy().copy()
                if model.trained and prefix is not None:
                    delay = min(model.max_delay if i == 5 else delay, model.max_delay, len(prefix))
                seed = 8000 + i
                torch.manual_seed(seed)
                model.graph_predictor = None
                try:
                    eager, raw_eager, _ = model.predict_rtc(observation, prefix, delay)
                finally:
                    model.graph_predictor = graph
                references.append((i, length, delay, observation, prefix, seed, eager.copy(), raw_eager.copy()))
            # Eager activations and a graph-private pool do not fit concurrently
            # on this 8 GB GPU. Keep reference outputs on CPU before capture.
            for i, length, delay, observation, prefix, seed, eager, raw_eager in references + references[:3]:
                torch.manual_seed(seed)
                actual, raw_actual, seconds = model.predict_rtc(observation, prefix, delay)
                delta = np.abs(actual - eager)
                raw_delta = np.abs(raw_actual - raw_eager)
                close = bool(np.allclose(actual, eager, atol=1e-5, rtol=1e-4)
                             and np.allclose(raw_actual, raw_eager, atol=1e-5, rtol=1e-4))
                report["cases"].append({"prefix_length": length, "delay": delay, "allclose": close,
                    "max_abs": float(delta.max()), "normalized_max_abs": float(raw_delta.max()), "seconds": seconds})
                if not close:
                    raise ValueError(f"Mismatch in RTC variant {i}")
            report["capture_seconds"] = graph.setup_seconds
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(verify).result()
        report["status"] = "PASS"
    except Exception as error:
        report.update(status="FAILED", error=str(error), traceback=traceback.format_exc())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
