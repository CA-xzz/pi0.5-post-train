"""Run local or served policies during Piper collection with human takeover."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from .types import HardwareError


class PolicyRollout:
    def __init__(self, checkpoint, predict, fps, action_steps):
        self.checkpoint = str(checkpoint)
        self.predict = predict
        self.fps, self.action_steps = fps, action_steps
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rollout-policy")
        self.future = None
        self.generation = 0
        self.chunk = None

    @classmethod
    def load(cls, checkpoint, base_dir, config, task):
        import torch
        from pi05_train.model import load_for_inference
        from .finetuned import make_observation

        checkpoint = Path(checkpoint).expanduser().resolve()
        if not (checkpoint / "COMPLETE").is_file():
            raise ValueError(f"Expected a complete policy checkpoint: {checkpoint}")
        timing = json.loads((checkpoint / "experiment.json").read_text())["dataset"]["fps"]
        if timing != config["fps"]:
            raise ValueError("Collection and policy frame rates differ")
        policy, pre, post = load_for_inference(checkpoint, device="cuda:0", base_dir=base_dir, low_memory=True)

        def predict(state, frames, instruction):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                batch = pre(make_observation(state, frames, instruction))
                actions = post(policy.predict_action_chunk(batch))
                return actions[0].float().cpu().numpy()

        return cls.warm(checkpoint, predict, config, task, policy.config.n_action_steps)

    @classmethod
    def from_server(cls, url, config, task):
        from .rlinf_client import RLinfClient, observation
        client = RLinfClient(url, config["fps"])

        def predict(state, frames, instruction):
            return client.predict(observation(state, frames, instruction))[0]

        return cls.warm(client.checkpoint, predict, config, task, action_steps=5)

    @classmethod
    def warm(cls, checkpoint, predict, config, task, action_steps):
        rollout = cls(checkpoint, predict, config["fps"], action_steps)
        width, height = config["camera_output_size"]
        frames = {k: SimpleNamespace(rgb=np.zeros((height, width, 3), np.uint8)) for k in config["cameras"]}
        try:
            rollout.worker.submit(predict, np.zeros(7, np.float32), frames, task).result()
        except BaseException:
            rollout.close()
            raise
        return rollout

    def reset(self):
        self.generation += 1
        self.chunk = None
        if self.future is not None and self.future.cancel():
            self.future = None

    def desired(self, state, frames, task):
        now = time.monotonic()
        if self.future is not None:
            if now - self.requested > 1 and self.request_generation == self.generation:
                raise HardwareError("Policy inference exceeded one second")
            if self.future.done():
                future, self.future = self.future, None
                if self.request_generation == self.generation:
                    try:
                        actions = np.asarray(future.result())
                    except Exception as exc:
                        raise HardwareError(f"Policy prediction failed: {exc}") from exc
                    if (actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < self.action_steps
                            or not np.isfinite(actions).all()):
                        raise HardwareError("Invalid policy action chunk")
                    self.chunk, self.received = actions[:self.action_steps], now
        if self.chunk is not None:
            index = int((now - self.received) * self.fps)
            if index < len(self.chunk):
                return self.chunk[index]
            self.chunk = None
        if self.future is None:
            self.requested, self.request_generation = now, self.generation
            self.future = self.worker.submit(self.predict, state.copy(), frames, task)
        return None

    def close(self):
        self.reset()
        self.worker.shutdown(wait=True, cancel_futures=True)
