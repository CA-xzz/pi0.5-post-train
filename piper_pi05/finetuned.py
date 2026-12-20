"""Load verified mixed LoRA/expert checkpoints and predict absolute joint actions."""
from pathlib import Path
import json
import time

import numpy as np
import torch

from pi05_train.data import sha256
from pi05_train.model import load_for_inference
from .rtc_control import DEFAULT_BLEND_STEPS, validate_rtc_settings

ROOT = Path(__file__).resolve().parents[1]


class PiperPolicy:
    def __init__(self, checkpoint, *, base_dir=None, rtc=False, rtc_mode=None,
                 backend="eager", rtc_blend_steps=DEFAULT_BLEND_STEPS, expected_fps=None):
        validate_rtc_settings(blend_steps=rtc_blend_steps)
        self.rtc_blend_steps = rtc_blend_steps
        self.rtc_mode = ("guided" if rtc else "off") if rtc_mode is None else rtc_mode
        if self.rtc_mode not in ("off", "guided", "trained") or (rtc and self.rtc_mode != "guided"):
            raise ValueError("Invalid or conflicting RTC mode")
        self.rtc = self.rtc_mode != "off"
        self.trained = self.rtc_mode == "trained"
        if backend not in ("eager", "cuda-graph", "cuda-graph-simplified"):
            raise ValueError("Unknown inference backend")
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not (self.checkpoint / "COMPLETE").is_file():
            raise ValueError(f"Missing COMPLETE marker in checkpoint: {self.checkpoint}")
        if expected_fps is not None:
            fps = json.loads((self.checkpoint / "experiment.json").read_text())["dataset"]["fps"]
            if fps != expected_fps:
                raise ValueError(f"Checkpoint uses {fps} Hz, deployment is configured for {expected_fps} Hz")
        manifest_path = self.checkpoint.parent / "transfer_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            for name, expected in manifest[self.checkpoint.name].items():
                p = self.checkpoint / name
                if p.stat().st_size != expected["bytes"] or sha256(p) != expected["sha256"]:
                    raise ValueError(f"Checkpoint integrity failed: {p}")
        torch.set_num_threads(4)
        self.policy, self.pre, self.post = load_for_inference(
            self.checkpoint, device="cuda:0", base_dir=base_dir or ROOT / "assets/pi05_base", low_memory=True)
        if self.policy.config.chunk_size != 50:
            raise ValueError("The RTC deployment currently requires a 50-step checkpoint")
        self.max_delay = getattr(self.policy, "rtc_training_max_delay", 0) if self.trained else rtc_blend_steps - 1
        if self.trained and not self.max_delay:
            raise ValueError("Trained mode requires a checkpoint with rtc_training_max_delay > 0")
        self.simplification = None
        if backend == "cuda-graph-simplified":
            from .graph_simplify import simplify_weights
            self.policy.to("cpu")
            torch.cuda.empty_cache()
            self.simplification = simplify_weights(self.policy)
            self.policy.to("cuda:0")
        if self.rtc_mode == "guided":
            from lerobot.policies.rtc.configuration_rtc import RTCConfig
            self.policy.config.rtc_config = RTCConfig(enabled=True, execution_horizon=rtc_blend_steps)
            self.policy.init_rtc_processor()
        self.backend = backend
        self.graph_predictor = None
        if backend in ("cuda-graph", "cuda-graph-simplified"):
            from .cuda_graph import CudaGraphActionPredictor
            self.graph_predictor = CudaGraphActionPredictor(self.policy, simplify=backend == "cuda-graph-simplified",
                                                              trained=self.trained)
        torch.cuda.synchronize()

    def predict(self, observation):
        actions, _, seconds = self.predict_rtc(observation)
        return actions, seconds

    def predict_rtc(self, observation, prev_chunk_left_over=None, inference_delay=None):
        started = time.perf_counter()
        if inference_delay is None:
            inference_delay = min(4, self.max_delay)
        kwargs = {}
        if prev_chunk_left_over is not None:
            if not self.rtc:
                raise ValueError("Previous action prefix requires RTC")
            prefix = np.asarray(prev_chunk_left_over, dtype=np.float32)
            if prefix.ndim != 2 or prefix.shape[1] != 7 or not len(prefix) or not np.isfinite(prefix).all():
                raise ValueError("RTC prefix must contain finite normalized 7D actions")
            if not self.trained and not 0 <= inference_delay < self.rtc_blend_steps:
                raise ValueError("RTC delay must be below the configured blend steps")
            kwargs = {"prev_chunk_left_over": torch.as_tensor(prefix, device="cuda:0"),
                      "inference_delay": inference_delay}
            if not self.trained:
                kwargs["execution_horizon"] = self.rtc_blend_steps
        # Guided RTC temporarily enables autograd. Trained RTC stays in no_grad.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            batch = self.pre(observation)
            if self.graph_predictor is None and not self.trained:
                normalized = self.policy.predict_action_chunk(batch, **kwargs)
            else:
                from lerobot.utils.constants import OBS_LANGUAGE_TOKENS
                tokens = batch[OBS_LANGUAGE_TOKENS]
                noise = self.policy.model.sample_noise(
                    (tokens.shape[0], self.policy.config.chunk_size, self.policy.config.max_action_dim),
                    tokens.device)
                if self.graph_predictor is None:
                    from pi05_train.trained_rtc import predict_trained
                    normalized = predict_trained(self.policy, batch, noise, **kwargs)
                else:
                    normalized = self.graph_predictor(batch, noise=noise, **kwargs)
            raw = normalized[0].float().cpu().numpy().copy()
            actions = self.post(normalized).float().cpu().numpy()[0]
        torch.cuda.synchronize()
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError("Expected finite absolute actions with shape [50,7]")
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite normalized RTC actions")
        return actions, raw, time.perf_counter() - started


OrangePolicy = PiperPolicy  # Historical benchmark and deployment entry points.


def make_observation(state, frames, task):
    return {"observation.state": torch.as_tensor(np.asarray(state).copy(), dtype=torch.float32),
            "task": task, **{
                "observation.images." + name: torch.from_numpy(frame.rgb.copy()).permute(2, 0, 1).float() / 255
                for name, frame in frames.items()}}
