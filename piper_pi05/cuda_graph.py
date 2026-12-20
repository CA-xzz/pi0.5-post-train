"""CUDA Graph replay of the deployed PI05 predictor, including RTC guidance.

Only tensor storage is made static. RTCProcessor.denoise_step stays unchanged;
its CPU-generated prefix weights are supplied through a refreshed CUDA buffer.
Use one inference worker. Tokenization and postprocessing remain outside capture.
"""
from __future__ import annotations

import time
import math

import torch
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


class _BufferedRTCProcessor(RTCProcessor):
    def __init__(self, source, weights):
        super().__init__(source.rtc_config)
        self.weights = weights

    def get_prefix_weights(self, start, end, total):
        return self.weights


class CudaGraphActionPredictor:
    def __init__(self, policy, warmup=3, simplify=False, trained=False):
        if warmup < 1:
            raise ValueError("Graph warmup must be positive")
        if policy.training or any(p.requires_grad for p in policy.parameters()):
            raise ValueError("CUDA graph requires an eval, frozen inference policy")
        rtc = getattr(policy.config, "rtc_config", None)
        self.rtc = rtc is not None and rtc.enabled
        self.trained = trained
        if trained and (self.rtc or not getattr(policy, "rtc_training_max_delay", 0)):
            raise ValueError("Trained RTC requires an RTC-trained policy without guided RTC")
        if self.rtc and rtc.debug:
            raise ValueError("Disable RTC debug tracking for CUDA Graph")
        self.policy = policy
        self.simplify = simplify
        self.simplification = None
        self.profile = False
        self.warmup = warmup
        self.graph = None
        self.setup_seconds = None
        self.failed = False

    @staticmethod
    def _signature(tensor):
        return (tuple(tensor.shape), tensor.dtype, tensor.device)

    def _inputs(self, batch, noise, prefix, delay, horizon):
        keys = list(self.policy.config.image_features) + [OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK]
        tensors = {key: batch[key] for key in keys if key in batch}
        if OBS_LANGUAGE_TOKENS not in tensors or OBS_LANGUAGE_ATTENTION_MASK not in tensors:
            raise ValueError("Missing language tokens or attention mask")
        if not any(key in tensors for key in self.policy.config.image_features):
            raise ValueError("Missing all image inputs")
        tensors["__noise"] = noise
        if self.trained:
            from pi05_train.trained_rtc import prefix_inputs
            tensors["__rtc_prefix"], tensors["__rtc_mask"] = prefix_inputs(
                noise, prefix, delay, self.policy.rtc_training_max_delay)
        elif self.rtc:
            if noise.shape[0] != 1:
                raise ValueError("RTC graph supports batch size 1")
            padded = torch.zeros_like(noise[0])
            weights = torch.zeros(noise.shape[1], device=noise.device, dtype=torch.float32)
            if prefix is not None:
                if prefix.ndim != 2 or prefix.shape[0] > noise.shape[1] or prefix.shape[1] > noise.shape[2]:
                    raise ValueError("Unexpected RTC prefix shape")
                padded[:prefix.shape[0], :prefix.shape[1]].copy_(prefix)
                effective_horizon = min(horizon, prefix.shape[0])
                weights.copy_(self.policy.model.rtc_processor.get_prefix_weights(
                    delay, effective_horizon, noise.shape[1]))
            tensors["__rtc_prefix"] = padded
            tensors["__rtc_weights"] = weights
        elif prefix is not None:
            raise ValueError("Previous action prefix requires RTC")
        for key, value in tensors.items():
            if not isinstance(value, torch.Tensor) or not value.is_cuda:
                raise ValueError(f"CUDA tensor required: {key}")
        if len({value.device for value in tensors.values()}) != 1:
            raise ValueError("All graph inputs must be on one CUDA device")
        return tensors

    def _forward(self):
        batch = {key: value for key, value in self.static.items() if not key.startswith("__")}
        if hasattr(self.policy.model if hasattr(self.policy, "model") else None, "paligemma_with_expert"):
            return self._pi05_forward(batch)
        kwargs = {"noise": self.static["__noise"]}
        if self.rtc and self.guided:
            # The original processor uses delay/horizon only to build weights.
            # Their actual values are reflected in __rtc_weights every call.
            kwargs.update(prev_chunk_left_over=self.static["__rtc_prefix"],
                          inference_delay=0, execution_horizon=self.policy.config.rtc_config.execution_horizon)
        return self.policy.predict_action_chunk(batch, **kwargs)

    def _prepare_pi05(self):
        model = self.policy.model
        noise = self.static["__noise"]
        self.dt = -1.0 / model.config.num_inference_steps
        self.times = [1.0 + i * self.dt for i in range(model.config.num_inference_steps)]
        self.time_tensors = [torch.tensor(t, dtype=torch.float32, device=noise.device).expand(noise.shape[0])
                             for t in self.times]
        if self.trained:
            # Include t=0 in the cache. The prefix mask changes on each replay.
            from pi05_train.trained_rtc import time_embeddings
            times = noise.new_tensor([*self.times, 0.0])
            self.time_conditions = time_embeddings(model, times).split(1)
        else:
            self.time_conditions = []
            for timestep in self.time_tensors:
                _, self.suffix_pad, self.suffix_att, condition = model.embed_suffix(noise, timestep)
                self.time_conditions.append(condition)
        if self.simplify:
            from .graph_simplify import prepare_constants
            max_position = (len(self.policy.config.image_features) * 256
                            + self.policy.config.tokenizer_max_length + self.policy.config.chunk_size)
            self.simplification = prepare_constants(self.policy, self.time_conditions, max_position)
        model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

    def _graph_suffix(self, noisy_actions, timestep):
        # PI05 time MLP and suffix masks depend only on the fixed denoising step.
        return (self.policy.model.action_in_proj(noisy_actions), self.suffix_pad,
                self.suffix_att, self.time_conditions[self.step])

    def _pi05_forward(self, batch):
        self._mark(0)
        model = self.policy.model
        backbone = model.paligemma_with_expert
        images, masks = self.policy._preprocess_images(batch)
        embeddings, padding = [], []
        for image, mask in zip(images, masks):
            embedded = backbone.embed_image(image)
            embeddings.append(embedded)
            padding.append(mask[:, None].expand(embedded.shape[:2]))
        self._mark(1)
        language = backbone.embed_language_tokens(batch[OBS_LANGUAGE_TOKENS])
        embeddings.append(language * math.sqrt(language.shape[-1]))
        padding.append(batch[OBS_LANGUAGE_ATTENTION_MASK])
        prefix = torch.cat(embeddings, dim=1)
        prefix_pad = torch.cat(padding, dim=1)
        attention = make_att_2d_masks(prefix_pad, torch.zeros_like(prefix_pad))
        _, cache = backbone.forward(
            attention_mask=model._prepare_attention_masks_4d(attention),
            position_ids=torch.cumsum(prefix_pad, dim=1) - 1,
            past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
        self._mark(2)
        x = self.static["__noise"]
        if self.trained:
            from pi05_train.trained_rtc import denoise
            output = denoise(model, prefix_pad, cache, x, self.static["__rtc_prefix"],
                             self.static["__rtc_mask"], self.time_conditions)
            self._mark(3)
            return output
        for self.step, (time_value, timestep) in enumerate(zip(self.times, self.time_tensors)):
            def denoise(value):
                return model.denoise_step(prefix_pad, cache, value, timestep)
            if self.rtc and self.guided:
                velocity = model.rtc_processor.denoise_step(
                    x_t=x, prev_chunk_left_over=self.static["__rtc_prefix"],
                    inference_delay=0, time=time_value, original_denoise_step_partial=denoise,
                    execution_horizon=model.config.rtc_config.execution_horizon)
            else:
                velocity = denoise(x)
            x = x + self.dt * velocity
        self._mark(3)
        return x[:, :, :self.policy.config.output_features["action"].shape[0]]

    def _mark(self, index):
        if self.profile:
            self.events[self.guided][index].record()

    def stage_times_ms(self, guided=True):
        events = self.events[guided]
        return {name: events[i].elapsed_time(events[i+1]) for i, name in enumerate(
            ("vision_and_image_resize", "language_prefill", "action_denoising_rtc"))}

    def _capture(self, tensors):
        started = time.perf_counter()
        self.static = {key: value.clone() for key, value in tensors.items()}
        self.signature = {key: self._signature(value) for key, value in tensors.items()}
        self.device = next(iter(tensors.values())).device
        self.stream = torch.cuda.Stream(device=self.device)
        if self.profile:
            self.events = {guided: [torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)]
                           for guided in ((False, True) if self.rtc else (False,))}
        current = torch.cuda.current_stream(self.device)
        original_rtc = self.policy.model.rtc_processor if self.rtc else None
        pi05 = hasattr(self.policy.model if hasattr(self.policy, "model") else None, "paligemma_with_expert")
        original_suffix = self.policy.model.embed_suffix if pi05 else None
        try:
            if pi05:
                self._prepare_pi05()
                if not self.trained:
                    self.policy.model.embed_suffix = self._graph_suffix
            if self.rtc:
                self.policy.model.rtc_processor = _BufferedRTCProcessor(original_rtc, self.static["__rtc_weights"])
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                for self.guided in ((False, True) if self.rtc else (False,)):
                    for _ in range(self.warmup):
                        self._forward()
            self.stream.synchronize()
            torch.cuda.empty_cache()
            self.graphs, self.outputs = {}, {}
            pool = torch.cuda.graph_pool_handle()
            # Both paths are independent, use the same static inputs, and are
            # replayed serially. Returned outputs are cloned before the next
            # replay, so temporary storage can be shared between these graphs.
            for self.guided in ((False, True) if self.rtc else (False,)):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                    self.outputs[self.guided] = self._forward()
                self.graphs[self.guided] = graph
            current.wait_stream(self.stream)
            self.graph = graph
            torch.cuda.synchronize(self.device)
        finally:
            if pi05 and not self.trained:
                self.policy.model.embed_suffix = original_suffix
            if self.rtc:
                self.policy.model.rtc_processor = original_rtc
        self.setup_seconds = time.perf_counter() - started

    @torch.no_grad()
    def __call__(self, batch, *, noise, prev_chunk_left_over=None, inference_delay=4, execution_horizon=None):
        if self.failed:
            raise RuntimeError("Previous graph failure; restart the inference process")
        if execution_horizon is None:
            execution_horizon = self.policy.config.rtc_config.execution_horizon if self.rtc else 10
        tensors = self._inputs(batch, noise, prev_chunk_left_over, inference_delay, execution_horizon)
        with torch.cuda.device(noise.device), torch.autocast("cuda", dtype=torch.bfloat16):
            if self.graph is None:
                try:
                    self._capture(tensors)
                except Exception:
                    self.failed = True
                    raise
            signature = {key: self._signature(value) for key, value in tensors.items()}
            if signature != self.signature:
                raise ValueError("Graph input keys, shapes, dtypes or devices changed; restart to recapture")
            for key, value in tensors.items():
                self.static[key].copy_(value)
            guided = self.rtc and prev_chunk_left_over is not None
            self.graphs[guided].replay()
            return self.outputs[guided].clone()
