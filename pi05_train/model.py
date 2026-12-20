"""Strict base loading, VLM-only LoRA injection and shared train/inference transforms."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import GemmaTokenizer

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import (
    AddBatchDimensionProcessorStep, DeviceProcessorStep, NormalizerProcessorStep,
    PolicyProcessorPipeline, TokenizerProcessorStep, UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from .data import path, rtc_max_delay, sha256


def parameter_group(name):
    if ".paligemma." in name and ".language_model." in name and ".lora_" in name:
        return "vlm_lora"
    if name.startswith("model.paligemma_with_expert.gemma_expert.model."):
        return "expert"
    if any(name.startswith("model." + p + ".") for p in [
        "action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"
    ]):
        return "expert"
    return None


def make_policy_config(config):
    m = config["model"]
    return PI05Config(
        input_features={
            **{key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256))
               for key in config["dataset"]["image_keys"]},
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        device="cpu", dtype="bfloat16", freeze_vision_encoder=True, train_expert_only=False,
        chunk_size=m["chunk_size"], n_action_steps=m["n_action_steps"],
        max_state_dim=m["max_state_dim"], max_action_dim=m["max_action_dim"],
        tokenizer_max_length=m["tokenizer_max_length"], num_inference_steps=m["num_inference_steps"],
        gradient_checkpointing=m["gradient_checkpointing"], compile_model=False,
        empty_cameras=0, push_to_hub=False,
    )


def load_base(policy, filename):
    """Load tensor by tensor; never fall back to random initialization."""
    expected = policy.state_dict()
    loaded = set()
    with torch.no_grad(), safe_open(filename, framework="pt", device="cpu") as source:
        for key in source.keys():
            fixed = policy._fix_pytorch_state_dict_keys({key: source.get_tensor(key)}, policy.config)
            if not fixed:
                raise ValueError(f"Unexpectedly dropped base weight: {key}")
            for name, value in fixed.items():
                name = name if name.startswith("model.") else "model." + name
                if name not in expected or expected[name].shape != value.shape:
                    raise ValueError(f"Base checkpoint shape/key mismatch: {name}")
                if name in loaded:
                    raise ValueError(f"Duplicate remapped weight: {name}")
                expected[name].copy_(value)
                loaded.add(name)
    def storage(t):
        return (t.data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.dtype)
    loaded_storages = {storage(expected[n]) for n in loaded}
    missing = [n for n in expected if n not in loaded and storage(expected[n]) not in loaded_storages]
    if missing:
        raise ValueError(f"Missing base weights: {missing}")


def build_policy(config, device="cuda"):
    weights = path(config["model"]["base_dir"]) / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}; run scripts/fetch_assets.py before training")
    if sha256(weights) != config["model"]["weights_sha256"]:
        raise ValueError("Base weight SHA256 mismatch")
    policy = PI05Policy(make_policy_config(config))
    load_base(policy, str(weights))
    policy.rtc_training_max_delay = rtc_max_delay(config["model"])
    if policy.rtc_training_max_delay:
        from .trained_rtc import enable_action_times
        enable_action_times(policy.model)
    language = policy.model.paligemma_with_expert.paligemma.language_model
    lora = config["lora"]
    targets = [name for name, module in language.named_modules()
               if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in lora["target_modules"]]
    expected_targets = len(language.layers) * len(lora["target_modules"])
    if len(targets) != expected_targets:
        raise ValueError(f"Unexpected VLM adapter target count: {len(targets)} != {expected_targets}")
    inject_adapter_in_model(LoraConfig(
        r=lora["rank"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=targets, bias="none", init_lora_weights=True,
    ), language)
    groups = {"vlm_lora": [], "expert": []}
    report = {"trainable_parameters": {}, "frozen_parameters": 0,
              "vlm_adapter_modules": targets,
              "unused_expert_vocabulary_head": "frozen; PI05 invokes gemma_expert.model directly"}
    for name, param in policy.named_parameters():
        group = parameter_group(name)
        param.requires_grad_(group is not None)
        if group:
            # Keep optimizer parameters/states FP32; frozen backbone is BF16.
            param.data = param.data.float()
            groups[group].append(param)
            report["trainable_parameters"][name] = param.numel()
        else:
            report["frozen_parameters"] += param.numel()
    for name, parameters in groups.items():
        if not parameters:
            raise ValueError(f"Empty trainable group: {name}")
    report["group_numel"] = {g: sum(p.numel() for p in ps) for g, ps in groups.items()}
    if any(p.requires_grad for p in policy.model.paligemma_with_expert.paligemma.vision_tower.parameters()):
        raise ValueError("Vision encoder must stay frozen")
    if any(not p.requires_grad for p in policy.model.paligemma_with_expert.gemma_expert.model.parameters()):
        raise ValueError("Action expert transformer must be fully trainable")
    policy.to(device)
    policy.config.device = str(device)
    # Device conversion may replace Parameter objects; construct optimizer groups afterwards.
    groups = {g: [p for n, p in policy.named_parameters() if parameter_group(n) == g]
              for g in ("vlm_lora", "expert")}
    return policy, groups, report


def make_processors(config, stats, device):
    cfg = make_policy_config(config)
    tokenizer = GemmaTokenizer(
        vocab_file=str(path(config["model"]["tokenizer_file"])),
        add_bos_token=True, add_eos_token=False, padding_side="right",
    )
    pre = PolicyProcessorPipeline(steps=[
        AddBatchDimensionProcessorStep(),
        NormalizerProcessorStep(features={**cfg.input_features, **cfg.output_features},
                                norm_map=cfg.normalization_mapping, stats=stats),
        Pi05PrepareStateTokenizerProcessorStep(max_state_dim=cfg.max_state_dim),
        TokenizerProcessorStep(tokenizer=tokenizer, max_length=cfg.tokenizer_max_length,
                               padding_side="right", padding="max_length"),
        DeviceProcessorStep(device=str(device)),
    ])
    post = PolicyProcessorPipeline(steps=[
        UnnormalizerProcessorStep(features=cfg.output_features, norm_map=cfg.normalization_mapping, stats=stats),
        DeviceProcessorStep(device="cpu"),
    ], to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
    return pre, post


def flow_loss(policy, batch):
    """Supervise valid, uncommitted seven-dimensional actions."""
    images, image_masks = policy._preprocess_images(batch)
    inputs = (images, image_masks, batch[OBS_LANGUAGE_TOKENS],
              batch[OBS_LANGUAGE_ATTENTION_MASK], policy.prepare_action(batch))
    valid = ~batch["action_is_pad"].bool()
    if getattr(policy, "rtc_training_max_delay", 0):
        from .trained_rtc import conditioned_losses, sample_prefix
        prefix = sample_prefix(valid, policy.rtc_training_max_delay)
        losses = conditioned_losses(policy.model, *inputs, prefix)
        valid = valid & ~prefix
    else:
        losses = policy.model.forward(*inputs)
    losses = losses[:, :, :7].float()
    per_frame = losses.mean(-1)
    count = valid.sum()
    if count.item() == 0:
        raise ValueError("Batch contains no valid action targets")
    numerator = (per_frame * valid).sum()
    return numerator / count, numerator.detach(), count.detach()


def load_trainable_weights(policy, checkpoint):
    weights = load_file(str(Path(checkpoint) / "trainable.safetensors"))
    wanted = {name for name, p in policy.named_parameters() if p.requires_grad}
    if set(weights) != wanted:
        raise ValueError("Checkpoint does not contain exactly the expected adapters and full expert")
    result = policy.load_state_dict(weights, strict=False)
    if result.unexpected_keys or set(result.missing_keys) & wanted:
        raise ValueError("Trainable checkpoint load failed")


def initialize_weights(policy, config, checkpoint):
    """Start a new round with policy weights only. The optimizer starts at step zero."""
    checkpoint = path(checkpoint)
    source = json.loads((checkpoint / "experiment.json").read_text())
    for section, keys in (("model", ("weights_sha256", "max_action_dim", "max_state_dim", "chunk_size")),
                          ("dataset", ("image_keys", "action_representation", "fps"))):
        for key in keys:
            if source[section][key] != config[section][key]:
                raise ValueError(f"Incompatible initial checkpoint: {section}.{key}")
    if source["lora"] != config["lora"]:
        raise ValueError("Incompatible LoRA configuration in the initial checkpoint")
    if sha256(checkpoint / "tokenizer.model") != sha256(path(config["model"]["tokenizer_file"])):
        raise ValueError("Incompatible tokenizer in the initial checkpoint")
    load_trainable_weights(policy, checkpoint)


class UnusedExpertHead(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise RuntimeError("PI05 unexpectedly invoked the unused expert vocabulary head")


def load_for_inference(checkpoint, device="cuda", base_dir=None, low_memory=False):
    """No robot connection. Caller supplies observations to pre/policy/post."""
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "experiment.json").read_text())
    manifest = json.loads((checkpoint / "data_manifest.json").read_text())
    config["model"]["tokenizer_file"] = str(checkpoint.resolve() / "tokenizer.model")
    config["model"]["gradient_checkpointing"] = False
    if base_dir:
        config["model"]["base_dir"] = str(Path(base_dir).resolve())
    policy, groups, _ = build_policy(config, "cpu" if low_memory else device)
    load_trainable_weights(policy, checkpoint)
    policy.eval().requires_grad_(False)
    if low_memory:
        # Drop references before removing the unused vocabulary head. Keep the
        # original checkpoint files unchanged; selected norm/vision layers remain FP32.
        del groups
        backbone = policy.model.paligemma_with_expert
        backbone.gemma_expert.lm_head = UnusedExpertHead()
        backbone.to_bfloat16_for_selected_params("bfloat16")
        policy.to(device)
        policy.config.device = str(device)
    pre, post = make_processors(config, manifest["stats"], device)
    if "recap" in config:
        from .recap import ConditionedProcessor
        pre = ConditionedProcessor(pre)
    return policy, pre, post
