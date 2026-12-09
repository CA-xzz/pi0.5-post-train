"""Package Piper or RLinf weights with the absolute-action statistics used by OpenPI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

REVISION = "7a150695fb9a8b7750a316a408c0c9c7f76f8d47"
# RLinf's stock two-image, seven-axis pass-through preset. This is its normalization asset ID.
ASSET_ID = "physical-intelligence/libero"
PRESET = "pi05_libero"


def merge_piper(checkpoint, output, base_dir):
    import torch
    from peft.tuners.lora.layer import LoraLayer
    from .model import build_policy, load_trainable_weights

    if not (checkpoint / "COMPLETE").is_file():
        raise ValueError(f"Incomplete Piper checkpoint: {checkpoint}")
    config = json.loads((checkpoint / "experiment.json").read_text())
    if config["dataset"]["action_representation"] != "joint_absolute":
        raise ValueError("Expected an absolute joint policy")
    if base_dir:
        config["model"]["base_dir"] = str(Path(base_dir).resolve())
    policy, _, report = build_policy(config, device="cpu")
    load_trainable_weights(policy, checkpoint)
    network = policy.model
    adapters = [(name, layer) for name, layer in network.named_modules() if isinstance(layer, LoraLayer)]
    if len(adapters) != len(report["vlm_adapter_modules"]):
        raise ValueError("Incomplete language adapter set")
    for name, layer in adapters:
        layer.merge(safe_merge=True)
        parent, _, key = name.rpartition(".")
        setattr(network.get_submodule(parent), key, layer.get_base_layer())
    torch.save(network.state_dict(), output)


def verify_weights(checkpoint, openpi):
    """Match every tensor before RLinf's permissive checkpoint loader runs."""
    import torch
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import OpenPi0Config, OpenPi0ForCFGActionPrediction

    base = get_openpi_config(PRESET).model
    config = OpenPi0Config(**vars(base))
    for key, value in openpi.items():
        object.__setattr__(config, key, value)
    with torch.device("meta"):
        expected = OpenPi0ForCFGActionPrediction(config).state_dict()
    actual = torch.load(checkpoint / "model_state_dict/full_weights.pt", map_location="meta", mmap=True, weights_only=True)
    bad = sorted(set(actual) ^ set(expected))
    bad.extend(key for key in expected.keys() & actual.keys() if expected[key].shape != actual[key].shape)
    if bad:
        raise ValueError(f"RLinf policy tensor mismatch (first 10): {bad[:10]}")


def package(weights, run, output, base_dir=None):
    import yaml
    from .data import sha256

    weights, run, output = (Path(p).resolve() for p in (weights, run, output))
    if output.exists() or output.is_relative_to(weights):
        raise ValueError("Choose a new output directory outside the source weights")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "policy"
        stats = stage / ASSET_ID
        stats.mkdir(parents=True)
        shutil.copyfile(run / "norm_stats.json", stats / "norm_stats.json")
        full = stage / "model_state_dict/full_weights.pt"
        full.parent.mkdir()
        metadata = {"rlinf_revision": REVISION, "action_representation": "joint_absolute"}
        if (weights / "experiment.json").is_file():
            metadata["fps"] = json.loads((weights / "experiment.json").read_text())["dataset"]["fps"]
            merge_piper(weights, full, base_dir)
        else:
            saved = weights / "actor/model_state_dict/full_weights.pt"
            if saved.is_file():
                cfg = yaml.safe_load((run / "cfg.yaml").read_text())
                log = run / cfg["runner"]["logger"]["experiment_name"]
                if not weights.is_relative_to(log / "checkpoints"):
                    raise ValueError("Select the CFG checkpoint belonging to this run")
                # Exports before the FPS field was added only supported 10 Hz.
                catalog = json.loads((run / "round.json").read_text())
                metadata["fps"] = catalog.get("fps", 10)
                metadata["openpi"] = cfg["actor"]["model"]["openpi"]
                shutil.copyfile(saved, full)
            elif (weights / "piper_rlinf.json").is_file():
                previous = json.loads((weights / "piper_rlinf.json").read_text())
                if previous["rlinf_revision"] != REVISION:
                    raise ValueError("RLinf revision mismatch")
                metadata["fps"] = previous["fps"]
                shutil.copyfile(weights / "model_state_dict/full_weights.pt", full)
            else:
                raise ValueError("Expected a Piper checkpoint, an RLinf global_step directory or an exported policy")
        metadata["weights_sha256"] = sha256(full)
        metadata["norm_stats_sha256"] = sha256(stats / "norm_stats.json")
        (stage / "piper_rlinf.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage.rename(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base-dir")
    args = p.parse_args()
    package(args.weights, args.run_dir, args.output, args.base_dir)


if __name__ == "__main__":
    main()
