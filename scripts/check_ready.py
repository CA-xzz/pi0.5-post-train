"""Check environment, dataset, CUDA and optional model loading; never train."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_train.data import load_config, path, prepare_data, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--load-model", action="store_true")
    args = parser.parse_args()
    cfg = load_config(path(args.config))
    path("reports").mkdir(parents=True, exist_ok=True)
    import torch
    from torch.utils.data import default_collate
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from transformers.models.siglip import check
    from pi05_train.model import build_policy, initialize_weights, make_processors

    report = {"versions": {n: importlib.metadata.version(n) for n in [
        "torch", "torchvision", "transformers", "lerobot", "peft", "datasets", "av"
    ]}, "cuda_available": torch.cuda.is_available(), "cuda_build": torch.version.cuda,
              "transformers_patch": check.check_whether_transformers_replace_is_installed_correctly(),
              "training_started": False, "model_forward_backward_run": False}
    if not report["cuda_available"] or not report["transformers_patch"]:
        raise RuntimeError("CUDA or the required Transformers patch is unavailable")
    torch.cuda.set_device(0)
    report["gpu"] = torch.cuda.get_device_name(0)
    report["bf16_supported"] = torch.cuda.is_bf16_supported()
    if not report["bf16_supported"]:
        raise RuntimeError("BF16 unsupported")
    # A small CUDA kernel checks driver/runtime compatibility without a model forward.
    x = torch.eye(4, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(x @ x, x)
    report["cuda_kernel_check"] = True
    weights = path(cfg["model"]["base_dir"]) / "model.safetensors"
    report["weights_bytes"] = weights.stat().st_size
    report["weights_sha256"] = sha256(weights)
    if report["weights_sha256"] != cfg["model"]["weights_sha256"]:
        raise ValueError("Base weight checksum mismatch")
    manifest, train, val = prepare_data(cfg)
    report.update(train_frames=len(train), validation_sample_frames=len(val),
                  dataset_sha256=manifest["dataset_sha256"])
    dataset = LeRobotDataset(cfg["dataset"]["repo_id"], root=path(cfg["dataset"]["root"]),
                            delta_timestamps={"action": [i / cfg["dataset"]["fps"] for i in range(cfg["model"]["chunk_size"])]},
                            video_backend="pyav")
    pre, post = make_processors(cfg, manifest["stats"], "cuda:0")
    samples = [dataset[train[0]], dataset[train[1]]]
    batch = default_collate(samples)
    processed = pre(batch)
    assert processed["action"].shape == (2, cfg["model"]["chunk_size"], 7)
    assert processed["action_is_pad"].shape == (2, cfg["model"]["chunk_size"])
    torch.testing.assert_close(post(processed["action"]), batch["action"], atol=1e-5, rtol=1e-5)
    if not all(torch.isfinite(v).all() for v in processed.values() if isinstance(v, torch.Tensor)):
        raise ValueError("Nonfinite data after preprocessing")
    report["dataset_decode_and_normalization"] = True
    report["processed_shapes"] = {k: list(v.shape) for k, v in processed.items() if isinstance(v, torch.Tensor)}
    if args.load_model:
        policy, groups, parameters = build_policy(cfg, "cuda:0")
        if "initial_checkpoint" in cfg["train"]:
            initialize_weights(policy, cfg, cfg["train"]["initial_checkpoint"])
        report["parameter_groups"] = parameters["group_numel"]
        report["adapter_module_count"] = len(parameters["vlm_adapter_modules"])
        report["model_loaded"] = True
        report["gpu_allocated_gib_after_loading"] = torch.cuda.memory_allocated() / 2**30
        report["all_optimizer_parameters_on_cuda"] = all(p.is_cuda for ps in groups.values() for p in ps)
        if not report["all_optimizer_parameters_on_cuda"]:
            raise RuntimeError("Optimizer parameter device mismatch")
        path("reports/parameter_readiness.json").write_text(json.dumps(parameters, indent=2) + "\n")
        del policy, groups
    else:
        report["model_loaded"] = False
    path("reports/runtime_readiness.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
