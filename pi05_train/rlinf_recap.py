"""Launch the pinned upstream RECAP programs on a Piper export."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .rlinf_checkpoint import ASSET_ID, PRESET, REVISION, verify_weights

RECIPE = Path("examples/offline_rl")
PROCESS = RECIPE / "advantage_labeling/recap/process"
DEFAULT_ADVANTAGE_LOOKAHEAD = 25
STAGES = {
    "returns": ("recap_compute_returns", PROCESS / "compute_returns.py"),
    "value": ("recap_value_model_sft", RECIPE / "advantage_labeling/recap/train_value.py"),
    "advantages": ("recap_compute_advantages", PROCESS / "compute_advantages.py"),
    "cfg": ("cfg_rl_openpi", RECIPE / "policy_optimization/cfg_rl/train_cfg.py"),
}


def upstream():
    root = Path(os.environ["RLINF_ROOT"]).expanduser().resolve()
    sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if sha != REVISION:
        raise ValueError(f"Expected RLinf {REVISION}, found {sha}")
    return root


def settings(args, root, run):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    catalog = json.loads((run / "round.json").read_text())
    os.environ["REPO_PATH"] = str(root)
    with initialize_config_dir(config_dir=str(root / RECIPE / "config"), version_base="1.1"):
        overrides = args.override
        if args.stage == "advantages":
            overrides = [f"data.advantage_lookahead_step={DEFAULT_ADVANTAGE_LOOKAHEAD}", *overrides]
        cfg = compose(config_name=STAGES[args.stage][0], overrides=overrides)
    paths = {}
    for split in ("train", "eval", "score"):
        if split in catalog:
            paths[split] = [
                {"dataset_path": str((run / row["directory"]).resolve()), "type": row["type"],
                 "weight": 1.0, "robot_type": "libero"}
                for row in catalog[split]
            ]
    cfg.data.train_data_paths = paths.get("score", paths["train"]) if args.stage == "advantages" else paths["train"]
    if args.stage in ("returns", "value"):
        cfg.data.eval_data_paths = paths["eval"]
        cfg.data.tag = "piper"
    if args.stage in ("value", "advantages"):
        returns = OmegaConf.load(run / "returns.yaml")
        if any(item.split("=", 1)[0] == "data.gamma" for item in args.override) and cfg.data.gamma != returns.data.gamma:
            raise ValueError("Use the same data.gamma as the returns stage")
        cfg.data.gamma = returns.data.gamma
        if not args.siglip or not args.gemma:
            raise ValueError("Value training and advantage inference require --siglip and --gemma")
        model = cfg.actor.model if args.stage == "value" else cfg.advantage.model
        model.siglip_path = str(Path(args.siglip).resolve(strict=True))
        model.gemma3_path = model.tokenizer_path = str(Path(args.gemma).resolve(strict=True))
    if args.stage == "advantages":
        if not args.value_checkpoint:
            raise ValueError("Specify the trained critic with --value-checkpoint")
        critic_dir = Path(args.value_checkpoint).resolve(strict=True)
        if not (critic_dir / "full_weights.pt").is_file():
            raise ValueError("Expected the critic actor/model_state_dict directory containing full_weights.pt")
        cfg.advantage.value_checkpoint = str(critic_dir)
        cfg.advantage.returns_tag = cfg.advantage.tag = "piper"
        # The same critic architecture, assets, and discount must be used for scoring.
        trained = OmegaConf.load(run / "value.yaml")
        if not critic_dir.is_relative_to(run / trained.runner.logger.experiment_name / "checkpoints"):
            raise ValueError("Select the trained critic from this round's value checkpoints")
        score_overrides = {item.split("=", 1)[0].lstrip("+") for item in args.override}
        for key in ("critic_expert_variant", "num_bins", "v_min", "v_max", "siglip_path", "gemma3_path"):
            if ("score" in paths and key not in ("siglip_path", "gemma3_path")
                    and f"advantage.model.{key}" not in score_overrides):
                cfg.advantage.model[key] = trained.actor.model[key]
            if trained.actor.model[key] != cfg.advantage.model[key]:
                raise ValueError(f"Value configuration differs at {key}")
        if "score" in paths and "data.model_type" not in score_overrides:
            cfg.data.model_type = trained.data.model_type
        if cfg.data.model_type != trained.data.model_type:
            raise ValueError("Advantage scoring must use the critic's data.model_type")
        for key in ("return_min", "return_max"):
            if key in cfg.data and cfg.data[key] != trained.data.get(key):
                raise ValueError(f"Advantage scoring must use the critic's data.{key}")
            if key in trained.data:
                OmegaConf.update(cfg.data, key, trained.data[key], force_add=True)
    if args.stage in ("value", "cfg"):
        cfg.runner.logger.log_path = str(run)
        cfg.runner.logger.experiment_name = args.stage
        if args.stage == "value" and not paths["eval"]:
            cfg.runner.val_check_interval = -1
    if args.stage == "cfg":
        if not args.policy_checkpoint:
            raise ValueError("Specify a prepared policy with --policy-checkpoint")
        checkpoint = Path(args.policy_checkpoint).resolve()
        if (checkpoint / ASSET_ID / "norm_stats.json").read_bytes() != (run / "norm_stats.json").read_bytes():
            raise ValueError("Policy normalization differs from the training export")
        cfg.actor.model.model_path = str(checkpoint)
        cfg.actor.model.openpi.config_name = PRESET
        if (run / "crossfit").exists():
            from .crossfit_recap import verify_labels
            verify_labels(run, catalog)
            cfg.data.advantage_tag = "piper_oof"
        else:
            cfg.data.advantage_tag = "piper"
        if cfg.actor.model.openpi.action_env_dim != 7 or not 5 <= cfg.actor.model.openpi.action_chunk <= 10:
            raise ValueError("The Piper interface requires 5 to 10 steps of 7 absolute joint/gripper actions")
    return cfg


@contextmanager
def run_lock(run):
    with (run / ".rlinf.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def launch(stage, root, run, content, nproc=1):
    filename = run / f"{stage}.yaml"
    if filename.exists() and filename.read_text() != content:
        raise ValueError(f"Configuration changed for {stage}; use a new run directory")
    prefix = [sys.executable]
    if nproc != 1:
        if stage != "advantages" or nproc < 1:
            raise ValueError("--nproc applies to multi-GPU advantage scoring")
        prefix += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nproc}"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))
    with TemporaryDirectory(dir=run) as temp:
        pending = Path(temp) / filename.name
        pending.write_text(content)
        subprocess.run([*prefix, str(root / STAGES[stage][1]), "--config-path", temp,
                        "--config-name", stage, "hydra.job.chdir=False"], cwd=run, env=env, check=True)
        pending.replace(filename)


def main():
    from omegaconf import OmegaConf

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--siglip")
    p.add_argument("--gemma")
    p.add_argument("--value-checkpoint")
    p.add_argument("--policy-checkpoint")
    p.add_argument("--nproc", type=int, default=1, help="Advantage scoring processes on this node")
    p.add_argument("--override", action="append", default=[], help="One upstream Hydra override; repeat as needed")
    p.add_argument("--show-config", action="store_true")
    args = p.parse_args()
    root, run = upstream(), args.run_dir.resolve()
    with run_lock(run):
        cfg = settings(args, root, run)
        content = OmegaConf.to_yaml(cfg, resolve=True)
        if args.show_config:
            print(content)
            return
        if args.stage == "cfg":
            sys.path.insert(0, str(root))
            verify_weights(Path(cfg.actor.model.model_path), cfg.actor.model.openpi)
        launch(args.stage, root, run, content, args.nproc)


if __name__ == "__main__":
    main()
