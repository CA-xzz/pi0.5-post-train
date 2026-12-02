"""Shared paths for offline checks, benchmarks and local deployment."""
from pathlib import Path


def add_policy_paths(parser, *, dataset=False):
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Mixed LoRA/expert checkpoint directory, at any training step")
    parser.add_argument("--base-dir", type=Path, help="Base model directory; default assets/pi05_base")
    if dataset:
        parser.add_argument("--dataset-root", type=Path, default=Path("datasets/piper_joint_absolute"))
        parser.add_argument("--repo-id", default="local/piper_joint_absolute")


def policy_paths(args):
    return {"checkpoint": args.checkpoint, "base_dir": args.base_dir}
