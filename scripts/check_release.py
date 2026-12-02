#!/usr/bin/env python3
"""Check tracked and unignored files for non-source artifacts and credentials."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {
    "datasets", "data", "assets", "models", "weights", "checkpoints", "outputs",
    "reports", "results", "runs", "logs", "wandb", "image_showcase", "video_showcase",
    "__pycache__", ".build", "build", "dist", ".wheelhouse", "vendor",
}
EXCLUDED_SUFFIXES = {
    ".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".onnx", ".engine", ".model",
    ".parquet", ".arrow", ".npy", ".npz", ".h5", ".hdf5", ".jsonl", ".log",
    ".mp4", ".avi", ".mov", ".webm", ".png", ".jpg", ".jpeg", ".gif", ".so",
    ".pyc", ".pyo", ".tar", ".gz", ".zip", ".pem", ".key",
}
SECRETS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{32,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def main():
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    files = sorted({Path(p) for p in output.decode().split("\0") if p})
    failures, size = [], 0
    for relative in files:
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"Missing file: {relative}")
            continue
        if (EXCLUDED_DIRS.intersection(relative.parts)
                or any(p.startswith(".venv") or p.endswith(".raw") for p in relative.parts)
                or relative.suffix.lower() in EXCLUDED_SUFFIXES
                or relative.name.startswith(".env")
                or (relative.name.startswith("start_pose") and relative.suffix == ".json")):
            failures.append(f"Non-source artifact: {relative}")
        data = path.read_bytes()
        size += len(data)
        if path.is_symlink() or b"\0" in data or len(data) > 1024 * 1024:
            failures.append(f"Binary, symlink or oversized file: {relative}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            failures.append(f"Non-UTF-8 file: {relative}")
            continue
        if any(pattern.search(text) for pattern in SECRETS):
            failures.append(f"Possible credential: {relative}")
        if re.search(r"file:///(?:home|Users|tmp)/", text):
            failures.append(f"Machine-local dependency: {relative}")
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"Checked {len(files)} source/configuration/documentation files ({size / 1024:.1f} KiB)")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
