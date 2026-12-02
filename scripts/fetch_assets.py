"""Fetch the pinned base checkpoint only; never instantiate or train the model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_train.data import load_config, path, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/train.json")
    args = p.parse_args()
    cfg = load_config(path(args.config))["model"]
    folder = path(cfg["base_dir"])
    existing = folder / "model.safetensors"
    local_valid = existing.is_file() and sha256(existing) == cfg["weights_sha256"]
    if not local_valid:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=cfg["repo_id"], revision=cfg["revision"], local_dir=folder,
                          allow_patterns=["model.safetensors", "config.json"])
    actual = sha256(folder / "model.safetensors")
    if actual != cfg["weights_sha256"]:
        raise ValueError("Downloaded checkpoint checksum mismatch")
    if not path(cfg["tokenizer_file"]).is_file():
        from urllib.request import urlopen
        tokenizer = path(cfg["tokenizer_file"])
        tokenizer.parent.mkdir(parents=True, exist_ok=True)
        with urlopen("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model", timeout=60) as response:
            tokenizer.write_bytes(response.read())
    print(json.dumps({"weights_sha256": actual, "status": "assets_ready", "training_started": False,
                      "source": "verified_local" if local_valid else "huggingface"}))


if __name__ == "__main__":
    main()
