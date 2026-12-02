"""Check metadata/Parquet files and compute split statistics; no model or GPU use."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi05_train.data import load_config, path, prepare_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/train.json")
    p.add_argument("--output", help="Defaults to a separate report when filtering is enabled")
    args = p.parse_args()
    cfg = load_config(path(args.config))
    manifest, train, val = prepare_data(cfg)
    default_output = ("reports/data_manifest_filtered.json" if cfg["dataset"].get("outlier_filter")
                      else "reports/data_manifest.json")
    output = path(args.output or default_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"train_episodes": manifest["train_episodes"],
                      "validation_episodes": manifest["validation_episodes"],
                      "training_window_starts": len(train), "validation_sample_frames": len(val),
                      "normalization_frames": manifest["stats"]["action"]["count"][0],
                      "rejected_frames": len(manifest.get("outlier_filter", {}).get("rejected_frame_indices", [])),
                      "dataset_sha256": manifest["dataset_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
