"""Export Piper LeRobot v3 trajectories for RLinf's two-camera OpenPI loaders."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .data import dataset_fingerprint
from .recap import read_outcomes


CAMERAS = {"image": "observation.images.image", "wrist_image": "observation.images.image2"}
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def append_json(path, obj):
    with path.open("a") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def encode_image(tensor):
    import torch

    rgb = tensor.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return {"bytes": buf.getvalue(), "path": None}


def numeric_stats(values):
    return {k: v.tolist() for k, v in {
        "mean": values.mean(0), "std": values.std(0), "min": values.min(0),
        "max": values.max(0), "count": np.array([len(values)])}.items()}


class ExportGroup:
    """One complete v2.1 dataset. Each parquet contains exactly one trajectory."""
    def __init__(self, folder, info):
        self.folder = folder
        self.fps = info["fps"]
        self.meta = folder / "meta"
        self.meta.mkdir(parents=True)
        self.tasks = {}
        self.frames = self.episodes = 0
        self.features = {}
        fields = []
        image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        for key, source in CAMERAS.items():
            shape = info["features"][source]["shape"]
            self.features[key] = {"dtype": "image", "shape": shape, "names": ["height", "width", "channels"]}
            fields.append((key, image_type))
        for key in ("state", "actions", "timestamp", "episode_index", "frame_index", "task_index",
                    "index", "is_success", "is_human_intervention"):
            if key in ("state", "actions"):
                dtype, size, arrow = "float32", 7, pa.list_(pa.float32(), 7)
            elif key.startswith("is_"):
                dtype, size, arrow = "bool", 1, pa.bool_()
            elif key == "timestamp":
                dtype, size, arrow = "float32", 1, pa.float32()
            else:
                dtype, size, arrow = "int64", 1, pa.int64()
            self.features[key] = {"dtype": dtype, "shape": [size], "names": None}
            fields.append((key, arrow))
        self.schema = pa.schema(fields)

    def add(self, dataset, offset, length, source_id, success, intervals, provenance):
        ep = self.episodes
        filename = self.folder / DATA_PATH.format(episode_chunk=ep // 1000, episode_index=ep)
        filename.parent.mkdir(exist_ok=True, parents=True)
        flags = np.zeros(length, bool)
        for start, stop in intervals:
            flags[start:stop] = True
        states = np.empty((length, 7), dtype=np.float32)
        actions = np.empty_like(states)
        task = None
        with pq.ParquetWriter(filename, self.schema) as writer:
            rows = []
            for t in range(length):
                item = dataset[offset + t]
                if (int(item["episode_index"]), int(item["frame_index"])) != (source_id, t):
                    raise ValueError(f"Episode/frame mismatch at source row {offset + t}")
                if t == 0:
                    task = item["task"]
                    if not isinstance(task, str) or not task.strip():
                        raise ValueError(f"Missing task for episode {source_id}")
                    if task not in self.tasks:
                        self.tasks[task] = len(self.tasks)
                        append_json(self.meta / "tasks.jsonl", {"task_index": self.tasks[task], "task": task})
                if item["task"] != task:
                    raise ValueError(f"Multiple tasks in episode {source_id}")
                states[t] = item["observation.state"].numpy()
                actions[t] = item["action"].numpy()
                row = {key: encode_image(item[source]) for key, source in CAMERAS.items()}
                rows.append(dict(row, state=states[t], actions=actions[t], timestamp=t / self.fps,
                                 episode_index=ep, frame_index=t, task_index=self.tasks[task], index=self.frames+t,
                                 is_success=success, is_human_intervention=bool(flags[t])))
                if len(rows) == 32 or t + 1 == length:
                    writer.write_table(pa.Table.from_pylist(rows, schema=self.schema))
                    rows.clear()
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError(f"Non-finite motion in episode {source_id}")
        append_json(self.meta / "episodes.jsonl", {"episode_index": ep, "tasks": [task], "length": length})
        append_json(self.meta / "episodes_stats.jsonl", {"episode_index": ep, "stats": {
            "state": numeric_stats(states), "actions": numeric_stats(actions)}})
        append_json(self.meta / "piper_episodes.jsonl", dict(episode_index=ep, source_episode_index=source_id,
                    success=success, interventions=intervals, policy_checkpoint=provenance))
        self.episodes += 1
        self.frames += length
        return states, actions

    def finish(self):
        dump(self.meta / "info.json", dict(codebase_version="v2.1", robot_type="piper", fps=self.fps,
             chunks_size=1000, total_chunks=(self.episodes + 999) // 1000, total_videos=0,
             total_frames=self.frames, total_tasks=len(self.tasks), total_episodes=self.episodes,
             splits={"train": f"0:{self.episodes}"}, data_path=DATA_PATH, video_path=None, features=self.features))


def configure(root, run, *, validation=(), successful_demos=False, annotations=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root, run = Path(root).resolve(), Path(run).resolve()
    if run.exists() or run.is_relative_to(root):
        raise ValueError("Choose a new run directory outside the dataset")
    info = json.loads((root / "meta/info.json").read_text())
    meta = json.loads((root / "meta/piper.json").read_text())
    if type(info["fps"]) is not int or info["fps"] <= 0:
        raise ValueError("Expected a positive integer dataset FPS")
    if meta["action_representation"] != "joint_absolute" or meta["use_relative_actions"]:
        raise ValueError("Expected the Piper absolute joint-action interface")
    ds = LeRobotDataset(root.name, root=root, video_backend="pyav")
    lengths = {ep: int(row["length"]) for ep, row in enumerate(ds.meta.episodes)}
    if (any(length < 1 for length in lengths.values()) or sum(lengths.values()) != len(ds)
            or info["total_episodes"] != len(lengths)):
        raise ValueError("Dataset episode metadata does not match frame count")
    held = set(validation)
    if not held <= lengths.keys() or held == lengths.keys():
        raise ValueError("Invalid validation episodes or empty training set")
    records = meta.get("recap_episodes", [])
    by_id = {r["episode_index"]: r for r in records}
    digest, _ = dataset_fingerprint(root)
    manifest = dict(episode_lengths=lengths, dataset_sha256=digest, recap_episodes=records)
    if successful_demos and any(not r["success"] or r.get("interventions") or r.get("policy_checkpoint") for r in records):
        raise ValueError("--successful-demos conflicts with recorded rollouts or corrections")
    source = ({"file": annotations} if annotations else
              {"approved_demo_sha256": digest} if successful_demos else {"dataset": True})
    outcomes, _ = read_outcomes(source, manifest)
    groups, train_vectors = {}, []
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as tmp:
        stage = Path(tmp) / "round"
        stage.mkdir()
        offset = 0
        for ep, length in lengths.items():
            success, intervals = outcomes[ep]
            policy = by_id.get(ep, {}).get("policy_checkpoint")
            # Only recorded manual demonstrations or explicitly approved legacy demos get all-positive SFT labels.
            demo = successful_demos or (ep in by_id and not policy and success and not intervals)
            kind = "sft" if demo else "rollout"
            split = "eval" if ep in held else "train"
            key = (split, kind)
            if key not in groups:
                groups[key] = ExportGroup(stage / f"{split}_{kind}", info)
            vectors = groups[key].add(ds, offset, length, ep, success, intervals, policy)
            if split == "train":
                train_vectors.append(vectors)
            offset += length
        catalog = {"source_sha256": digest, "fps": info["fps"], "train": [], "eval": []}
        for (split, kind), group in groups.items():
            group.finish()
            catalog[split].append({"directory": group.folder.name, "type": kind})
        norm = {}
        for i, key in enumerate(("state", "actions")):
            array = np.concatenate([pair[i] for pair in train_vectors])
            norm[key] = {k: v.tolist() for k, v in {
                "mean": array.mean(0), "std": array.std(0),
                "q01": np.quantile(array, .01, axis=0), "q99": np.quantile(array, .99, axis=0)}.items()}
        dump(stage / "norm_stats.json", {"norm_stats": norm})
        dump(stage / "round.json", catalog)
        stage.rename(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--validation-episodes", nargs="+", type=int)
    split.add_argument("--split-from", type=Path, help="Piper data_manifest.json with stable source episode IDs")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--successful-demos", action="store_true")
    source.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    ids = json.loads(args.split_from.read_text())["validation_episodes"] if args.split_from else args.validation_episodes
    configure(args.dataset_root, args.run_dir, validation=ids or (), successful_demos=args.successful_demos,
              annotations=args.annotations)


if __name__ == "__main__":
    main()
