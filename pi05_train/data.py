"""Read-only dataset checks, episode split and train-only exact statistics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def path(value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def rtc_max_delay(model):
    value = model.get("rtc_training_max_delay", 0)
    if type(value) is not int or not 0 <= value < model["chunk_size"]:
        raise ValueError("rtc_training_max_delay must be an integer in [0, chunk_size)")
    return value


def load_config(filename):
    config = json.loads(Path(filename).read_text())
    if config["schema_version"] != 1:
        raise ValueError("Unsupported configuration schema")
    d, m, t = config["dataset"], config["model"], config["train"]
    if d["action_representation"] != "joint_absolute" or type(d["fps"]) is not int or d["fps"] <= 0:
        raise ValueError("Expected absolute joint actions and a positive integer dataset FPS")
    if d["split"] not in {"holdout", "all"}:
        raise ValueError("split must be holdout or all")
    rtc_max_delay(m)
    if "initial_checkpoint" in t:
        if not isinstance(t["initial_checkpoint"], str) or not t["initial_checkpoint"].strip():
            raise ValueError("train.initial_checkpoint must name a checkpoint directory")
        if "recap" in config:
            raise ValueError("Use only recap.initial_checkpoint for RECAP")
    if not 1 <= m["n_action_steps"] <= m["chunk_size"]:
        raise ValueError("Invalid action horizon")
    for key in ["steps", "batch_size", "gradient_accumulation_steps", "save_every", "validate_every", "log_every"]:
        if t[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not 0 < t["warmup_steps"] < t["steps"]:
        raise ValueError("warmup_steps must lie inside the training run")
    if config["lora"]["dropout"] != 0:
        raise ValueError("Keep dropout=0 with the upstream checkpoint RNG behavior")
    if "recap" in config:
        raise ValueError("For RECAP use pi05_train.configure_recap and pi05_train.rlinf_recap")
    return config


def sha256(filename):
    h = hashlib.sha256()
    with Path(filename).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dataset_fingerprint(root):
    hashes = {str(f.relative_to(root)): sha256(f) for f in sorted(root.rglob("*")) if f.is_file()}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return digest, hashes


def filter_physical_frames(values, settings):
    """Reject whole frames; never clip targets or join across missing timestamps."""
    if settings.get("method") != "physical_bounds":
        raise ValueError("outlier_filter.method must be physical_bounds")
    bounds = np.asarray(settings["bounds"], dtype=np.float64)
    if bounds.shape != (7, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Expected seven finite, increasing physical bounds")
    valid = np.ones(len(values["action"]), dtype=bool)
    reasons = {}
    for key, array in values.items():
        # Use the same dtype as the stored values at inclusive physical limits.
        limits = bounds.astype(array.dtype)
        finite = np.isfinite(array).all(axis=1)
        in_bounds = ((array >= limits[:, 0]) & (array <= limits[:, 1])).all(axis=1)
        reasons[key] = {
            "nonfinite_indices": np.flatnonzero(~finite).tolist(),
            "out_of_bounds_indices": np.flatnonzero(finite & ~in_bounds).tolist(),
        }
        valid &= finite & in_bounds
    return valid, reasons


def valid_chunk_starts(episodes, valid_frames, chunk_size):
    """Require every real frame in a chunk to be valid; respect episode-end padding."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    valid = np.zeros(len(episodes), dtype=bool)
    for ep in np.unique(episodes):
        indices = np.flatnonzero(episodes == ep)
        if np.any(np.diff(indices) != 1):
            raise ValueError("Episode frames must be contiguous")
        invalid_prefix = np.r_[0, np.cumsum(~valid_frames[indices])]
        starts = np.arange(len(indices))
        ends = np.minimum(starts + chunk_size, len(indices))
        valid[indices] = invalid_prefix[ends] == invalid_prefix[starts]
    return valid


def compute_training_stats(values, train_mask):
    """Compute exact per-dimension quantiles over all selected training frames."""
    stats = {}
    for key, array in values.items():
        v = array[train_mask]
        if len(v) < 2 or not np.isfinite(v).all():
            raise ValueError(f"Need at least two finite training frames: {key}")
        q01, q99 = np.quantile(v, [0.01, 0.99], axis=0, method="linear")
        if np.any(q99 - q01 < 1e-6):
            raise ValueError(f"Degenerate normalization dimension in {key}")
        stats[key] = {k: x.tolist() for k, x in {
            "min": v.min(0), "max": v.max(0), "mean": v.mean(0), "std": v.std(0),
            "q01": q01, "q99": q99, "count": np.array([len(v)])
        }.items()}
    return stats


def split_episodes(episode_count, settings, seed, tasks=None):
    if settings["split"] == "all":
        return list(range(episode_count)), []
    if "validation_episodes" in settings:
        val_ids = settings["validation_episodes"]
        if (not 0 < len(val_ids) < episode_count or len(set(val_ids)) != len(val_ids)
                or any(type(ep) is not int or not 0 <= ep < episode_count for ep in val_ids)):
            raise ValueError("Invalid validation episode IDs")
        return sorted(set(range(episode_count)) - set(val_ids)), val_ids
    if tasks is not None:
        groups = {}
        for episode, task in enumerate(tasks):
            groups.setdefault(task, []).append(episode)
        val_ids = []
        for group in groups.values():
            if len(group) > 1:
                _, picks = split_episodes(len(group), settings, seed)
                val_ids.extend(group[i] for i in picks)
        return sorted(set(range(episode_count)) - set(val_ids)), sorted(val_ids)
    if episode_count < 2:
        raise ValueError("Holdout requires at least two episodes; use split=all for one")
    rng = np.random.default_rng(seed)
    if "validation_fraction" in settings:
        fraction = settings["validation_fraction"]
        if not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
            raise ValueError("validation_fraction must lie strictly between zero and one")
        count = max(1, min(episode_count - 1, round(episode_count * fraction)))
        blocks = np.array_split(np.arange(episode_count), count)
        val_ids = [int(rng.choice(block)) for block in blocks]
    else:
        # Compatibility with the original block-based split; no dataset size is fixed.
        group_size = settings.get("validation_group_size", 5)
        if not isinstance(group_size, int) or group_size < 2:
            raise ValueError("validation_group_size must be an integer of at least two")
        val_ids = [int(rng.integers(i, min(i + group_size, episode_count)))
                   for i in range(0, episode_count, group_size) if episode_count - i >= 2]
    return sorted(set(range(episode_count)) - set(val_ids)), val_ids


def prepare_data(config):
    d = config["dataset"]
    root = path(d["root"])
    info = json.loads((root / "meta/info.json").read_text())
    piper = json.loads((root / "meta/piper.json").read_text())
    episode_count, frame_count = info["total_episodes"], info["total_frames"]
    if episode_count < 1 or frame_count < 2 or info["fps"] != d["fps"]:
        raise ValueError("Dataset must contain episodes and frames at the configured FPS")
    for key, actual in (("expected_episodes", episode_count), ("expected_frames", frame_count)):
        if key in d and d[key] != actual:
            raise ValueError(f"Dataset {key} differs from configuration")
    if piper["action_representation"] != "joint_absolute" or piper["use_relative_actions"]:
        raise ValueError("Unexpected action representation")
    for key in d["image_keys"]:
        if info["features"][key]["dtype"] != "video":
            raise ValueError(f"Missing camera: {key}")
    columns = ["index", "episode_index", "frame_index", "timestamp", "observation.state", "action"]
    stratify = d.get("stratify_by_task") and d["split"] == "holdout" and "validation_episodes" not in d
    if stratify:
        columns.append("task_index")
    tasks = []
    rows = []
    for f in sorted((root / "data").rglob("*.parquet")):
        rows.extend(pq.read_table(f, columns=columns).to_pylist())
    rows.sort(key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(frame_count)):
        raise ValueError("Frame indices are missing or duplicated")
    episodes = np.array([r["episode_index"] for r in rows])
    if set(episodes) != set(range(episode_count)):
        raise ValueError("Episode IDs must be contiguous and start at zero")
    lengths = {}
    for ep in range(episode_count):
        indices = np.flatnonzero(episodes == ep)
        selected = [rows[i] for i in indices]
        if not np.all(np.diff(indices) == 1):
            raise ValueError("Episode frames must be contiguous")
        if [r["frame_index"] for r in selected] != list(range(len(indices))):
            raise ValueError(f"Broken frame sequence in episode {ep}")
        if not np.allclose([r["timestamp"] for r in selected], np.arange(len(indices)) / d["fps"], atol=1e-5):
            raise ValueError(f"Broken timestamps in episode {ep}")
        lengths[str(ep)] = len(indices)
        if stratify:
            task = selected[0]["task_index"]
            if any(row["task_index"] != task for row in selected):
                raise ValueError(f"Episode {ep} has multiple tasks but only one outcome")
            tasks.append(task)
    train_ids, val_ids = split_episodes(episode_count, d, config["seed"], tasks if stratify else None)
    train_mask = np.isin(episodes, train_ids)
    values = {}
    for key in ["observation.state", "action"]:
        array = np.asarray([r[key] for r in rows], dtype=np.float32)
        if array.shape != (frame_count, 7):
            raise ValueError(f"Invalid seven-dimensional values: {key}")
        values[key] = array
    filtering = d.get("outlier_filter")
    valid_frames = np.ones(len(rows), dtype=bool)
    valid_starts = valid_frames.copy()
    if filtering is not None:
        valid_frames, rejection_reasons = filter_physical_frames(values, filtering)
        valid_starts = valid_chunk_starts(episodes, valid_frames, config["model"]["chunk_size"])
    elif any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite values; enable outlier_filter to exclude invalid frames")
    stats = compute_training_stats(values, train_mask & valid_frames)
    # All files, including videos, bind checkpoint/resume to this dataset.
    digest, hashes = dataset_fingerprint(root)
    manifest = {"dataset_sha256": digest, "files": hashes, "fps": d["fps"],
                "frames": len(rows), "train_episodes": train_ids, "validation_episodes": val_ids,
                "episode_lengths": lengths, "normalization_source": "training episodes only",
                "stats": stats}
    train_indices = np.flatnonzero(train_mask & valid_starts).tolist()
    if not train_indices:
        raise ValueError("No valid training action windows remain")
    val_indices = []
    for ep in val_ids:
        indices = np.flatnonzero((episodes == ep) & valid_starts)
        picks = np.linspace(0, len(indices) - 1, min(len(indices), config["train"]["validation_frames_per_episode"]), dtype=int)
        val_indices.extend(indices[picks].tolist())
    if val_ids and not val_indices:
        raise ValueError("No valid validation action windows remain")
    if filtering is not None:
        manifest["normalization_source"] = "valid training frames only"
        manifest["normalization_method"] = "numpy.quantile, axis=0, method=linear, q=[0.01,0.99]"
        manifest["outlier_filter"] = {
            "settings": filtering, "reasons": rejection_reasons,
            "rejected_frame_indices": np.flatnonzero(~valid_frames).tolist(),
            "rejected_window_start_indices": np.flatnonzero(~valid_starts).tolist(),
            "chunk_size": config["model"]["chunk_size"],
            "per_episode": {str(ep): {
                "frames": int((episodes == ep).sum()),
                "rejected_frames": int(((episodes == ep) & ~valid_frames).sum()),
                "valid_window_starts": int(((episodes == ep) & valid_starts).sum()),
            } for ep in range(episode_count)},
            "training_frames_retained": int((train_mask & valid_frames).sum()),
            "validation_frames_retained": int((~train_mask & valid_frames).sum()),
            "training_window_starts": len(train_indices),
            "validation_window_starts": int((~train_mask & valid_starts).sum()),
            "validation_samples": len(val_indices),
        }
    return manifest, train_indices, val_indices


class StepBatchSampler:
    """Stateless random sampling with replacement, indexed by training microstep.

    Resume uses exactly the same index sequence, independently of worker prefetch.
    """
    def __init__(self, indices, batch_size, start, stop, seed):
        self.indices = np.asarray(indices)
        self.batch_size, self.start, self.stop, self.seed = batch_size, start, stop, seed

    def __iter__(self):
        for microstep in range(self.start, self.stop):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, microstep]))
            yield rng.choice(self.indices, self.batch_size, replace=True).tolist()

    def __len__(self):
        return self.stop - self.start
