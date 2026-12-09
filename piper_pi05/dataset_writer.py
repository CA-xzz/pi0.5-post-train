"""Durable raw journal plus official LeRobot v3 API export."""
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time
import uuid
import copy
import numpy as np
from .control import vector7, JOINT_NAMES
from .cameras import frame_metadata


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(episode):
    rows = []
    path = Path(episode) / "observations.jsonl"
    if not path.exists():
        return rows
    lines = path.read_bytes().splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1 and not line.endswith(b"\n"):
                break  # Abrupt termination can leave only the last line incomplete.
            raise
    return rows


def episode_outcome(path, meta):
    record = {"episode_index": meta["episode_index"], "success": meta["success"], "interventions": []}
    if meta.get("policy_checkpoint"):
        record["policy_checkpoint"] = meta["policy_checkpoint"]
        intervals = record["interventions"]
        for i, row in enumerate(read_rows(path)):
            if type(row.get("is_human_intervention")) is not bool:
                raise ValueError(f"Missing intervention flag in rollout {path.name}, frame {i}")
            if row["is_human_intervention"]:
                if intervals and intervals[-1][1] == i:
                    intervals[-1][1] = i + 1
                else:
                    intervals.append([i, i + 1])
    return record


class RawEpisode:
    def __init__(self, directory, task):
        if not task.strip():
            raise ValueError("Each episode requires a task description")
        self.path = Path(directory)
        self.path.mkdir(parents=True)
        self.meta = {"id": self.path.name, "task": task.strip(), "state": "recording",
                     "success": None, "created_unix": time.time(), "episode_index": None,
                     "boot_id": None}
        boot_id = Path("/proc/sys/kernel/random/boot_id")
        if boot_id.exists():
            self.meta["boot_id"] = boot_id.read_text().strip()
        atomic_json(self.path / "episode.json", self.meta)
        self.stream = (self.path / "observations.jsonl").open("a")
        self.count = 0

    def append(self, observation):
        index = self.count
        # Data file is durable before the journal line makes it visible to recovery.
        image_path = self.path / f"{index:06d}.npz"
        with image_path.open("wb") as image_stream:
            np.savez_compressed(image_stream, **{n: f.rgb for n, f in observation.cameras.items()})
            image_stream.flush()
            os.fsync(image_stream.fileno())
        r = observation.robot
        row = {"sample_index": index, "timestamp": observation.timestamp,
               "robot_timestamp": r.timestamp, "pose": r.pose.tolist(), "joints": r.joints.tolist(),
               "opening_m": r.opening_m, "effort_nm": r.effort_nm, "status": r.status, "raw_robot": r.raw,
               "state": observation.state.tolist(), "action": observation.action.tolist(),
               "command_timestamp": observation.command_timestamp,
               "command_completed_timestamp": observation.command_completed_timestamp,
               "cameras": {n: frame_metadata(f) for n, f in observation.cameras.items()},
               "camera_skew_s": {n: f.timestamp - r.timestamp for n, f in observation.cameras.items()},
               "camera_pair_skew_s": observation.cameras["image"].timestamp - observation.cameras["image2"].timestamp}
        if self.meta.get("policy_checkpoint"):
            row["is_human_intervention"] = observation.is_human_intervention
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.count += 1

    def event(self, event):
        with (self.path / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def stop(self, reason="operator"):
        if self.stream.closed:
            return
        self.stream.close()
        self.meta.update(state="pending", stop_reason=reason, observations=self.count)
        atomic_json(self.path / "episode.json", self.meta)


def episode_frames(path, config):
    """Every row pairs pre-command feedback with the command sent in that same tick."""
    rows = read_rows(path)
    if len(rows) < 2:
        raise ValueError('An episode needs at least two frames')
    for index, row in enumerate(rows):
        state, action = vector7(row['state']), vector7(row['action'])
        robot_config = config['robot']
        measured_gripper = np.clip((row['opening_m'] - robot_config['gripper_closed_m']) /
                                   (robot_config['gripper_open_m'] - robot_config['gripper_closed_m']), 0, 1)
        expected_state = vector7(np.r_[row['joints'], measured_gripper])
        if not np.array_equal(state, expected_state):
            raise ValueError(f'State differs from measured joints/gripper at frame {index}')
        if not np.isfinite(np.r_[row['pose'], row['effort_nm']]).all():
            raise ValueError(f'Invalid robot feedback at frame {index}')
        stamps = [row[k] for k in ('timestamp', 'robot_timestamp', 'command_timestamp', 'command_completed_timestamp')]
        if not np.isfinite(stamps).all():
            raise ValueError(f'Invalid timestamp at frame {index}')
        if not row['robot_timestamp'] <= row['command_timestamp'] <= row['command_completed_timestamp']:
            raise ValueError(f'Observation/command order is invalid at frame {index}')
        if row['command_completed_timestamp'] - row['robot_timestamp'] > config['sync']['max_command_delay_s']:
            raise ValueError(f'Observation-to-command latency exceeds limit at frame {index}')
        limits = np.asarray(config['teleop']['joint_limits_rad'])
        if np.any(action[:6] < limits[:, 0] - 2e-5) or np.any(action[:6] > limits[:, 1] + 2e-5):
            raise ValueError(f'Joint target exceeds limits at frame {index}')
        camera_times = []
        for name in ('image', 'image2'):
            camera = row['cameras'][name]
            stamp = camera['timestamp']
            if camera.get('capture_interval_s') is not None and camera['capture_interval_s'] > config['sync']['max_age_s']:
                raise ValueError(f'{name} capture gap exceeds limit at frame {index}')
            camera_times.append(stamp)
            if not np.isfinite(stamp) or abs(stamp - row['robot_timestamp']) > config['sync']['max_skew_s']:
                raise ValueError(f'{name} synchronization failed at frame {index}')
            if stamp > row['command_timestamp']:
                raise ValueError(f'{name} was captured after command at frame {index}')
            if camera['repeated_content'] >= config['sync']['repeat_content_limit']:
                raise ValueError(f'Repeated image content at frame {index}')
            if index and (camera['sequence'] <= rows[index-1]['cameras'][name]['sequence'] or
                          stamp <= rows[index-1]['cameras'][name]['timestamp']):
                raise ValueError(f'Repeated camera frame at frame {index}')
        if max(camera_times) - min(camera_times) > config['sync']['max_pair_skew_s']:
            raise ValueError(f'Camera pair synchronization failed at frame {index}')
        if index:
            dt = row['timestamp'] - rows[index-1]['timestamp']
            if not .5 / config['fps'] <= dt <= config['sync']['max_sample_gap_s']:
                raise ValueError(f'Sample interval {dt:.6f}s is invalid at frame {index}')
        yield index, row, state, action


class DatasetWriter:
    def __init__(self, config):
        self.root = Path(config["dataset_root"]).resolve()
        config = copy.deepcopy(config)
        config["dataset_root"] = str(self.root)
        self.config = config
        self.raw_root = self.root.with_name(self.root.name + ".raw")
        self.raw_root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.raw_root / "writer.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest_path = self.raw_root / "manifest.json"
            if manifest_path.exists():
                self.manifest = read_json(manifest_path)
                if self.manifest.get("schema") != 2 or self.manifest["config"] != config:
                    raise ValueError("Dataset configuration changed; use its original config or a new dataset root")
            else:
                if self.root.exists():
                    raise ValueError("Existing dataset has no raw manifest; refusing to modify it")
                self.manifest = {"schema": 2, "config": config, "approved_episodes": []}
                atomic_json(manifest_path, self.manifest)
            if (self.raw_root / "dirty.json").exists():
                self.rebuild()
            self._refresh_queue()
            self.validated_count = len(self.manifest['approved_episodes'])
            self.batch_status = ''
        except BaseException:
            self.close()
            raise

    def new_episode(self, task):
        return RawEpisode(self.raw_root / "episodes" / uuid.uuid4().hex, task)

    def _refresh_queue(self):
        queued = [read_json(p) for p in (self.raw_root / 'episodes').glob('*/episode.json')]
        self._queued_ids = [m['id'] for m in sorted(queued, key=lambda m: (m.get('queued_unix', 0), m['id']))
                            if m['state'] == 'queued']

    @property
    def queued_count(self):
        return len(self._queued_ids)

    def queue_success(self, episode):
        return self.queue_outcome(episode, True)

    def queue_outcome(self, episode, success):
        """Durably confirm one demonstration; defer export and full validation."""
        if (self.raw_root / 'dirty.json').exists():
            raise ValueError('上一批写入未完成，请先重试批量写入')
        path = Path(episode)
        meta = read_json(path / 'episode.json')
        if type(success) is not bool or (not success and not meta.get("policy_checkpoint")):
            raise ValueError("Only policy rollouts can be saved with a failed outcome")
        if meta['state'] == 'queued':
            if meta["success"] != success:
                raise ValueError("Queued episode already has a different outcome")
            self._refresh_queue()
            return self.queued_count
        if meta['state'] != 'pending' or meta.get('observations', 0) < 2:
            raise ValueError('只能确认已结束且至少有两帧的片段')
        meta.update(state='queued', success=success, queued_unix=time.time())
        atomic_json(path / 'episode.json', meta)
        self._queued_ids.append(path.name)
        return self.queued_count

    def _validate_episode(self, path):
        for _ in episode_frames(path, self.config):
            pass
        width, height = self.config['camera_output_size']
        for row in read_rows(path):
            with np.load(path / f"{row['sample_index']:06d}.npz", allow_pickle=False) as images:
                for name in ('image', 'image2'):
                    if images[name].shape != (height, width, 3) or images[name].dtype != np.uint8:
                        raise ValueError(f"Invalid RGB image {name} at sample {row['sample_index']}")

    def _approve_batch(self, intent):
        approved = self.manifest['approved_episodes']
        for offset, identity in enumerate(intent['episodes']):
            index = intent['episode_index'] + offset
            if index == len(approved):
                approved.append(identity)
            elif index >= len(approved) or approved[index] != identity:
                raise ValueError('Batch journal episode order does not match manifest')
            path = self.raw_root / 'episodes' / identity / 'episode.json'
            meta = read_json(path)
            meta.update(state='approved', episode_index=index)
            atomic_json(path, meta)
        atomic_json(self.raw_root / 'manifest.json', self.manifest)

    def flush_batch(self):
        marker = self.raw_root / 'dirty.json'
        if marker.exists():
            intent = read_json(marker)
            count = len(intent.get('episodes', [intent.get('episode')]))
            self.batch_status = '正在恢复未完成的批量写入并校验'
            self.rebuild()
        else:
            identities = list(self._queued_ids)
            count = len(identities)
            if not count:
                raise ValueError('没有待批量写入的片段')
            paths = [self.raw_root / 'episodes' / identity for identity in identities]
            for index, path in enumerate(paths):
                self.batch_status = f'正在检查原始片段 {index + 1}/{count}'
                try:
                    self._validate_episode(path)
                except (ValueError, OSError, KeyError) as error:
                    raise ValueError(f'片段 {path.name} 校验失败，原始数据已保留：{error}') from error
            intent = {'operation': 'append_batch', 'episodes': identities,
                      'episode_index': len(self.manifest['approved_episodes'])}
            atomic_json(marker, intent)
            self._approve_batch(intent)
            self._export_episodes(paths, self.root)
            self._write_metadata(self.root)
            self.batch_status = f'已写入 {count} 条，正在统一校验数据集'
            from .validator import validate_dataset
            validate_dataset(self.root, allow_dirty=True)
            marker.unlink()
        self._refresh_queue()
        self.validated_count = len(self.manifest['approved_episodes'])
        self.batch_status = f'{count} 条批量写入并校验完成'
        return {'episodes': count, 'total': self.validated_count}

    def pending(self):
        result = []
        for path in sorted((self.raw_root / "episodes").glob("*/episode.json")):
            meta = read_json(path)
            if meta["state"] in ("pending", "recording", "queued"):
                result.append({**meta, "observations": len(read_rows(path.parent))})
        return result

    def discard(self, episode):
        path = Path(episode)
        meta = read_json(path / "episode.json")
        if meta["state"] == "approved":
            raise ValueError("Already saved episode cannot be discarded")
        meta["state"] = "discarded"
        atomic_json(path / "episode.json", meta)
        self._refresh_queue()
        # Keep raw evidence locally; discarded episodes never enter training data.

    def save(self, episode, success):
        path = Path(episode)
        meta = read_json(path / "episode.json")
        if meta["state"] == "approved":
            raise ValueError("Episode was already saved")
        if type(success) is not bool or (not success and not meta.get("policy_checkpoint")):
            raise ValueError("Only policy rollouts can be saved with a failed outcome")
        # Validate the complete episode before mutating the dataset.
        self._validate_episode(path)
        index = len(self.manifest["approved_episodes"])
        atomic_json(self.raw_root / "dirty.json", {"operation": "append", "episode": path.name,
                                                   "success": success, "episode_index": index})
        meta.update(state="approved", success=success, episode_index=index)
        atomic_json(path / "episode.json", meta)
        self.manifest["approved_episodes"].append(path.name)
        atomic_json(self.raw_root / "manifest.json", self.manifest)
        self._export_episode(path, self.root)
        self._write_metadata(self.root)
        from .validator import validate_dataset
        validate_dataset(self.root, allow_dirty=True)
        (self.raw_root / "dirty.json").unlink()
        self._refresh_queue()
        self.validated_count = len(self.manifest['approved_episodes'])
        return index

    def _open_dataset(self, root):
        # Local only, including error paths in the upstream dataset constructor.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        if (root / "meta/info.json").exists():
            return LeRobotDataset(self.config["repo_id"], root=root, video_backend="pyav",
                                  vcodec="h264", encoder_threads=2)
        width, height = self.config["camera_output_size"]
        features = {
            "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
            "action": {"dtype": "float32", "shape": (7,),
                       "names": JOINT_NAMES},
        }
        for name in ("image", "image2"):
            features[f"observation.images.{name}"] = {
                "dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
        return LeRobotDataset.create(self.config["repo_id"], fps=self.config["fps"], root=root,
                                     robot_type="piper", features=features, use_videos=True,
                                     video_backend="pyav", vcodec="h264", encoder_threads=2,
                                     metadata_buffer_size=1)

    def _export_episode(self, path, root):
        self._export_episodes([path], root)

    def _export_episodes(self, paths, root):
        dataset = self._open_dataset(root)
        try:
            for episode_index, path in enumerate(paths):
                self.batch_status = f'正在编码并写入片段 {episode_index + 1}/{len(paths)}'
                meta = read_json(path / 'episode.json')
                for index, row, state, action in episode_frames(path, self.config):
                    with np.load(path / f'{index:06d}.npz', allow_pickle=False) as images:
                        frame = {'observation.state': state, 'action': action, 'task': meta['task'],
                                 **{f'observation.images.{name}': images[name].copy() for name in ('image', 'image2')}}
                    # Official timestamps are frame_index/fps. Hardware stamps stay in the raw journal.
                    dataset.add_frame(frame)
                dataset.save_episode(parallel_encoding=False)
        finally:
            dataset.finalize()

    def _outcome_records(self):
        records = []
        for entry in self.manifest["approved_episodes"]:
            directory = self.raw_root / "episodes" / entry
            meta = read_json(directory / "episode.json")
            records.append(episode_outcome(directory, meta))
        return records

    def _write_metadata(self, root):
        versions = {n: importlib.metadata.version(n) for n in ("lerobot", "piper-sdk", "numpy", "scipy")}
        atomic_json(root / "meta/piper.json", {
            "config": self.config, "versions": versions,
            "raw_directory": os.path.relpath(self.raw_root, root),
            "episode_ids": self.manifest["approved_episodes"],
            "recap_episodes": self._outcome_records(),
            "action_representation": "joint_absolute",
            "teleop_mode": self.config['teleop']['mode'],
            "kinematics": (read_json(Path(__file__).parent / 'native/provenance.json')
                           if self.config['teleop']['mode'] == 'eef' else None),
            "joint_order": JOINT_NAMES, "joint_units": "rad",
            "state_shape": [7], "action_shape": [7], "dtype": "float32",
            "gripper": {"closed": 0.0, "open": 1.0},
            "action_source": "SDK-quantized absolute target sent after this row's observation",
            "timestamp_source": "raw observations.jsonl; CAN receive, camera capture/receive, send begin/end",
            "use_relative_actions": False,
            "normalization": {"implementation": "LeRobot official processors", "STATE": "QUANTILES", "ACTION": "QUANTILES"},

        })

    def rebuild(self):
        marker = self.raw_root / "dirty.json"
        if marker.exists():
            intent = read_json(marker)
            if intent.get('operation') == 'append_batch':
                self._approve_batch(intent)
            if intent.get("operation") == "append":
                identity = intent["episode"]
                path = self.raw_root / "episodes" / identity / "episode.json"
                meta = read_json(path)
                meta.update(state="approved", success=intent["success"], episode_index=intent["episode_index"])
                atomic_json(path, meta)
                if identity not in self.manifest["approved_episodes"]:
                    self.manifest["approved_episodes"].append(identity)
                    atomic_json(self.raw_root / "manifest.json", self.manifest)
        approved = self.manifest["approved_episodes"]
        if not approved:
            (self.raw_root / "dirty.json").unlink(missing_ok=True)
            return
        build = self.raw_root / "rebuild"
        if build.exists():
            shutil.rmtree(build)
        for name in approved:
            self._export_episode(self.raw_root / "episodes" / name, build)
        self._write_metadata(build)
        if self.root.exists():
            self.root.rename(self.raw_root / ("interrupted_export_" + uuid.uuid4().hex))
        build.rename(self.root)
        # Relative paths differ between the temporary and final directory.
        self._write_metadata(self.root)
        from .validator import validate_dataset
        validate_dataset(self.root, allow_dirty=True)
        (self.raw_root / "dirty.json").unlink(missing_ok=True)

    def close(self):
        if hasattr(self, "lock") and not self.lock.closed:
            fcntl.flock(self.lock, fcntl.LOCK_UN)
            self.lock.close()
