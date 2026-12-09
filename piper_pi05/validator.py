import os
from pathlib import Path
import numpy as np
from .dataset_writer import read_json, episode_frames, episode_outcome
from .control import JOINT_NAMES


def load_dataset(root):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = Path(root).resolve()
    metadata = read_json(root / 'meta/piper.json')
    if metadata.get('action_representation') != 'joint_absolute' or metadata.get('use_relative_actions') is not False:
        raise ValueError('This dataset does not use the 7D joint-absolute contract')
    return LeRobotDataset(metadata['config']['repo_id'], root=root, video_backend='pyav'), metadata


def validate_dataset(root, *, allow_dirty=False):
    root = Path(root).resolve()
    raw = root.with_name(root.name + '.raw')
    if not allow_dirty and (raw / 'dirty.json').exists():
        raise ValueError('Interrupted export; run recover')
    dataset, metadata = load_dataset(root)
    config = metadata['config']
    for key in ('observation.state', 'action'):
        feature = dataset.features[key]
        if tuple(feature['shape']) != (7,) or feature['dtype'] != 'float32' or feature['names'] != JOINT_NAMES:
            raise ValueError(f'Invalid feature contract: {key}')
        stats = dataset.meta.stats[key]
        for stat in ('min', 'max', 'mean', 'std', 'q01', 'q99'):
            if np.asarray(stats[stat]).shape != (7,) or not np.isfinite(stats[stat]).all():
                raise ValueError(f'Invalid official dataset statistics: {key}/{stat}')
    outcomes = metadata.get("recap_episodes")
    if outcomes is not None and len(outcomes) != len(metadata["episode_ids"]):
        raise ValueError("RECAP outcome count differs from exported episodes")
    count = 0
    for episode_index, identity in enumerate(metadata['episode_ids']):
        path = raw / 'episodes' / identity
        episode = read_json(path / 'episode.json')
        if (episode['episode_index'] != episode_index or type(episode['success']) is not bool
                or (not episode['success'] and not episode.get('policy_checkpoint'))):
            raise ValueError('Invalid episode index/success label')
        if outcomes is not None and outcomes[episode_index] != episode_outcome(path, episode):
            raise ValueError(f"RECAP outcome or intervention mismatch in episode {episode_index}")
        for index, row, state, action in episode_frames(path, config):
            item = dataset[count]
            if item['episode_index'].item() != episode_index or item['frame_index'].item() != index:
                raise ValueError('Episode/frame index mismatch')
            for key, expected in [('observation.state', state), ('action', action)]:
                actual = item[key].numpy()
                if actual.dtype != np.float32 or not np.array_equal(actual, expected):
                    raise ValueError(f'{key} differs from recorded command/feedback at {count}')
            if item['task'] != episode['task']:
                raise ValueError('Task text mismatch')
            if abs(item['timestamp'].item() - index / config['fps']) > 1e-5:
                raise ValueError('Dataset timestamp mismatch')
            for name in ('image', 'image2'):
                decoded = item[f'observation.images.{name}'].numpy()
                width, height = config['camera_output_size']
                if decoded.shape != (3, height, width) or not np.isfinite(decoded).all() or decoded.min() < 0 or decoded.max() > 1:
                    raise ValueError(f'Invalid decoded RGB: {name}/{count}')
                with np.load(path / f'{index:06d}.npz', allow_pickle=False) as images:
                    # Video is lossy; compare channels and alignment with an explicit tolerance.
                    if np.abs(decoded.transpose(1, 2, 0) * 255 - images[name]).mean() > 15:
                        raise ValueError(f'Decoded image differs from raw frame: {name}/{count}')
            count += 1
    if len(dataset) != count or dataset.num_episodes != len(metadata['episode_ids']):
        raise ValueError('Dataset episode/frame count mismatch')
    return {'valid': True, 'episodes': dataset.num_episodes, 'frames': count,
            'state_shape': [7], 'action_shape': [7], 'use_relative_actions': False,
            'normalization': 'LeRobot QUANTILES', 'dataset_root': str(root)}
