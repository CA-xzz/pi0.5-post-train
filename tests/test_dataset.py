from pathlib import Path
import json
import numpy as np
import pytest
from piper_pi05.dataset_writer import DatasetWriter, atomic_json, episode_frames
from piper_pi05.validator import load_dataset, validate_dataset
from conftest import fill_episode, observation


def test_official_write_read_multiple_save_discard_and_pi05(config):
    writer = DatasetWriter(config)
    discarded = fill_episode(writer, 'discard this')
    writer.discard(discarded.path)
    first = fill_episode(writer)
    assert writer.save(first.path, True) == 0
    writer.close()
    writer = DatasetWriter(config)
    second = fill_episode(writer, 'Place the block', offset=500)
    assert writer.save(second.path, True) == 1
    writer.close()
    report = validate_dataset(config['dataset_root'])
    assert report['episodes'] == 2 and report['frames'] == 10
    dataset, metadata = load_dataset(config['dataset_root'])
    assert len(dataset) == 10
    np.testing.assert_array_equal(dataset[0]['action'].numpy(), observation(0).action)
    assert not np.array_equal(dataset[0]['action'].numpy(), dataset[1]['observation.state'].numpy())
    assert dataset[5]['task'] == 'Place the block'
    assert metadata['use_relative_actions'] is False
    assert 'discard this' not in [dataset[i]['task'] for i in range(len(dataset))]
    from piper_pi05.pi05 import check_interface
    assert check_interface(config['dataset_root'])['official_normalization_roundtrip']


def test_interrupted_export_rebuild(config, monkeypatch):
    writer = DatasetWriter(config)
    writer.save(fill_episode(writer).path, True)
    second = fill_episode(writer, 'Recovered', offset=20)
    def fail(*args):
        raise OSError('Injected disk failure')
    monkeypatch.setattr(writer, '_export_episode', fail)
    with pytest.raises(OSError):
        writer.save(second.path, True)
    writer.close()
    with pytest.raises(ValueError, match='Interrupted'):
        validate_dataset(config['dataset_root'])
    restored = DatasetWriter(config)
    restored.close()
    assert validate_dataset(config['dataset_root'])['episodes'] == 2


def test_recovery_between_intent_and_manifest(config):
    writer = DatasetWriter(config)
    episode = fill_episode(writer)
    atomic_json(writer.raw_root / 'dirty.json', {'operation': 'append', 'episode': episode.path.name,
                                               'success': True, 'episode_index': 0})
    writer.close()
    restored = DatasetWriter(config)
    restored.close()
    assert validate_dataset(config['dataset_root'])['frames'] == 5


def test_pending_partial_line_lock_and_config(config):
    writer = DatasetWriter(config)
    with pytest.raises(BlockingIOError):
        DatasetWriter(config)
    episode = fill_episode(writer)
    with (episode.path / 'observations.jsonl').open('ab') as stream:
        stream.write(b'{"timestamp":')
    assert writer.pending()[0]['observations'] == 5
    writer.save(episode.path, True)
    writer.close()
    config['teleop']['joint_speed_rad_s'] = .2
    with pytest.raises(ValueError, match='configuration changed'):
        DatasetWriter(config)


@pytest.mark.parametrize('fault', ['gap', 'future_command', 'latency', 'repeated_image', 'nan', 'invalid_rgb', 'short'])
def test_reject_invalid_samples_before_export(config, fault):
    writer = DatasetWriter(config)
    episode = fill_episode(writer, count=1 if fault == 'short' else 5)
    journal = episode.path / 'observations.jsonl'
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    if fault == 'gap':
        rows[1]['timestamp'] += 1
    elif fault == 'future_command':
        rows[1]['command_timestamp'] = rows[1]['robot_timestamp'] - 1
    elif fault == 'latency':
        rows[1]['command_completed_timestamp'] += 1
    elif fault == 'repeated_image':
        rows[1]['cameras']['image']['sequence'] = 0
    elif fault == 'nan':
        rows[1]['action'][0] = float('nan')
    elif fault == 'invalid_rgb':
        np.savez_compressed(episode.path / '000001.npz', image=np.zeros((2, 2)), image2=np.zeros((2, 2)))
    journal.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    try:
        with pytest.raises((ValueError, RuntimeError)):
            writer.save(episode.path, True)
        assert not Path(config['dataset_root']).exists()
    finally:
        writer.close()


def test_offline_replay_reads_saved_episode(config, monkeypatch):
    from piper_pi05.visualization import LocalWindow, visualize
    writer = DatasetWriter(config)
    writer.save(fill_episode(writer).path, True)
    writer.close()
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    polls = []
    def poll(self, keys):
        polls.append(True)
        return ['quit'] if len(polls) == 3 else []
    monkeypatch.setattr(LocalWindow, 'poll', poll)
    visualize(config['dataset_root'], 0)
    assert len(polls) == 3


def test_validation_failure_keeps_recovery_marker(config, monkeypatch):
    import piper_pi05.validator as validator
    writer = DatasetWriter(config)
    original = validator.validate_dataset
    def fail(*args, **kwargs):
        raise ValueError('Injected post-export validation failure')
    monkeypatch.setattr(validator, 'validate_dataset', fail)
    with pytest.raises(ValueError, match='post-export'):
        writer.save(fill_episode(writer).path, True)
    assert (writer.raw_root / 'dirty.json').exists()
    writer.close()
    monkeypatch.setattr(validator, 'validate_dataset', original)
    restored = DatasetWriter(config)
    restored.close()
    assert original(config['dataset_root'])['valid']
