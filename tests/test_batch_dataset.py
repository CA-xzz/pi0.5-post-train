import json
import numpy as np
import pytest

from conftest import fill_episode
from piper_pi05.dataset_writer import DatasetWriter
from piper_pi05.validator import load_dataset, validate_dataset


def test_twenty_confirmations_survive_restart_and_export_validate_once(config, monkeypatch):
    import piper_pi05.validator as validator
    writer = DatasetWriter(config)
    identities = []
    for n in range(20):
        ep = fill_episode(writer, f'Demonstration {n}', count=2, offset=n)
        identities.append(ep.path.name)
        assert writer.queue_success(ep.path) == n + 1
        assert writer.queue_success(ep.path) == n + 1  # Idempotent confirmation.
        assert not writer.root.exists()
        assert not (writer.raw_root / 'dirty.json').exists()
    writer.close()
    writer = DatasetWriter(config)
    assert writer.queued_count == 20 and writer.validated_count == 0
    assert [m['state'] for m in writer.pending()] == ['queued'] * 20
    calls = []
    def validate(*args, **kwargs):
        calls.append(args)
        return validate_dataset(*args, **kwargs)
    monkeypatch.setattr(validator, 'validate_dataset', validate)
    opened = []
    original_open = writer._open_dataset
    def open_dataset(root):
        opened.append(root)
        return original_open(root)
    monkeypatch.setattr(writer, '_open_dataset', open_dataset)
    assert writer.flush_batch() == {'episodes': 20, 'total': 20}
    assert len(calls) == 1 and len(opened) == 1
    assert writer.queued_count == 0 and writer.validated_count == 20
    assert writer.manifest['approved_episodes'] == identities
    writer.close()
    dataset, metadata = load_dataset(config['dataset_root'])
    assert len(dataset) == 40
    assert [dataset[n * 2]['task'] for n in range(20)] == [f'Demonstration {n}' for n in range(20)]


@pytest.mark.parametrize('failure', ['intent', 'partial_export', 'validation'])
def test_batch_interruption_recovers_once_without_losing_old_data(config, monkeypatch, failure):
    import piper_pi05.validator as validator
    writer = DatasetWriter(config)
    old = fill_episode(writer, 'Existing', count=2)
    writer.save(old.path, True)
    episodes = [fill_episode(writer, f'Batch {n}', count=2, offset=n + 10) for n in range(2)]
    for ep in episodes:
        writer.queue_success(ep.path)
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError('Injected interrupted batch')
        if failure == 'intent':
            patch.setattr(writer, '_approve_batch', fail)
        elif failure == 'validation':
            patch.setattr(validator, 'validate_dataset', fail)
        else:
            original = writer._export_episodes
            def partial(paths, root):
                original(paths[:1], root)
                fail()
            patch.setattr(writer, '_export_episodes', partial)
        with pytest.raises(OSError):
            writer.flush_batch()
    assert writer.validated_count == 1
    writer.close()
    restored = DatasetWriter(config)
    assert restored.manifest['approved_episodes'] == [old.path.name] + [e.path.name for e in episodes]
    assert restored.queued_count == 0 and restored.validated_count == 3
    assert not (restored.raw_root / 'dirty.json').exists()
    restored.close()
    assert validate_dataset(config['dataset_root'])['frames'] == 6


def test_bad_queued_episode_is_preserved_and_can_be_discarded(config):
    writer = DatasetWriter(config)
    bad = fill_episode(writer, count=2)
    good = fill_episode(writer, count=2, offset=20)
    writer.queue_success(bad.path)
    writer.queue_success(good.path)
    np.savez(bad.path / '000000.npz', image=np.zeros((1, 1, 3)), image2=np.zeros((1, 1, 3)))
    with pytest.raises(ValueError, match=bad.path.name):
        writer.flush_batch()
    assert writer.queued_count == 2 and not writer.root.exists()
    assert not (writer.raw_root / 'dirty.json').exists()
    writer.discard(bad.path)
    assert writer.queued_count == 1
    assert writer.flush_batch()['episodes'] == 1
    assert json.loads((bad.path / 'episode.json').read_text())['state'] == 'discarded'
    writer.close()
