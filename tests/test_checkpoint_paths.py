"""Checkpoint selection is independent of training step and directory name."""
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("name", ["step_000007", "step_012345", "custom_policy"])
def test_arbitrary_completed_checkpoint_directory(tmp_path, monkeypatch, name):
    from piper_pi05 import finetuned

    checkpoint = tmp_path / name
    checkpoint.mkdir()
    (checkpoint / "COMPLETE").touch()
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return SimpleNamespace(config=SimpleNamespace(chunk_size=50)), object(), object()

    monkeypatch.setattr(finetuned, "load_for_inference", load)
    monkeypatch.setattr(finetuned.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(finetuned.torch.cuda, "synchronize", lambda: None)
    base = tmp_path / "base"
    model = finetuned.OrangePolicy(checkpoint, base_dir=base)
    assert model.checkpoint == checkpoint.resolve()
    assert calls[0][0] == checkpoint.resolve()
    assert calls[0][1]["base_dir"] == base


def test_checkpoint_frame_rate_mismatch_is_rejected_before_loading(tmp_path):
    from piper_pi05.finetuned import PiperPolicy

    (tmp_path / "COMPLETE").touch()
    (tmp_path / "experiment.json").write_text('{"dataset": {"fps": 10}}')
    with pytest.raises(ValueError, match="10 Hz.*25 Hz"):
        PiperPolicy(tmp_path, expected_fps=25)


def test_incomplete_checkpoint_is_rejected(tmp_path):
    from piper_pi05.finetuned import OrangePolicy
    with pytest.raises(ValueError, match="COMPLETE"):
        OrangePolicy(tmp_path / "unfinished")


def test_trained_mode_rejects_legacy_weights(tmp_path, monkeypatch):
    from piper_pi05 import finetuned
    (tmp_path / "COMPLETE").touch()
    policy = SimpleNamespace(config=SimpleNamespace(chunk_size=50))
    monkeypatch.setattr(finetuned, "load_for_inference", lambda *a, **kw: (policy, None, None))
    monkeypatch.setattr(finetuned.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(finetuned.torch.cuda, "synchronize", lambda: None)
    with pytest.raises(ValueError, match="rtc_training_max_delay"):
        finetuned.PiperPolicy(tmp_path, rtc_mode="trained")
    policy.rtc_training_max_delay = 3
    trained = finetuned.PiperPolicy(tmp_path, rtc_mode="trained")
    assert trained.max_delay == 3 and trained.trained and trained.rtc
